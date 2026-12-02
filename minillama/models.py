"""Model store: GGUF metadata, listing, name resolution, HF pull, imports, rm.

All network access goes through minillama.net (whitelist gate).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import time
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

from . import config

GGUF_MAGIC = b"GGUF"
HF = "https://huggingface.co"
_SPLIT_RE = re.compile(r"^(?P<base>.*)-(?P<n>\d{5})-of-(?P<total>\d{5})$")

_CACHE_LOCK = threading.Lock()
_META_CACHE: Optional[dict] = None
_INFLIGHT: dict[str, threading.Event] = {}

_GGUF_SCALAR_FMT = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_GGML_QUANT_SIZES_CACHE: Optional[dict[int, tuple[int, int]]] = None



@dataclass
class ModelInfo:
    name: str
    path: str
    mmproj: Optional[str] = None
    arch: str = "?"
    max_ctx: int = 0
    n_layer: int = 0
    is_moe: bool = False
    expert_count: int = 0
    size: int = 0
    n_head_kv: int = 0
    head_dim: int = 0
    expert_used: int = 0
    has_mtp: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ paths
def models_dir() -> Path:
    d = Path(config.models_dir())
    d.mkdir(parents=True, exist_ok=True)
    return d


def trash_dir() -> Path:
    d = Path(config.data_dir()) / "_trash"
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(name: str) -> str:
    """'hf.co/user/repo:Q8_0' -> 'hf.co-user-repo-Q8_0' (also Ollama 'name:tag')."""
    s = name.strip().replace("\\", "/")
    if s.lower().endswith(".gguf"):
        s = s[:-5]
    return re.sub(r"[/:]+", "-", s)


def _is_gguf(path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == GGUF_MAGIC
    except OSError:
        return False


# --------------------------------------------------------- GGUF metadata
def _contents(f):
    """Value of a gguf ReaderField across gguf package versions."""
    try:
        return f.contents()
    except AttributeError:
        pass
    import numpy as np  # gguf depends on numpy
    from gguf import GGUFValueType as T
    t = f.types[0]
    if t == T.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8", "replace")
    if t == T.ARRAY:
        et = f.types[-1]
        out = []
        for i in f.data:
            p = f.parts[i]
            out.append(bytes(p).decode("utf-8", "replace") if et == T.STRING else p[0].item())
        return out
    v = f.parts[f.data[0]]
    return v[0].item() if isinstance(v, np.ndarray) else v


def _ggml_quant_sizes() -> dict[int, tuple[int, int]]:
    global _GGML_QUANT_SIZES_CACHE
    if _GGML_QUANT_SIZES_CACHE is not None:
        return _GGML_QUANT_SIZES_CACHE
    mapping: dict[int, tuple[int, int]] = {}
    try:
        from gguf import GGML_QUANT_SIZES
        for k, v in GGML_QUANT_SIZES.items():
            mapping[int(k)] = (int(v[0]), int(v[1]))
    except Exception:  # noqa: BLE001
        pass
    _GGML_QUANT_SIZES_CACHE = mapping
    return mapping


def _skip_gguf_value(f, vtype: int) -> None:
    if vtype == 8:  # STRING
        slen = struct.unpack("<Q", f.read(8))[0]
        if slen:
            f.seek(slen, os.SEEK_CUR)
        return
    if vtype == 9:  # ARRAY
        etype, count = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_SCALAR_FMT:
            sz = _GGUF_SCALAR_FMT[etype][1] * count
            if sz:
                f.seek(sz, os.SEEK_CUR)
            return
        if etype == 8:
            read = f.read
            seek = f.seek
            unpack_q = struct.Struct("<Q").unpack
            cur = os.SEEK_CUR
            for _ in range(count):
                slen = unpack_q(read(8))[0]
                if slen:
                    seek(slen, cur)
            return
        for _ in range(count):
            _skip_gguf_value(f, etype)
        return
    fmt_info = _GGUF_SCALAR_FMT.get(vtype)
    if fmt_info is None:
        raise ValueError(f"unknown GGUF value type {vtype}")
    f.seek(fmt_info[1], os.SEEK_CUR)


def _read_gguf_value(f, vtype: int):
    if vtype == 8:  # STRING
        slen = struct.unpack("<Q", f.read(8))[0]
        return f.read(slen).decode("utf-8", "replace")
    if vtype == 9:  # ARRAY
        etype, count = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_SCALAR_FMT:
            fmt, sz = _GGUF_SCALAR_FMT[etype]
            if count == 0:
                return []
            raw = f.read(sz * count)
            return list(struct.unpack(f"<{count}{fmt[1]}", raw))
        return [_read_gguf_value(f, etype) for _ in range(count)]
    fmt_info = _GGUF_SCALAR_FMT.get(vtype)
    if fmt_info is None:
        raise ValueError(f"unknown GGUF value type {vtype}")
    fmt, sz = fmt_info
    return struct.unpack(fmt, f.read(sz))[0]


def _read_fields_fast(path, keys=None, prefixes=None) -> Optional[dict]:
    """Fast binary GGUF v2/v3 header reader that skips unwanted arrays (like tokenizer tokens)."""
    p = Path(path)
    if not p.is_file():
        return None
    keys_set = set(keys) if keys else None
    pref_tuple = tuple(prefixes) if prefixes else None
    try:
        with open(p, "rb", buffering=1 << 20) as f:
            hdr = f.read(24)
            if len(hdr) < 24 or hdr[:4] != GGUF_MAGIC:
                return None
            version, tensor_count, kv_count = struct.unpack("<IQQ", hdr[4:24])
            if version not in (2, 3):
                return None

            out: dict = {}
            unpack_q = struct.Struct("<Q").unpack
            unpack_i = struct.Struct("<I").unpack
            read = f.read

            for _ in range(kv_count):
                klen = unpack_q(read(8))[0]
                key = read(klen).decode("utf-8", "replace")
                vtype = unpack_i(read(4))[0]
                if keys_set is not None or pref_tuple is not None:
                    want = bool(
                        (keys_set and key in keys_set)
                        or (pref_tuple and key.startswith(pref_tuple))
                    )
                else:
                    # Single-pass default: skip huge tokenizer.* arrays
                    want = not key.startswith("tokenizer.")
                if want:
                    out[key] = _read_gguf_value(f, vtype)
                else:
                    _skip_gguf_value(f, vtype)

            # Read tensor info table (tiny: ~200-1000 entries, <1ms)
            names: list[str] = []
            block_bytes: dict[str, int] = {}
            qsizes = _ggml_quant_sizes()
            blk_re = re.compile(r"^blk\.(\d+)\.")
            for _ in range(tensor_count):
                nlen = unpack_q(read(8))[0]
                name = read(nlen).decode("utf-8", "replace")
                n_dims = unpack_i(read(4))[0]
                dims = struct.unpack(f"<{n_dims}Q", read(8 * n_dims)) if n_dims else ()
                gtype, _offset = struct.unpack("<IQ", read(12))
                names.append(name)
                match = blk_re.match(name)
                if match and dims:
                    qinfo = qsizes.get(gtype)
                    if qinfo:
                        blck, tsz = qinfo
                        nelem = 1
                        for d in dims:
                            nelem *= d
                        n_bytes = (nelem // blck) * tsz if blck else 0
                        if n_bytes > 0:
                            block = match.group(1)
                            block_bytes[block] = block_bytes.get(block, 0) + n_bytes
            out["__tensor_names__"] = names
            if block_bytes:
                out["__block_tensor_bytes__"] = block_bytes
            return out
    except Exception:  # noqa: BLE001
        return None


def read_fields(path, keys=None, prefixes=None) -> dict:
    """Header-only GGUF read. Returns {key: value} for requested keys/prefixes."""
    fast = _read_fields_fast(path, keys=keys, prefixes=prefixes)
    if fast is not None:
        return fast
    from gguf import GGUFReader
    r = GGUFReader(str(path), "r")
    out = {}
    for k, f in r.fields.items():
        if (keys and k in keys) or (prefixes and any(k.startswith(p) for p in prefixes)):
            try:
                out[k] = _contents(f)
            except Exception:  # noqa: BLE001 - odd field types are not fatal
                pass
    try:
        names = []
        block_bytes: dict[str, int] = {}
        for tensor in r.tensors:
            name = str(tensor.name)
            names.append(name)
            match = re.match(r"^blk\.(\d+)\.", name)
            n_bytes = int(getattr(tensor, "n_bytes", 0) or 0)
            if match and n_bytes > 0:
                block = match.group(1)
                block_bytes[block] = block_bytes.get(block, 0) + n_bytes
        out["__tensor_names__"] = names
        if block_bytes:
            out["__block_tensor_bytes__"] = block_bytes
    except Exception:  # noqa: BLE001
        pass
    return out


def _first(v):
    if isinstance(v, (list, tuple)):
        return max(v) if v else 0
    return v or 0


def _is_mmproj(path) -> bool:
    name = Path(path).name.lower()
    return name.endswith(".mmproj.gguf") or "mmproj" in name


def _parts_for(path: Path) -> list[Path]:
    p = Path(path)
    split = _SPLIT_RE.match(p.stem)
    parts = ([p] if not split else sorted(p.parent.glob(f"{split.group('base')}-*-of-{split.group('total')}.gguf")))
    if p not in parts:
        parts.insert(0, p)
    return [part for part in parts if part.exists()]


def cache_key(path) -> str:
    """Stable file identity: name + size for every shard. No mtime and no schema version."""
    parts = _parts_for(Path(path))
    if not parts:
        p = Path(path)
        return f"{p.name}:0"
    return ";".join(f"{part.name}:{part.stat().st_size}" for part in parts)


def _legacy_keys(path) -> list[str]:
    """Historical keys (v5 colon + mtime, v2 pipes, unversioned) used only as a read fallback."""
    parts = _parts_for(Path(path))
    if not parts:
        return []
    fp_mtime = ";".join(f"{part.name}:{part.stat().st_size}:{int(part.stat().st_mtime)}" for part in parts)
    fp_pipe = ";".join(f"{part.name}|{part.stat().st_size}|{int(part.stat().st_mtime)}" for part in parts)
    p = parts[0]
    st = p.stat()
    keys = [
        f"v5|{fp_mtime}",
        f"v2|{fp_pipe}",
        fp_mtime,
        fp_pipe,
        f"{p.name}|{st.st_size}|{int(st.st_mtime)}",
        f"v2|{p.name}|{st.st_size}|{int(st.st_mtime)}",
        f"v5|{p.name}:{st.st_size}:{int(st.st_mtime)}",
    ]
    out: list[str] = []
    for k in keys:
        if k not in out:
            out.append(k)
    return out


def cache_path() -> Path:
    return Path(config.data_dir()) / "meta_cache.json"


def _load_meta_cache() -> dict:
    global _META_CACHE
    if _META_CACHE is not None:
        return _META_CACHE
    cache: dict = {}
    try:
        raw = json.loads(cache_path().read_text("utf-8"))
        if isinstance(raw, dict):
            cache = raw
    except (OSError, ValueError):
        cache = {}
    _META_CACHE = cache
    return _META_CACHE


def _save_meta_cache() -> None:
    if _META_CACHE is None:
        return
    try:
        cache_path().write_text(json.dumps(_META_CACHE), "utf-8")
    except OSError:
        pass


def _lookup_cached(path: Path) -> tuple[str, Optional[dict], bool]:
    """Return (current_key, meta_or_None, migrated_from_legacy). Never opens the GGUF."""
    cache = _load_meta_cache()
    key = cache_key(path)
    hit = cache.get(key)
    if isinstance(hit, dict) and "arch" in hit:
        return key, hit, False
    for old in _legacy_keys(path):
        hit = cache.get(old)
        if isinstance(hit, dict) and "arch" in hit:
            cache[key] = hit
            _save_meta_cache()
            return key, hit, True
    identities = []
    try:
        identities = [(part.name, str(part.stat().st_size)) for part in _parts_for(path)]
    except OSError:
        identities = []
    if identities:
        for k, v in cache.items():
            if not isinstance(v, dict) or "arch" not in v:
                continue
            if all((n in k and s in k) for n, s in identities):
                cache[key] = v
                _save_meta_cache()
                return key, v, True
    return key, None, False


def _scan_meta(p: Path) -> dict:
    """Full GGUF header + tensor-name walk in a single fast pass."""
    parts = _parts_for(p)
    meta = {"arch": "?", "max_ctx": 0, "n_layer": 0, "is_moe": False, "expert_count": 0,
            "expert_used": 0, "n_head_kv": 0, "head_dim": 0, "has_mtp": False, "extra": {}}
    try:
        try:
            f = read_fields(p)
        except AssertionError:
            f = {}
        arch = f.get("general.architecture", "?")
        if arch == "?" and not f.get("__tensor_names__"):
            base = read_fields(p, keys={"general.architecture"})
            arch = base.get("general.architecture", "?")
            f = dict(read_fields(p, prefixes=[arch + "."]) or {})
            for extra_k in ("__block_tensor_bytes__", "__tensor_names__"):
                if extra_k not in f and extra_k in base:
                    f[extra_k] = base[extra_k]
        names = f.get("__tensor_names__") or []
        g = lambda s, d=0: f.get(f"{arch}.{s}", d)  # noqa: E731
        n_head = _first(g("attention.head_count"))
        emb = _first(g("embedding_length"))
        head_dim = _first(g("attention.key_length")) or (emb // n_head if n_head else 0)
        meta.update(
            arch=arch,
            max_ctx=int(_first(g("context_length"))),
            n_layer=int(_first(g("block_count"))),
            expert_count=int(_first(g("expert_count"))),
            expert_used=int(_first(g("expert_used_count"))),
            n_head_kv=int(_first(g("attention.head_count_kv")) or n_head),
            head_dim=int(head_dim),
        )
        meta["is_moe"] = meta["expert_count"] > 1
        meta["has_mtp"] = any("nextn" in k or "mtp" in k for k in f) or any(
            "nextn" in n or "mtp" in n.lower() for n in names)
        # Registered GGUF loop metadata (Dory's physical layout is a shared
        # recurrent block, not one independent weight set per execution pass).
        loop_fields = {
            "input_layers": "input_layer_count",
            "recurrent_layers": "recurrent_layer_count",
            "output_layers": "output_layer_count",
            "num_loops": "num_loops",
            "kv_cache_mode": "recurrent_kv_cache_mode",
        }
        loop = {}
        for target, field_name in loop_fields.items():
            value = g(field_name, None)
            if value is not None:
                loop[target] = _first(value)
        # Retain other architecture-specific loop metadata for future models.
        for fkey, value in f.items():
            if fkey.startswith("__"):
                continue
            suffix = fkey[len(arch) + 1:] if fkey.startswith(arch + ".") else fkey
            if "loop" in suffix.lower() and suffix not in loop_fields.values():
                loop.setdefault("metadata", {})[suffix] = value
        if str(arch).lower() == "dory":
            loop.update({"kind": "dory", "shared_weights": True})
            loop["physical_layers"] = meta["n_layer"]
            # Never assume default counts when the file does not say; placement
            # requires explicit, internally consistent physical block metadata.
            counts = (loop.get("input_layers"), loop.get("recurrent_layers"),
                      loop.get("output_layers"))
            if all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in counts):
                loop["layout_valid"] = sum(counts) == meta["n_layer"]
            else:
                loop["layout_valid"] = False
            # Estimate the physical shared recurrent weight size from GGUF tensor
            # headers. This lets the planner avoid pinning a block that cannot
            # fit on any single GPU with currently free VRAM.
            block_bytes = dict(f.get("__block_tensor_bytes__") or {})
            if loop["layout_valid"] and len(parts) > 1:
                # Split GGUF shards distribute tensor payloads. Aggregate the
                # recurrent block bytes across every shard before deciding if
                # it can safely live on one GPU.
                for part in parts:
                    if part == p or not part.exists():
                        continue
                    try:
                        shard_bytes = read_fields(part).get("__block_tensor_bytes__") or {}
                        for block, size in shard_bytes.items():
                            block_bytes[str(block)] = int(block_bytes.get(str(block), 0) or 0) + int(size or 0)
                    except Exception:  # noqa: BLE001 - incomplete size data disables pinning below
                        block_bytes = {}
                        break
            if loop["layout_valid"] and isinstance(block_bytes, dict):
                start = int(loop["input_layers"])
                stop = start + int(loop["recurrent_layers"])
                loop["recurrent_bytes"] = sum(int(block_bytes.get(str(i), 0) or 0)
                                               for i in range(start, stop))
        if loop:
            meta["extra"]["loop"] = loop
        swa = f.get(f"{arch}.attention.sliding_window_pattern")
        if isinstance(swa, list) and swa:
            meta["extra"]["n_full_attn"] = sum(1 for x in swa if not x)
    except Exception as e:  # noqa: BLE001
        meta["extra"]["error"] = f"{type(e).__name__}: {e}"
    return meta


def read_meta(path, force: bool = False) -> dict:
    """Architecture, ctx, MoE and loop metadata, cached by file identity (name + size).

    A cached identity is never re-read because of mtime or a schema/code change.
    force=True (pull/add, `minillama cache rebuild`) performs a full header scan.
    A first-seen name+size is treated as an add and scanned once.
    """
    p = Path(path)
    if _is_mmproj(p):
        with _CACHE_LOCK:
            _key, hit, _migrated = _lookup_cached(p)
        if hit is not None and not force:
            return hit
        return {"arch": "mmproj", "max_ctx": 0, "n_layer": 0, "is_moe": False,
                "expert_count": 0, "expert_used": 0, "n_head_kv": 0, "head_dim": 0,
                "has_mtp": False, "extra": {"skipped": "mmproj"}}
    wait_ev: Optional[threading.Event] = None
    own_ev: Optional[threading.Event] = None
    with _CACHE_LOCK:
        key, hit, _migrated = _lookup_cached(p)
        if hit is not None and not force:
            return hit
        if not force and key in _INFLIGHT:
            wait_ev = _INFLIGHT[key]
        else:
            own_ev = threading.Event()
            _INFLIGHT[key] = own_ev
    if wait_ev is not None:
        wait_ev.wait(timeout=30.0)
        with _CACHE_LOCK:
            _k, hit, _m = _lookup_cached(p)
            if hit is not None:
                return hit
        return _scan_meta(p)
    try:
        meta = _scan_meta(p)
        if meta.get("extra", {}).get("error"):
            return meta  # don't cache failures
        with _CACHE_LOCK:
            cache = _load_meta_cache()
            cache[key] = meta
            _save_meta_cache()
        return meta
    finally:
        if own_ev is not None:
            with _CACHE_LOCK:
                if _INFLIGHT.get(key) is own_ev:
                    _INFLIGHT.pop(key, None)
            own_ev.set()


def invalidate_meta(path=None) -> None:
    """Drop one model's cache entries, or the whole meta cache if path is None."""
    with _CACHE_LOCK:
        cache = _load_meta_cache()
        if path is None:
            cache.clear()
            _save_meta_cache()
            return
        p = Path(path)
        try:
            key, _hit, _mig = _lookup_cached(p)
            drop = {key, *_legacy_keys(p)}
        except OSError:
            drop = {cache_key(p)}
        try:
            identities = [(part.name, str(part.stat().st_size)) for part in _parts_for(p)]
        except OSError:
            identities = [(p.name, "")]
        for k in list(cache):
            if k in drop or (identities and all((n in k and (not s or s in k)) for n, s in identities)):
                cache.pop(k, None)
        _save_meta_cache()


def rebuild_cache() -> dict:
    """Force a full GGUF header scan of every listed model. Long is OK."""
    invalidate_meta()
    t0 = time.perf_counter()
    found = list_models(force=True)
    return {"models": len(found), "names": [m.name for m in found],
            "seconds": round(time.perf_counter() - t0, 3)}


def _info_for(gguf_path: Path, force: bool = False) -> ModelInfo:
    meta = read_meta(gguf_path, force=force)
    mm = gguf_path.with_name(gguf_path.stem + ".mmproj.gguf")
    total = gguf_path.stat().st_size
    m = _SPLIT_RE.match(gguf_path.stem)
    name = m.group("base") if m else gguf_path.stem
    if m:  # add sibling parts to size
        for part in gguf_path.parent.glob(f"{m.group('base')}-*-of-{m.group('total')}.gguf"):
            if part != gguf_path:
                total += part.stat().st_size
        mm = gguf_path.with_name(name + ".mmproj.gguf")
    return ModelInfo(name=name, path=str(gguf_path), mmproj=str(mm) if mm.exists() else None,
                     size=total, **meta)


def list_models(force: bool = False) -> list[ModelInfo]:
    out = []
    for p in sorted(models_dir().glob("*.gguf")):
        if _is_mmproj(p):
            continue
        m = _SPLIT_RE.match(p.stem)
        if m and m.group("n") != "00001":
            continue
        try:
            out.append(_info_for(p, force=force))
        except OSError:
            continue
    return out

def resolve(name: str) -> ModelInfo:
    """Accepts 'hf.co/<user>/<repo>:<quant>', '<user>/<repo>:<quant>', a file stem or unique prefix."""
    if not name:
        raise KeyError("no model name given")
    models = list_models()
    want = slug(name).lower()
    cands = {want}
    if not want.startswith("hf.co-") and "/" in name.strip("/"):
        cands.add("hf.co-" + want)
    if want.startswith("huggingface.co-"):
        cands.add("hf.co-" + want[len("huggingface.co-"):])
    for c in cands:
        for m in models:
            if m.name.lower() == c:
                return m
    # no quant given / partial: unique substring-prefix match
    hits = [m for m in models if any(m.name.lower().startswith(c) for c in cands)]
    if not hits:
        hits = [m for m in models if any(c in m.name.lower() for c in cands)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise KeyError(f"'{name}' is ambiguous: " + ", ".join(m.name for m in hits))
    raise KeyError(f"model '{name}' not found (try `minillama list`, or `minillama pull`)")


# ------------------------------------------------------------------ pull
def parse_repo_spec(spec: str) -> tuple[str, Optional[str]]:
    s = spec.strip()
    for pre in (
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
        "huggingface.co/",
        "hf.co/",
    ):
        if s.lower().startswith(pre):
            s = s[len(pre):]
            break
    s = s.split("?", 1)[0].split("#", 1)[0]
    repo, _, quant = s.partition(":")
    repo = repo.strip("/")
    parts = [p for p in repo.split("/") if p]
    if len(parts) >= 3 and parts[2].lower() in ("tree", "blob", "resolve"):
        if parts[2].lower() in ("blob", "resolve") and len(parts) >= 5 and not quant:
            fname = parts[-1]
            if fname.lower().endswith(".gguf"):
                quant = fname[:-5]
        repo = "/".join(parts[:2])
    if repo.count("/") != 1:
        raise ValueError(f"expected <user>/<repo>[:<quant>], got '{spec}'")
    return repo, (quant or None)


def _pick_quant(files: list[dict], quant: Optional[str]) -> list[dict]:
    ggufs = [f for f in files if f["name"].lower().endswith(".gguf") and "mmproj" not in f["name"].lower()]
    if not ggufs:
        raise LookupError("repo has no .gguf files")
    if quant:
        q = quant.lower()
        sel = [f for f in ggufs if q in f["name"].lower()]
        if not sel:
            raise LookupError(f"no .gguf matching '{quant}'. Available: " +
                              ", ".join(sorted(f["name"] for f in ggufs)[:20]))
    else:
        for pref in ("q4_k_m", "q4_k_s", "q5_k_m", "q8_0"):
            sel = [f for f in ggufs if pref in f["name"].lower()]
            if sel:
                break
        else:
            sel = ggufs
    # group split files; choose one group (shortest base name, then first)
    groups: dict[str, list[dict]] = {}
    for f in sel:
        stem = f["name"].rsplit("/", 1)[-1][:-5]
        m = _SPLIT_RE.match(stem)
        groups.setdefault(f["name"][: -len(stem) - 5] + (m.group("base") if m else stem), []).append(f)
    key = sorted(groups, key=lambda k: (len(k), k))[0]
    return sorted(groups[key], key=lambda f: f["name"])


def _pick_mmproj(files: list[dict]) -> Optional[dict]:
    mm = [f for f in files if "mmproj" in f["name"].lower() and f["name"].lower().endswith(".gguf")]
    if not mm:
        return None
    for pref in (r"(?<![a-z])f16", r"bf16", r"q8"):
        for f in mm:
            if re.search(pref, f["name"].lower()):
                return f
    return mm[0]


def hf_files(repo: str) -> list[dict]:
    from . import net
    r = net.get(f"{HF}/api/models/{repo}?blobs=true", timeout=30)
    if hasattr(r, "raise_for_status"):
        r.raise_for_status()
    data = r.json()
    files = []
    for s in data.get("siblings", []):
        files.append({"name": s["rfilename"], "size": s.get("size") or (s.get("lfs") or {}).get("size") or 0,
                      "sha256": (s.get("lfs") or {}).get("sha256")})
    return files


def _sha256(path, chunk=16 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _free_space_ok(dest_dir: Path, need: int) -> bool:
    return shutil.disk_usage(dest_dir).free > need + (1 << 30)


def pull(spec: str, progress: Optional[Callable] = None, mmproj: bool = True,
         confirm_over: Optional[Callable[[int], bool]] = None) -> ModelInfo:
    """Download a GGUF (+ mmproj, all split parts) from HF into models_dir()."""
    from . import net
    repo, quant = parse_repo_spec(spec)
    files = hf_files(repo)
    parts = _pick_quant(files, quant)
    mm = _pick_mmproj(files) if mmproj else None
    qname = quant or re.sub(r"\.gguf$", "", parts[0]["name"].rsplit("/", 1)[-1], flags=re.I)
    base = slug(f"hf.co/{repo}:{qname}")
    mdir = models_dir()
    total = sum(f["size"] for f in parts) + (mm["size"] if mm else 0)
    if not _free_space_ok(mdir, total):
        raise OSError(f"not enough free space in {mdir} for {total / 1e9:.1f} GB")
    if confirm_over and total > 2 << 30 and not confirm_over(total):
        raise KeyboardInterrupt("download declined")
    jobs = []
    n = len(parts)
    for i, f in enumerate(parts, 1):
        dest = f"{base}.gguf" if n == 1 else f"{base}-{i:05d}-of-{n:05d}.gguf"
        jobs.append((f, dest))
    if mm:
        jobs.append((mm, f"{base}.mmproj.gguf"))
    done_before = 0
    for f, dest in jobs:
        final = mdir / dest
        fsize = int(f.get("size") or 0)
        if final.exists() and (not fsize or final.stat().st_size == fsize):
            done_before += final.stat().st_size
            if progress and total:
                progress(done_before, total)
            continue
        part = mdir / (dest + ".part")
        url = f"{HF}/{repo}/resolve/main/{quote(f['name'], safe='/')}"
        if progress and total and len(jobs) > 1:
            base_done = done_before
            def _job_prog(d: int, _t: Optional[int] = None, _b: int = base_done) -> None:
                progress(_b + int(d or 0), total)
            cb = _job_prog
        else:
            cb = progress
        net.download(url, part, resume=True, progress=cb, sha256=f.get("sha256"))
        if not _is_gguf(part):
            raise ValueError(f"{dest}: downloaded file is not a GGUF")
        os.replace(part, final)
        done_before += final.stat().st_size
    first = mdir / jobs[0][1]
    return _info_for(first)


# ---------------------------------------------------------- link / copy
def _place(src: Path, dest: Path, progress: Optional[Callable] = None) -> str:
    """Hard-link src to dest (same volume) else copy. Never modifies src. Returns 'link'|'copy'|'exists'."""
    if dest.exists():
        if dest.stat().st_size == src.stat().st_size:
            return "exists"
        raise FileExistsError(f"{dest} exists with different size")
    try:
        os.link(src, dest)
        return "link"
    except OSError:
        pass
    need = src.stat().st_size
    if not _free_space_ok(dest.parent, need):
        raise OSError(f"not enough free space to copy {src.name} ({need / 1e9:.1f} GB)")
    tmp = dest.with_name(dest.name + ".part")
    done = 0
    with open(src, "rb") as a, open(tmp, "wb") as b:
        while True:
            buf = a.read(8 << 20)
            if not buf:
                break
            b.write(buf)
            done += len(buf)
            if progress:
                progress(done, need)
    os.replace(tmp, dest)
    return "copy"


# ------------------------------------------------------------ LM Studio
def lmstudio_dirs() -> list[Path]:
    home = Path(os.environ.get("USERPROFILE", Path.home()))
    return [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"]


def import_lmstudio(progress: Optional[Callable] = None, dirs: Optional[list] = None) -> list[dict]:
    results = []
    seen = set()
    for root in dirs or lmstudio_dirs():
        root = Path(root)
        if not root.is_dir():
            continue
        for g in root.rglob("*.gguf"):
            if "mmproj" in g.name.lower() or g.resolve() in seen or not _is_gguf(g):
                continue
            seen.add(g.resolve())
            rel = g.relative_to(root).with_suffix("")
            name = slug("lmstudio/" + "/".join(rel.parts))
            res = {"name": name, "source": str(g), "mode": None, "error": None}
            try:
                dest = models_dir() / f"{name}.gguf"
                res["mode"] = _place(g, dest, progress)
                mm = next((x for x in g.parent.glob("*mmproj*.gguf")), None)
                if mm and _is_gguf(mm):
                    _place(mm, models_dir() / f"{name}.mmproj.gguf", progress)
                # New or first-seen identity: allowed one-time header scan.
                if dest.exists():
                    read_meta(dest, force=(res["mode"] in ("link", "copy")))
            except Exception as e:  # noqa: BLE001
                res["error"] = str(e)
            results.append(res)
    return results


# --------------------------------------------------------------- Ollama
def ollama_store() -> Path:
    env = os.environ.get("OLLAMA_MODELS")
    if env:
        return Path(env)
    return Path(os.environ.get("USERPROFILE", Path.home())) / ".ollama" / "models"


def _ollama_name(parts: tuple) -> str:
    """parts = (host, ns, name, tag) relative to manifests/."""
    host, *mid, tag = parts
    mid = [p for p in mid if not (host == "registry.ollama.ai" and p == "library")]
    pre = [] if host == "registry.ollama.ai" else [host]
    return slug("/".join(pre + mid) + ":" + tag)


def takeover_ollama(store: Optional[Path] = None, progress: Optional[Callable] = None) -> dict:
    """Hard-link every Ollama model (all manifest hosts) into models_dir().

    Returns {'store', 'found': n, 'models': [{name, mode, error, mmproj}], 'ok': bool}.
    Never modifies the source files. found == 0 is never 'ok'.
    """
    store = Path(store) if store else ollama_store()
    res = {"store": str(store), "found": 0, "models": [], "ok": False}
    mroot = store / "manifests"
    if not mroot.is_dir():
        return res
    for mf in sorted(p for p in mroot.rglob("*") if p.is_file()):
        rel = mf.relative_to(mroot).parts
        if len(rel) < 3:
            continue
        try:
            man = json.loads(mf.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        model_blob = proj_blob = None
        for layer in man.get("layers", []):
            mt, dg = layer.get("mediaType", ""), layer.get("digest", "")
            blob = store / "blobs" / dg.replace(":", "-")
            if mt == "application/vnd.ollama.image.model":
                model_blob = blob
            elif mt == "application/vnd.ollama.image.projector":
                proj_blob = blob
        if not model_blob or not model_blob.is_file() or not _is_gguf(model_blob):
            continue
        name = _ollama_name(rel)
        res["found"] += 1
        entry = {"name": name, "mode": None, "error": None, "mmproj": False}
        try:
            dest = models_dir() / f"{name}.gguf"
            entry["mode"] = _place(model_blob, dest, progress)
            if proj_blob and proj_blob.is_file() and _is_gguf(proj_blob):
                _place(proj_blob, models_dir() / f"{name}.mmproj.gguf", progress)
                entry["mmproj"] = True
            if dest.exists():
                read_meta(dest, force=(entry["mode"] in ("link", "copy")))
        except Exception as e:  # noqa: BLE001
            entry["error"] = str(e)
        res["models"].append(entry)
    res["ok"] = res["found"] > 0 and all(not m["error"] for m in res["models"])
    return res


# ------------------------------------------------------------ rm / trash
def model_files(info: "models.ModelInfo") -> list[Path]:
    """The model's files inside models_dir() (all split parts + mmproj). Nothing outside it."""
    mdir = models_dir().resolve()
    p = Path(info.path)
    m = _SPLIT_RE.match(p.stem)
    files = sorted(p.parent.glob(f"{info.name}-*-of-{m.group('total')}.gguf")) if m else [p]
    if info.mmproj:
        files.append(Path(info.mmproj))
    return [f for f in files if f.exists() and f.resolve().parent == mdir]


def shared_links(info: "ModelInfo") -> int:
    """Largest hard-link count among the model's files (>1: another copy exists, e.g. Ollama's)."""
    return max((f.stat().st_nlink for f in model_files(info)), default=1)


def rm(name: str, trash: bool = False) -> dict:
    """Delete a model and its mmproj (default), or move them to _trash (trash=True).

    Only files inside models_dir() are touched. Returns {'name','files','bytes','mode','shared'}.
    """
    info = resolve(name)
    files = model_files(info)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    res = {"name": info.name, "files": [], "bytes": 0, "mode": "trash" if trash else "delete",
           "shared": shared_links(info) > 1}
    for f in files:
        if not _is_mmproj(f):
            try:
                invalidate_meta(f)
            except OSError:
                pass
        res["bytes"] += f.stat().st_size
        if trash:
            dest = trash_dir() / f"{stamp}-{f.name}"
            shutil.move(str(f), str(dest))
            res["files"].append(str(dest))
        else:
            f.unlink()
            res["files"].append(str(f))
    return res


def trash_list() -> list[dict]:
    t = trash_dir()
    return [{"name": p.name, "size": p.stat().st_size, "path": str(p)} for p in sorted(t.iterdir()) if p.is_file()]


def trash_empty() -> int:
    """Permanently delete the files directly inside _trash. Returns bytes freed (nominal)."""
    t = trash_dir().resolve()
    n = 0
    for p in list(trash_dir().iterdir()):
        if p.is_file() and p.resolve().parent == t:
            n += p.stat().st_size
            p.unlink()
    return n
