"""Persistent prompt library, last-prompt memory, and Stable Diffusion/ComfyUI metadata tools."""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

from . import config

VALID_KINDS = ("image", "video", "music")
_LOCK = threading.Lock()

_COMFY_TO_A1111_SAMPLER = {
    "euler": "Euler",
    "euler_ancestral": "Euler a",
    "heun": "Heun",
    "dpm_2": "DPM2",
    "dpm_2_ancestral": "DPM2 a",
    "lms": "LMS",
    "dpm_fast": "DPM fast",
    "dpm_adaptive": "DPM adaptive",
    "dpmpp_2s_ancestral": "DPM++ 2S a",
    "dpmpp_sde": "DPM++ SDE",
    "dpmpp_2m": "DPM++ 2M",
    "dpmpp_2m_sde": "DPM++ 2M SDE",
    "dpmpp_3m_sde": "DPM++ 3M SDE",
    "ddim": "DDIM",
    "plms": "PLMS",
    "uni_pc": "UniPC",
    "uni_pc_bh2": "UniPC",
    "lcm": "LCM",
    "ipndm": "IPNDM",
    "res_multistep": "RES Multistep",
}

_A1111_TO_COMFY_SAMPLER = {v.lower(): k for k, v in _COMFY_TO_A1111_SAMPLER.items()}

_COMFY_TO_A1111_SCHED = {
    "normal": "Normal",
    "karras": "Karras",
    "exponential": "Exponential",
    "sgm_uniform": "SGM Uniform",
    "simple": "Simple",
    "ddim_uniform": "DDIM Uniform",
    "beta": "Beta",
    "linear_quadratic": "Linear Quadratic",
}

_A1111_TO_COMFY_SCHED = {v.lower(): k for k, v in _COMFY_TO_A1111_SCHED.items()}

_LORA_TAG_RE = re.compile(r"<lora:([^:>]+):([+-]?(?:\d+\.?\d*|\.\d+))(?:[^>]*)>", re.I)
_A1111_TAIL_KEY_RE = re.compile(r"(?:^|,\s*)(Steps|Sampler|Schedule type|CFG scale|Seed|Size|Model):\s*", re.I)
_KV_RE = re.compile(r'([A-Za-z0-9 _./-]+?):\s*("(?:[^"\\]|\\.)*"|[^,]+)(?:,\s*|$)')


def _prompts_path() -> Path:
    path = config.data_dir() / "prompts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _default_store() -> dict[str, Any]:
    return {"saved": [], "last": {k: None for k in VALID_KINDS}}


def _load_unlocked() -> dict[str, Any]:
    path = _prompts_path()
    data = _default_store()
    if path.is_file():
        try:
            raw = json.loads(path.read_text("utf-8"))
            if isinstance(raw, dict):
                saved = raw.get("saved")
                last = raw.get("last")
                if isinstance(saved, list):
                    data["saved"] = [dict(it) for it in saved if isinstance(it, dict)]
                if isinstance(last, dict):
                    for k in VALID_KINDS:
                        if isinstance(last.get(k), dict):
                            data["last"][k] = dict(last[k])
        except (OSError, ValueError):
            pass
    return data


def _save_unlocked(data: dict[str, Any]) -> None:
    path = _prompts_path()
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _norm_kind(kind: Optional[str], *, allow_none: bool = False) -> Optional[str]:
    if kind is None or str(kind).strip() == "":
        if allow_none:
            return None
        return "image"
    k = str(kind).strip().lower()
    if k not in VALID_KINDS:
        raise ValueError("kind must be image, video, or music")
    return k


def _clean_params(params: Any) -> dict[str, Any]:
    return dict(params) if isinstance(params, dict) else {}


def list_prompts(kind: Optional[str] = None) -> dict[str, Any]:
    """Return saved prompts (newest first) and last-used prompt(s)."""
    k = _norm_kind(kind, allow_none=True)
    with _LOCK:
        data = _load_unlocked()
    items = [dict(it) for it in data["saved"]]
    if k:
        items = [it for it in items if str(it.get("kind") or "image").lower() == k]
        last: Any = dict(data["last"][k]) if isinstance(data["last"].get(k), dict) else None
    else:
        last = {
            kk: (dict(data["last"][kk]) if isinstance(data["last"].get(kk), dict) else None)
            for kk in VALID_KINDS
        }
    items.sort(key=lambda it: float(it.get("updated") or it.get("created") or 0), reverse=True)
    return {"items": items, "last": last}


def save_prompt(payload: dict[str, Any]) -> dict[str, Any]:
    """Save or update a prompt entry in prompts.json."""
    if not isinstance(payload, dict):
        raise ValueError("prompt payload must be an object")
    kind = _norm_kind(payload.get("kind") or payload.get("type"))
    prompt = str(payload.get("prompt") or payload.get("style") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    raw_name = str(payload.get("name") or "").strip()
    if raw_name:
        name = raw_name[:80]
    else:
        collapsed = " ".join(prompt.split())
        name = (collapsed[:45] + "…") if len(collapsed) > 48 else collapsed
    now = time.time()
    pid = str(payload.get("id") or "").strip()
    entry = {
        "id": pid or uuid.uuid4().hex[:12],
        "kind": kind,
        "name": name,
        "prompt": prompt,
        "negative": str(payload.get("negative") or ""),
        "lyrics": str(payload.get("lyrics") or "") if kind == "music" else "",
        "model": str(payload.get("model") or "").strip(),
        "params": _clean_params(payload.get("params")),
        "created": now,
        "updated": now,
    }
    with _LOCK:
        data = _load_unlocked()
        idx = next((i for i, it in enumerate(data["saved"]) if it.get("id") == entry["id"]), None)
        if idx is not None:
            entry["created"] = float(data["saved"][idx].get("created") or now)
            data["saved"][idx] = entry
        else:
            data["saved"].append(entry)
        _save_unlocked(data)
    return dict(entry)


def delete_prompt(pid: str) -> dict[str, Any]:
    """Delete a saved prompt by ID."""
    token = str(pid or "").strip()
    if not token:
        raise KeyError("unknown prompt")
    with _LOCK:
        data = _load_unlocked()
        before = len(data["saved"])
        data["saved"] = [it for it in data["saved"] if str(it.get("id") or "") != token]
        if len(data["saved"]) == before:
            raise KeyError("unknown prompt")
        _save_unlocked(data)
    return {"deleted": True, "id": token}


def record_last(kind: str, payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Record the last submitted prompt/settings for a studio."""
    k = _norm_kind(kind)
    prompt = str((payload or {}).get("prompt") or "").strip()
    if not prompt:
        return None
    entry = {
        "kind": k,
        "prompt": prompt,
        "negative": str((payload or {}).get("negative") or ""),
        "lyrics": str((payload or {}).get("lyrics") or "") if k == "music" else "",
        "model": str((payload or {}).get("model") or "").strip(),
        "params": _clean_params((payload or {}).get("params")),
        "updated": time.time(),
    }
    with _LOCK:
        data = _load_unlocked()
        data["last"][k] = entry
        _save_unlocked(data)
    return dict(entry)


def get_last(kind: str) -> Optional[dict[str, Any]]:
    """Return the last prompt entry recorded for *kind*, or None."""
    k = _norm_kind(kind)
    with _LOCK:
        data = _load_unlocked()
    item = data["last"].get(k)
    return dict(item) if isinstance(item, dict) else None


# --------------------------------------------------------------------------- SD / A1111 formatting


def _model_display_name(model: Optional[str]) -> str:
    s = str(model or "").strip()
    if not s:
        return ""
    s = Path(s.replace("\\", "/")).stem
    return s


def _format_num(v: Any) -> str:
    f = float(v)
    return str(int(f)) if f.is_integer() else f"{f:.4f}".rstrip("0").rstrip(".")


def _format_loras_field(loras: Optional[Iterable[Any]]) -> str:
    parts: list[str] = []
    for item in loras or ():
        if isinstance(item, str) and item.strip():
            parts.append(f"{Path(item).stem}:1")
        elif isinstance(item, (list, tuple)) and item:
            name = Path(str(item[0])).stem
            strength = _format_num(item[1]) if len(item) > 1 and item[1] is not None else "1"
            parts.append(f"{name}:{strength}")
        elif isinstance(item, dict):
            name = item.get("name") or item.get("file") or item.get("lora")
            if name:
                st = item.get("strength")
                parts.append(f"{Path(str(name)).stem}:{_format_num(st) if st is not None else '1'}")
    return ", ".join(parts)


def format_a1111_parameters(
    prompt: str,
    negative: str = "",
    *,
    steps: Optional[int] = None,
    sampler: Optional[str] = None,
    scheduler: Optional[str] = None,
    cfg: Optional[float] = None,
    seed: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    model: Optional[str] = None,
    denoise: Optional[float] = None,
    loras: Optional[Iterable[Any]] = None,
    upscale_to: Optional[int] = None,
) -> str:
    """Format prompt & generation settings as A1111 / Civitai-compatible parameters text."""
    lines: list[str] = [str(prompt or "").strip()]
    neg = str(negative or "").strip()
    if neg:
        lines.append(f"Negative prompt: {neg}")

    meta_parts: list[str] = []
    if steps is not None:
        meta_parts.append(f"Steps: {int(steps)}")
    if sampler:
        s_key = str(sampler).strip()
        meta_parts.append(f"Sampler: {_COMFY_TO_A1111_SAMPLER.get(s_key.lower(), s_key)}")
    if scheduler:
        sc_key = str(scheduler).strip()
        meta_parts.append(f"Schedule type: {_COMFY_TO_A1111_SCHED.get(sc_key.lower(), sc_key)}")
    if cfg is not None:
        meta_parts.append(f"CFG scale: {_format_num(cfg)}")
    if seed is not None:
        meta_parts.append(f"Seed: {int(seed)}")
    if width and height:
        meta_parts.append(f"Size: {int(width)}x{int(height)}")
    mname = _model_display_name(model)
    if mname:
        meta_parts.append(f"Model: {mname}")
    if denoise is not None and float(denoise) < 0.999:
        meta_parts.append(f"Denoising strength: {_format_num(denoise)}")
    if upscale_to:
        meta_parts.append(f"Upscale to: {int(upscale_to)}")
    lora_str = _format_loras_field(loras)
    if lora_str:
        meta_parts.append(f'Loras: "{lora_str}"')
    if meta_parts:
        lines.append(", ".join(meta_parts))
    return "\n".join(line for line in lines if line != "")


def _is_latin1(s: str) -> bool:
    try:
        s.encode("latin-1")
        return True
    except UnicodeEncodeError:
        return False


def _add_png_text(pnginfo: Any, key: str, value: str) -> None:
    if _is_latin1(key) and _is_latin1(value):
        pnginfo.add_text(key, value)
    else:
        pnginfo.add_itxt(key, value)


def _build_exif_with_usercomment(parameters_text: str, existing_exif: Optional[bytes] = None) -> bytes:
    from PIL import Image

    exif = Image.Exif()
    if existing_exif:
        try:
            exif.load(existing_exif)
        except Exception:  # noqa: BLE001
            exif = Image.Exif()
    ifd = dict(exif.get_ifd(0x8769) or {})
    ifd[0x9286] = b"UNICODE\x00" + str(parameters_text).encode("utf-16-be")
    exif[0x8769] = ifd
    return exif.tobytes()


def embed_sd_metadata(image_path: Path | str, parameters_text: str) -> bool:
    """Write Stable Diffusion (A1111) parameters into a PNG, JPEG, or WebP file atomically."""
    p = Path(image_path)
    if not p.is_file() or not str(parameters_text or "").strip():
        return False
    ext = p.suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        return False

    from PIL import Image, PngImagePlugin

    fd, tmp_name = tempfile.mkstemp(prefix=p.stem + ".", suffix=ext, dir=str(p.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with Image.open(p) as img:
            if ext == ".png":
                pnginfo = PngImagePlugin.PngInfo()
                for k, v in (img.info or {}).items():
                    if k == "parameters" or not isinstance(k, str):
                        continue
                    if isinstance(v, str):
                        _add_png_text(pnginfo, k, v)
                _add_png_text(pnginfo, "parameters", parameters_text)
                img.save(tmp_path, format="PNG", pnginfo=pnginfo)
            else:
                exif_bytes = _build_exif_with_usercomment(parameters_text, img.info.get("exif"))
                fmt = "WEBP" if ext == ".webp" else "JPEG"
                save_kw: dict[str, Any] = {"exif": exif_bytes}
                if fmt == "JPEG":
                    save_kw["quality"] = 95
                elif fmt == "WEBP":
                    save_kw["quality"] = 95
                img.save(tmp_path, format=fmt, **save_kw)
        os.replace(tmp_path, p)
        return True
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- ComfyUI workflow inspection


def _resolve_linked_node(wf: dict[str, Any], val: Any, depth: int = 0) -> Optional[dict[str, Any]]:
    if depth > 6 or not isinstance(val, (list, tuple)) or not val:
        return None
    node = wf.get(str(val[0]))
    return node if isinstance(node, dict) else None


def _extract_clip_text(wf: dict[str, Any], val: Any, depth: int = 0) -> str:
    if isinstance(val, str):
        return val
    node = _resolve_linked_node(wf, val, depth)
    if not node or depth > 6:
        return ""
    inputs = node.get("inputs") or {}
    if isinstance(inputs.get("text"), str):
        return inputs["text"]
    if isinstance(inputs.get("text_g"), str) or isinstance(inputs.get("text_l"), str):
        return (inputs.get("text_g") or inputs.get("text_l") or "").strip()
    for key in ("conditioning", "positive", "negative"):
        if key in inputs:
            got = _extract_clip_text(wf, inputs[key], depth + 1)
            if got:
                return got
    return ""


def _resolve_model_from_link(wf: dict[str, Any], val: Any, depth: int = 0) -> str:
    node = _resolve_linked_node(wf, val, depth)
    if not node or depth > 8:
        return ""
    inputs = node.get("inputs") or {}
    for key in ("ckpt_name", "unet_name", "model_name"):
        if isinstance(inputs.get(key), str) and inputs[key].strip():
            return inputs[key].strip()
    if "model" in inputs:
        return _resolve_model_from_link(wf, inputs["model"], depth + 1)
    return ""


def extract_workflow_meta(
    wf: dict[str, Any],
    fallback_model: str = "",
    fallback_prompt: str = "",
    fallback_negative: str = "",
    image_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Extract generation parameters from a ComfyUI API workflow dict."""
    prompt_txt = fallback_prompt
    neg_txt = fallback_negative
    steps = cfg = seed = denoise = sampler = scheduler = width = height = None
    model_name = fallback_model
    loras: list[tuple[str, float]] = []

    if isinstance(wf, dict):
        # Prefer the main sampling pass (highest steps, or non-SeedVR2 KSampler first)
        samplers: list[dict[str, Any]] = []
        for node in wf.values():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            if ct in ("KSampler", "KSamplerAdvanced"):
                samplers.append(node)
        samplers.sort(
            key=lambda n: int((n.get("inputs") or {}).get("steps") or 0),
            reverse=True,
        )
        main_ks = samplers[0] if samplers else None
        if main_ks:
            kin = main_ks.get("inputs") or {}
            steps = kin.get("steps") if isinstance(kin.get("steps"), (int, float)) else None
            cfg = kin.get("cfg") if isinstance(kin.get("cfg"), (int, float)) else None
            seed = kin.get("seed") if isinstance(kin.get("seed"), int) else kin.get("noise_seed")
            denoise = kin.get("denoise") if isinstance(kin.get("denoise"), (int, float)) else None
            sampler = kin.get("sampler_name") if isinstance(kin.get("sampler_name"), str) else None
            scheduler = kin.get("scheduler") if isinstance(kin.get("scheduler"), str) else None
            if not prompt_txt:
                prompt_txt = _extract_clip_text(wf, kin.get("positive")) or ""
            if not neg_txt:
                neg_txt = _extract_clip_text(wf, kin.get("negative")) or ""
            if not model_name:
                model_name = _resolve_model_from_link(wf, kin.get("model")) or ""
            lat = _resolve_linked_node(wf, kin.get("latent_image"))
            if lat:
                lin = lat.get("inputs") or {}
                if isinstance(lin.get("width"), (int, float)) and isinstance(lin.get("height"), (int, float)):
                    width, height = int(lin["width"]), int(lin["height"])

        for node in wf.values():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            inputs = node.get("inputs") or {}
            if not model_name and ct in ("CheckpointLoaderSimple", "UNETLoader"):
                cand = inputs.get("ckpt_name") or inputs.get("unet_name")
                if isinstance(cand, str) and "seedvr2" not in cand.lower():
                    model_name = cand
            if ct in ("LoraLoader", "LoraLoaderModelOnly"):
                lname = inputs.get("lora_name")
                if isinstance(lname, str) and lname.strip():
                    strength = inputs.get("strength_model", 1.0)
                    loras.append((lname.strip(), float(strength if strength is not None else 1.0)))
            if (width is None or height is None) and ct in ("EmptyLatentImage", "EmptySD3LatentImage"):
                if isinstance(inputs.get("width"), (int, float)) and isinstance(inputs.get("height"), (int, float)):
                    width, height = int(inputs["width"]), int(inputs["height"])

    if image_path is not None and Path(image_path).is_file():
        try:
            from PIL import Image
            with Image.open(image_path) as im:
                width, height = im.size
        except Exception:  # noqa: BLE001
            pass

    return {
        "prompt": str(prompt_txt or "").strip(),
        "negative": str(neg_txt or "").strip(),
        "steps": int(steps) if isinstance(steps, (int, float)) else None,
        "sampler": sampler,
        "scheduler": scheduler,
        "cfg": float(cfg) if isinstance(cfg, (int, float)) else None,
        "seed": int(seed) if isinstance(seed, int) else None,
        "width": int(width) if width else None,
        "height": int(height) if height else None,
        "model": _model_display_name(model_name),
        "denoise": float(denoise) if isinstance(denoise, (int, float)) else None,
        "loras": loras,
    }


# --------------------------------------------------------------------------- SD / A1111 extraction


def _parse_kv_pairs(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in _KV_RE.finditer(line):
        k = m.group(1).strip()
        v = m.group(2).strip()
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            v = v[1:-1].replace('\\"', '"')
        if k:
            out[k] = v
    return out


def _strip_lora_tokens(prompt_text: str) -> tuple[str, list[dict[str, Any]]]:
    loras: list[dict[str, Any]] = []
    for m in _LORA_TAG_RE.finditer(prompt_text):
        try:
            loras.append({"name": m.group(1).strip(), "strength": float(m.group(2))})
        except ValueError:
            loras.append({"name": m.group(1).strip(), "strength": 1.0})
    return prompt_text, loras


def _parse_loras_kv(raw: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for part in str(raw or "").split(","):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            name, val = p.rsplit(":", 1)
            try:
                out.append({"name": name.strip(), "strength": float(val.strip())})
            except ValueError:
                out.append({"name": name.strip(), "strength": 1.0})
        else:
            out.append({"name": p, "strength": 1.0})
    return out


def parse_a1111_parameters(text: str) -> dict[str, Any]:
    """Parse A1111 / Forge / Civitai PNGInfo text into structured fields."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return {"found": False, "source": "a1111", "prompt": "", "negative": "", "model": "", "params": {}, "raw": ""}

    lines = raw.split("\n")
    param_line = ""
    if lines and _A1111_TAIL_KEY_RE.search(lines[-1]):
        param_line = lines.pop()

    neg_idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("Negative prompt:"):
            neg_idx = i
            break

    if neg_idx is not None:
        pos_text = "\n".join(lines[:neg_idx]).strip()
        neg_lines = [lines[neg_idx][len("Negative prompt:"):].lstrip()] + lines[neg_idx + 1:]
        neg_text = "\n".join(neg_lines).strip()
    else:
        pos_text = "\n".join(lines).strip()
        neg_text = ""

    _, inline_loras = _strip_lora_tokens(pos_text)
    kv = _parse_kv_pairs(param_line) if param_line else {}
    params: dict[str, Any] = {}

    if "Steps" in kv:
        try:
            params["steps"] = int(float(kv["Steps"]))
        except ValueError:
            pass
    if "CFG scale" in kv:
        try:
            params["cfg"] = float(kv["CFG scale"])
        except ValueError:
            pass
    if "Seed" in kv:
        try:
            params["seed"] = int(float(kv["Seed"]))
        except ValueError:
            pass
    if "Sampler" in kv:
        samp = kv["Sampler"].strip()
        params["sampler"] = _A1111_TO_COMFY_SAMPLER.get(samp.lower(), samp)
        params["sampler_label"] = samp
    if "Schedule type" in kv:
        sched = kv["Schedule type"].strip()
        params["scheduler"] = _A1111_TO_COMFY_SCHED.get(sched.lower(), sched)
        params["scheduler_label"] = sched
    if "Size" in kv and "x" in kv["Size"].lower():
        try:
            w_s, h_s = kv["Size"].lower().split("x", 1)
            params["width"] = int(w_s.strip())
            params["height"] = int(h_s.strip())
        except ValueError:
            pass
    if "Denoising strength" in kv:
        try:
            params["denoise"] = float(kv["Denoising strength"])
        except ValueError:
            pass
    if "Upscale to" in kv:
        try:
            params["upscale_to"] = int(float(kv["Upscale to"]))
        except ValueError:
            pass
    if "Model hash" in kv:
        params["model_hash"] = kv["Model hash"].strip()

    loras = list(inline_loras)
    if "Loras" in kv:
        for it in _parse_loras_kv(kv["Loras"]):
            if not any(x["name"] == it["name"] for x in loras):
                loras.append(it)
    elif "Lora hashes" in kv:
        for it in _parse_loras_kv(kv["Lora hashes"]):
            name = it["name"]
            if not any(x["name"] == name for x in loras):
                loras.append({"name": name, "strength": 1.0})
    if loras:
        params["loras"] = loras

    model = kv.get("Model", "").strip()
    found = bool(pos_text or neg_text or params or model)
    return {
        "found": found,
        "source": "a1111",
        "prompt": pos_text,
        "negative": neg_text,
        "model": model,
        "params": params,
        "raw": raw,
    }


def _decode_usercomment(val: Any) -> str:
    if isinstance(val, str):
        return val
    if not isinstance(val, (bytes, bytearray)):
        return ""
    raw = bytes(val)
    if len(raw) >= 8:
        prefix = raw[:8]
        body = raw[8:]
        if prefix.startswith(b"UNICODE"):
            for enc in ("utf-16-be", "utf-16-le", "utf-8"):
                try:
                    decoded = body.decode(enc)
                    # Strip stray replacement/null bytes only if clean
                    return decoded.rstrip("\x00")
                except UnicodeDecodeError:
                    continue
        elif prefix.startswith(b"ASCII"):
            return body.decode("utf-8", errors="replace").rstrip("\x00")
        elif prefix.startswith(b"JIS"):
            return body.decode("shift_jis", errors="replace").rstrip("\x00")
    if b"\x00" in raw[:16]:
        for enc in ("utf-16-be", "utf-16-le"):
            try:
                return raw.decode(enc).rstrip("\x00")
            except UnicodeDecodeError:
                pass
    return raw.decode("utf-8", errors="replace").rstrip("\x00")


def _extract_exif_parameters(img: Any) -> str:
    try:
        exif = img.getexif()
    except Exception:  # noqa: BLE001
        exif = None
    if exif:
        try:
            exif_ifd = exif.get_ifd(0x8769)
        except Exception:  # noqa: BLE001
            exif_ifd = None
        for container in (exif_ifd, exif):
            if isinstance(container, dict) and 0x9286 in container:
                txt = _decode_usercomment(container[0x9286]).strip()
                if txt:
                    return txt
    # Legacy JPEG EXIF / ImageDescription fallback
    raw_exif = (img.info or {}).get("exif")
    if isinstance(raw_exif, (bytes, bytearray)):
        from PIL import Image
        try:
            ex = Image.Exif()
            ex.load(bytes(raw_exif))
            ifd = ex.get_ifd(0x8769)
            if isinstance(ifd, dict) and 0x9286 in ifd:
                txt = _decode_usercomment(ifd[0x9286]).strip()
                if txt:
                    return txt
        except Exception:  # noqa: BLE001
            pass
    return ""


def extract_image_prompt(source: Path | str | bytes | bytearray) -> dict[str, Any]:
    """Extract prompt and generation parameters from a PNG, JPEG, or WebP image."""
    from PIL import Image

    if isinstance(source, (bytes, bytearray)):
        bio = io.BytesIO(bytes(source))
        img_ctx = Image.open(bio)
    else:
        img_ctx = Image.open(Path(source))

    with img_ctx as img:
        info = dict(img.info or {})
        width, height = img.size

        # 1. Standard A1111 / Forge / Civitai PNG `parameters`
        raw_params = info.get("parameters")
        if isinstance(raw_params, str) and raw_params.strip():
            parsed = parse_a1111_parameters(raw_params)
            if parsed.get("found"):
                parsed["params"].setdefault("width", width)
                parsed["params"].setdefault("height", height)
                return parsed

        # 2. JPEG / WebP EXIF UserComment (0x9286)
        exif_params = _extract_exif_parameters(img)
        if exif_params:
            parsed = parse_a1111_parameters(exif_params)
            if parsed.get("found"):
                parsed["params"].setdefault("width", width)
                parsed["params"].setdefault("height", height)
                return parsed

        # 3. ComfyUI PNG `prompt` API graph JSON
        raw_comfy = info.get("prompt")
        if isinstance(raw_comfy, str) and raw_comfy.strip().startswith("{"):
            try:
                wf = json.loads(raw_comfy)
                if isinstance(wf, dict):
                    meta = extract_workflow_meta(wf)
                    if not meta.get("width"):
                        meta["width"] = width
                        meta["height"] = height
                    params: dict[str, Any] = {}
                    for k in ("steps", "cfg", "seed", "width", "height", "denoise"):
                        if meta.get(k) is not None:
                            params[k] = meta[k]
                    if meta.get("sampler"):
                        params["sampler"] = meta["sampler"]
                    if meta.get("scheduler"):
                        params["scheduler"] = meta["scheduler"]
                    if meta.get("loras"):
                        params["loras"] = [{"name": n, "strength": s} for n, s in meta["loras"]]
                    found = bool(meta.get("prompt") or meta.get("negative") or params or meta.get("model"))
                    if found:
                        return {
                            "found": True,
                            "source": "comfyui",
                            "prompt": meta.get("prompt") or "",
                            "negative": meta.get("negative") or "",
                            "model": meta.get("model") or "",
                            "params": params,
                            "raw": raw_comfy,
                        }
            except ValueError:
                pass

        # 4. NovelAI PNG Description / Comment
        desc = info.get("Description")
        comment = info.get("Comment")
        if isinstance(desc, str) and desc.strip():
            params = {"width": width, "height": height}
            neg = ""
            if isinstance(comment, str) and comment.strip().startswith("{"):
                try:
                    cobj = json.loads(comment)
                    if isinstance(cobj, dict):
                        neg = str(cobj.get("uc") or "").strip()
                        for src_k, dst_k in (("steps", "steps"), ("scale", "cfg"), ("seed", "seed")):
                            if cobj.get(src_k) is not None:
                                params[dst_k] = cobj[src_k]
                except ValueError:
                    pass
            return {
                "found": True,
                "source": "novelai",
                "prompt": desc.strip(),
                "negative": neg,
                "model": str(info.get("Source") or "").strip(),
                "params": params,
                "raw": comment if isinstance(comment, str) else desc,
            }

    return {"found": False, "source": None, "prompt": "", "negative": "", "model": "", "params": {}, "raw": ""}
