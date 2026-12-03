"""Optional inference engines besides llama.cpp, plus unified engine updater.

All engines are prebuilt downloads (nothing is compiled) and all run every
GPU. llama.cpp stays the default; another engine is only offered for a model
whose GGUF architecture it supports, only installed after the user says yes,
and the answer is saved per model in config["engine_choice"].

Which architectures each engine runs is read online from that engine's own
source at a release tag and cached in <data>/engine_support.json, so asking is
instant. The list is only rebuilt when the user installs or updates that
engine, on an online check that finds it missing, or on a forced rebuild. Boot
never touches the network. A built-in list covers the
time before the first read.

Interface for server.py / cli.py / tray.py / dashboard:
    supported(info)            -> [Engine]        other engines that can run this model
    pending_question(info)     -> Engine | None   ask about this one (no saved answer yet)
    question_text(eng, info)   -> str
    answer(info, eng_id, yes)  -> None            save the answer
    chosen(info)               -> Engine          engine to use now (falls back to llama.cpp)
    set_engine(model, id)      -> None            config/CLI; "" clears the answer
    refresh_support(force=False, online=False) -> dict   default: local only (boot); online=True: latest-version
                                                  check + fill missing/outdated lists; force=True: re-read all
    refresh_engine(id)         -> str             re-read one engine's list (install/update do this)
    check_updates()            -> {id: {"installed", "latest", "update_available"}}
    all_status(online=False)   -> [dict]          unified status across llamacpp, strata, koboldcpp, ik_llama, comfyui
    start_update(engine_id)    -> dict            background update for one engine id or "all"
    update_state()             -> dict            background updater progress/results snapshot
    auto_update_mode()         -> str             "off" | "check" | "auto" (default "check")
    set_auto_update(mode)      -> str             save auto_update_engines setting
    tune_question(info)        -> str | None      ask before tuning Strata (once per Strata version)
    tune_answer(info, yes)     -> None            yes = tune on the next start, no = ask after next update
    eng.installed() / eng.install(progress=None) / eng.update(progress=None)
    eng.start(info, port, ctx, cfg) -> Popen | None (None: runs detached, use eng.stop)
    eng.stop(port) / eng.api_base(port) / eng.health_path
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import config, net

LLAMACPP = "llamacpp"
STRATA = "strata"
COMFYUI = "comfyui"
COMFYUI_REPO = "comfyanonymous/ComfyUI"
AUTO_UPDATE_MODES = ("off", "check", "auto")
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
GH_API = "https://api.github.com/repos/{repo}/releases/latest"
RAW = "https://raw.githubusercontent.com/{repo}/{ref}/{path}"
_ARCH_RE = re.compile(r'\{\s*LLM_ARCH_[A-Z0-9_]+\s*,\s*"([^"]+)"\s*\}')
_SET_RE = re.compile(r"ENGINE_ARCHITECTURES\s*=\s*new\s+Set\(\[([^\]]*)\]\)")
_COMFY_VER_RE = re.compile(r'__version__\s*=\s*["\']([^"\']+)["\']')


# --- helpers -----------------------------------------------------------------

def _local() -> Path:
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
    return Path(base) if base else Path.home() / ".local" / "share"


def _root() -> Path:
    p = config.data_dir() / "engines"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cache_path() -> Path:
    return config.data_dir() / "engine_support.json"


def _read_cache() -> dict:
    try:
        d = json.loads(_cache_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_cache(d: dict) -> None:
    p = _cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def _text(url: str) -> str:
    r = net.get(url, timeout=30)
    r.raise_for_status()
    return r.text


def _json(url: str) -> Any:
    r = net.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def parse_llama_arches(src: str) -> list[str]:
    return sorted({a for a in _ARCH_RE.findall(src) if a not in ("(unknown)", "clip")})


def parse_strata_arches(src: str) -> list[str]:
    m = _SET_RE.search(src)
    return sorted({a or b for a, b in re.findall(r"'([^']+)'|\"([^\"]+)\"", m.group(1))}) if m else []


def _kv(cfg: dict) -> str:
    return str(cfg.get("cache_type") or cfg.get("kv_cache_type") or "f16").lower()


def _gpus() -> list[dict]:
    try:
        from . import hw
        return [g for g in hw.detect_gpus() if str(g.get("vendor", "nvidia")).lower().startswith("nv")] or hw.detect_gpus()
    except Exception:  # noqa: BLE001
        return []


def _main_gpu_first(gpus: list[dict]) -> list[int]:
    """GPU indexes, the best-connected / biggest card first (it gets the main role)."""
    from . import hw
    idx = list(range(len(gpus)))
    try:
        idx.sort(key=lambda i: (hw.link_score(gpus[i]), gpus[i].get("vram_mb", 0)), reverse=True)
    except Exception:  # noqa: BLE001
        pass
    return [int(gpus[i].get("index", i)) for i in idx]


def _is_gguf(info) -> bool:
    return str(getattr(info, "path", "") or "").lower().endswith(".gguf")


# --- engines -----------------------------------------------------------------

class Engine:
    id = ""
    name = ""
    blurb = ""
    repo = ""
    health_path = "/v1/models"
    builtin_arches: tuple[str, ...] = ()

    # support -------------------------------------------------------------
    def fetch_arches(self, tag: str) -> list[str]:
        raise NotImplementedError

    def arches(self) -> set[str]:
        c = _read_cache().get(self.id) or {}
        return set(c.get("arches") or self.builtin_arches)

    def supports(self, info) -> bool:
        return _is_gguf(info) and (getattr(info, "arch", "") or "").lower() in self.arches()

    def latest_tag(self) -> str:
        return str(_json(GH_API.format(repo=self.repo))["tag_name"])

    # install / run -------------------------------------------------------
    def installed(self) -> bool:
        raise NotImplementedError

    def installed_version(self) -> Optional[str]:
        return (_read_cache().get("_installed") or {}).get(self.id)

    def _mark_installed(self, tag: str) -> None:
        c = _read_cache()
        c.setdefault("_installed", {})[self.id] = tag
        _write_cache(c)
        try:  # the user installed/updated it: rebuild its supported list now
            refresh_engine(self.id)
        except Exception:  # noqa: BLE001
            pass

    def install(self, progress: Optional[Callable] = None) -> None:
        raise NotImplementedError

    def update(self, progress: Optional[Callable] = None) -> None:
        self.install(progress=progress, force=True)  # type: ignore[call-arg]

    def command(self, info, port: int, ctx: int, cfg: dict) -> list[str]:
        raise NotImplementedError

    def env(self, info, port: int, ctx: int, cfg: dict) -> dict:
        return dict(os.environ)

    def start(self, info, port: int, ctx: int, cfg: dict | None = None):
        cfg = cfg if cfg is not None else config.load()
        config.logs_dir().mkdir(parents=True, exist_ok=True)
        out = open(config.logs_dir() / f"{self.id}.log", "ab")
        return subprocess.Popen(self.command(info, port, ctx, cfg), stdout=out, stderr=subprocess.STDOUT,
                                env=self.env(info, port, ctx, cfg), creationflags=_NO_WINDOW)

    def stop(self, port: int) -> None:
        pass  # the caller kills the Popen it got from start()

    def api_base(self, port: int) -> str:
        return f"http://127.0.0.1:{port}/v1"


class LlamaCpp(Engine):
    """Marker for the built-in engine; server.py keeps launching it itself."""
    id = LLAMACPP
    name = "llama.cpp"
    blurb = "default engine"
    health_path = "/health"

    def supports(self, info) -> bool:
        return True

    def installed(self) -> bool:
        from . import engine
        try:
            engine.server_exe()
            return True
        except Exception:  # noqa: BLE001
            return False

    def installed_version(self) -> Optional[str]:
        from . import engine
        return engine.current()

    def latest_tag(self) -> str:
        from . import engine
        return engine.latest_build()

    def install(self, progress=None, force=False) -> None:
        from . import engine
        engine.install(progress=progress)

    def command(self, info, port, ctx, cfg):
        raise RuntimeError("llama.cpp is launched by server.py")


class Strata(Engine):
    """Strata (Niko1221/Strata, MIT, prebuilt). Runs its own engines for a few
    architectures; the list is read from app/host/server/local-models.mjs."""
    id = "strata"
    name = "Strata"
    blurb = "specialised engine, much faster for the model families it supports"
    repo = "Niko1221/Strata"
    builtin_arches = ("hy4", "hy4flash", "inkling2", "inkling2_loop", "qwen35moe", "qwen4exp")

    def fetch_arches(self, tag):
        src = _text(RAW.format(repo=self.repo, ref=tag, path="app/host/server/local-models.mjs"))
        return parse_strata_arches(src)

    def exe(self) -> Optional[Path]:
        bin_dir = _local() / "Strata" / "terminal" / "current" / "bin"
        for n in ("strata.exe", "strata.cmd", "strata.bat", "strata"):
            if (bin_dir / n).exists():
                return bin_dir / n
        w = shutil.which("strata")
        if w:
            return Path(w)
        home = Path.home() / ".local" / "bin" / "strata"
        return home if home.exists() else None

    def installed(self) -> bool:
        return self.exe() is not None

    def install(self, progress=None, force=False) -> None:
        """Strata's official installer (user folder, no admin, checks SHA-256 and
        its signed feed). Saved to a file and run, never piped into iex."""
        if self.installed() and not force:
            return
        if self.installed():
            r = subprocess.run([str(self.exe()), "update"], capture_output=True, text=True,
                               creationflags=_NO_WINDOW, timeout=3600)
        else:
            d = _root() / "strata"
            d.mkdir(parents=True, exist_ok=True)
            base = f"https://github.com/{self.repo}/releases/latest/download/"
            if os.name == "nt":
                s = net.download(base + "install.ps1", d / "install.ps1", progress=progress)
                cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(s)]
            else:
                s = net.download(base + "install.sh", d / "install.sh", progress=progress)
                cmd = ["sh", str(s)]
            r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW, timeout=3600)
        (config.logs_dir() / "strata-install.log").write_text((r.stdout or "") + (r.stderr or ""), encoding="utf-8")
        if r.returncode != 0 or not self.installed():
            raise RuntimeError("Strata install failed, see logs\\strata-install.log")
        try:
            self._mark_installed(self.latest_tag())
        except Exception:  # noqa: BLE001
            pass

    def command(self, info, port, ctx, cfg):
        kv = _kv(cfg)
        kv = "q4_0" if "q4" in kv else ("int8" if "q8" in kv else "fp16")
        cmd = [str(self.exe()), "launch", "--model-path", str(info.path), "--custom-label", info.name,
               "--context", str(int(ctx)), "--kv", kv, "--access", "local", "--port", str(port),
               "--no-api-key", "--no-tui", "--yes", "--restart",
               # full quality on any Strata version: never skip experts or bias routing
               "--set", "STRATA_ROUTE_TAIL_SKIP=0", "--set", "STRATA_ROUTE_PRIOR=0"]
        order = _main_gpu_first(_gpus())
        # Always every GPU. Strata takes --gpu OR --gpu-roles, never both:
        # several cards -> roles (best-linked card is main, the rest help).
        if len(order) > 1:
            cmd += ["--gpu-roles", ",".join(f"{g}={'main' if i == 0 else 'helper'}" for i, g in enumerate(order))]
        elif order:
            cmd += ["--gpu", str(order[0])]
        cmd += _tune_flags(info, cfg)
        return cmd

    def installed_version(self) -> Optional[str]:
        if not self.installed():
            return None
        cached = super().installed_version()
        if cached:
            return cached
        v = self.version()
        return f"v{v}" if (v and not v.startswith("v")) else v

    def version(self) -> Optional[str]:
        """Version Strata itself reports (also catches updates run outside
        MiniLlama). Cached until the install folder changes."""
        exe = self.exe()
        if not exe:
            return None
        cur_dir = exe.parent.parent
        for vf in (cur_dir / "VERSION", cur_dir / "package.json"):
            if vf.is_file():
                try:
                    txt = vf.read_text(encoding="utf-8", errors="replace").strip()
                    if vf.name == "package.json":
                        ver_val = str(json.loads(txt).get("version") or "").strip()
                        if ver_val:
                            return ver_val
                    elif txt:
                        return txt.lstrip("v")
                except Exception:  # noqa: BLE001
                    pass
        try:
            key = (str(exe), cur_dir.stat().st_mtime)
        except OSError:
            key = (str(exe), 0)
        if self._ver_cache and self._ver_cache[0] == key:
            return self._ver_cache[1]
        try:
            r = subprocess.run([str(exe), "--version"], capture_output=True, text=True,
                               creationflags=_NO_WINDOW, timeout=60)
            m = re.search(r"strata\s+(\d+(?:\.\d+)+)", (r.stdout or "") + (r.stderr or ""))
            v = m.group(1) if m else None
        except Exception:  # noqa: BLE001
            v = None
        self._ver_cache = (key, v)
        return v

    _ver_cache: Optional[tuple] = None

    def start(self, info, port, ctx, cfg=None):
        """`strata launch --no-tui` serves in the background and returns."""
        cfg = cfg if cfg is not None else config.load()
        with open(config.logs_dir() / "strata.log", "ab") as out:
            r = subprocess.run(self.command(info, port, ctx, cfg), stdout=out, stderr=subprocess.STDOUT,
                               creationflags=_NO_WINDOW, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"Strata could not start {info.name}, see logs\\strata.log")
        _tune_done(info, cfg)
        return None

    def stop(self, port: int) -> None:
        exe = self.exe()
        if exe:
            subprocess.run([str(exe), "launch", "--stop"], capture_output=True, creationflags=_NO_WINDOW, timeout=120)


class KoboldCpp(Engine):
    """KoboldCpp (LostRuins/koboldcpp, one prebuilt exe). Architectures are read
    from src/llama-arch.cpp at the release tag."""
    id = "koboldcpp"
    name = "KoboldCpp"
    blurb = "llama.cpp-based engine with its own speed tricks"
    repo = "LostRuins/koboldcpp"
    health_path = "/api/v1/model"
    builtin_arches = ("gemma3", "llama", "mistral3", "qwen2", "qwen3", "qwen3moe")

    def fetch_arches(self, tag):
        return parse_llama_arches(_text(RAW.format(repo=self.repo, ref=tag, path="src/llama-arch.cpp")))

    def path(self) -> Path:
        return _root() / "koboldcpp" / ("koboldcpp.exe" if os.name == "nt" else "koboldcpp")

    def installed(self) -> bool:
        return self.path().exists()

    def _cuda(self) -> bool:
        try:
            from . import hw
            return hw.best_backend(hw.detect_gpus()) == "cuda"
        except Exception:  # noqa: BLE001
            return False

    def _asset_name(self) -> str:
        if sys.platform == "darwin":
            return "koboldcpp-mac-arm64"
        if os.name == "nt":
            return "koboldcpp.exe" if self._cuda() else "koboldcpp-nocuda.exe"
        return "koboldcpp-linux-x64" if self._cuda() else "koboldcpp-linux-x64-nocuda"

    def install(self, progress=None, force=False) -> None:
        if self.installed() and not force:
            return
        rel = _json(GH_API.format(repo=self.repo))
        want = self._asset_name()
        asset = next((a for a in rel.get("assets", []) if a.get("name") == want), None)
        if not asset:
            raise RuntimeError(f"KoboldCpp {rel.get('tag_name')} has no {want}")
        sha = (asset.get("digest") or "").split(":", 1)[-1] or None
        dest = self.path()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        net.download(asset["browser_download_url"], tmp, progress=progress, sha256=sha, resume=True)
        os.replace(tmp, dest)
        if os.name != "nt":
            dest.chmod(0o755)
        self._mark_installed(str(rel.get("tag_name")))

    def command(self, info, port, ctx, cfg):
        kv = _kv(cfg)
        cmd = [str(self.path()), "--model", str(info.path), "--host", "127.0.0.1", "--port", str(port),
               "--contextsize", str(int(ctx)), "--gpulayers", "999", "--skiplauncher", "--quiet"]
        if cfg.get("fa", True):
            cmd += ["--flashattention", "--quantkv", "2" if "q4" in kv else ("1" if "q8" in kv else "0")]
        gpus = _gpus()
        if self._asset_name() in ("koboldcpp.exe", "koboldcpp-linux-x64"):
            # "normal" with no GPU id = every CUDA card; split by VRAM like llama.cpp
            cmd += ["--usecublas", "normal"]
            if len(gpus) > 1:
                cmd += ["--tensor_split", *[str(max(1, int(g.get("vram_mb", 1)) // 1024)) for g in gpus]]
        elif gpus:
            cmd += ["--usevulkan", *[str(i) for i in range(len(gpus))]]
        if getattr(info, "mmproj", None):
            cmd += ["--mmproj", str(info.mmproj)]
        return cmd


class IkLlama(Engine):
    """ik_llama.cpp, ready-made Windows/Linux CUDA builds from Thireus/ik_llama.cpp
    releases (nothing compiled here). Same GGUF files and same server API as
    llama.cpp, often faster when the KV cache or experts sit in RAM.
    Architectures are read from src/llama-arch.cpp at the release tag."""
    id = "ik_llama"
    name = "ik_llama.cpp"
    blurb = "llama.cpp fork that is often faster when part of the model or cache sits in RAM"
    repo = "Thireus/ik_llama.cpp"
    health_path = "/health"
    cuda = "12.8"  # runs on every recent NVIDIA driver, Blackwell included
    builtin_arches = ("inkling2_loop", "llama", "qwen3", "qwen3moe", "qwen35", "qwen35moe")

    def fetch_arches(self, tag):
        return parse_llama_arches(_text(RAW.format(repo=self.repo, ref=tag, path="src/llama-arch.cpp")))

    def home(self) -> Path:
        return _root() / "ik_llama"

    def exe(self) -> Optional[Path]:
        cur = self.home() / "current"
        if not cur.exists():
            return None
        n = "llama-server.exe" if os.name == "nt" else "llama-server"
        return next(iter(sorted(cur.rglob(n))), None)

    def installed(self) -> bool:
        return self.exe() is not None

    def _asset_names(self, tag: str) -> list[str]:
        plat = "win" if os.name == "nt" else "ubuntu"
        tail = f"{tag}-bin-{plat}-cuda-{self.cuda}-x64-avx2.zip"
        return [f"ik_llama-main-{tail}", f"ik_llama-cudart-main-{tail}"]

    def install(self, progress=None, force=False) -> None:
        if self.installed() and not force:
            return
        from . import engine
        try:
            from . import hw
            if hw.best_backend(hw.detect_gpus()) != "cuda":
                raise RuntimeError("the ready-made ik_llama.cpp builds need an NVIDIA GPU")
        except ImportError:
            pass
        rel = _json(GH_API.format(repo=self.repo))
        tag = str(rel.get("tag_name"))
        by_name = {a.get("name"): a for a in rel.get("assets", [])}
        dl = self.home() / "download"
        dl.mkdir(parents=True, exist_ok=True)
        new = self.home() / "new"
        shutil.rmtree(new, ignore_errors=True)
        for want in self._asset_names(tag):
            asset = by_name.get(want)
            if not asset:
                raise RuntimeError(f"ik_llama.cpp {tag} has no {want}")
            sha = (asset.get("digest") or "").split(":", 1)[-1] or None
            arc = net.download(asset["browser_download_url"], dl / want, progress=progress, sha256=sha, resume=True)
            engine._safe_extract(Path(arc), new)
        exe = "llama-server.exe" if os.name == "nt" else "llama-server"
        found = next(iter(new.rglob(exe)), None)
        if not found:
            raise RuntimeError(f"ik_llama.cpp {tag}: {exe} missing from the download")
        # CUDA runtime DLLs must sit next to the server exe
        for dll in new.rglob("*.dll"):
            if dll.parent != found.parent and not (found.parent / dll.name).exists():
                shutil.copy2(dll, found.parent / dll.name)
        if os.name != "nt":
            found.chmod(0o755)
        cur = self.home() / "current"
        if cur.exists():
            old = self.home() / f"old-{int(time.time())}"
            os.replace(cur, old)
            shutil.rmtree(old, ignore_errors=True)
        os.replace(new, cur)
        for f in dl.glob("*.zip"):
            f.unlink(missing_ok=True)
        self._mark_installed(tag)

    def command(self, info, port, ctx, cfg):
        kv = _kv(cfg)
        kv = "q4_0" if "q4" in kv else ("q8_0" if "q8" in kv else "f16")
        cmd = [str(self.exe()), "-m", str(info.path), "--host", "127.0.0.1", "--port", str(port),
               "-c", str(int(ctx)), "-ngl", "999", "-ctk", kv, "-ctv", kv, "--jinja"]
        if cfg.get("fa", True):
            cmd += ["-fa"]
        gpus = _gpus()
        if len(gpus) > 1:  # always every GPU, split by VRAM, best-linked card is main
            order = _main_gpu_first(gpus)
            cmd += ["--split-mode", "layer", "-ts", ",".join(str(max(1, int(g.get("vram_mb", 1)) // 1024)) for g in gpus),
                    "-mg", str(order[0])]
        if ctx > 65536 and cfg.get("kv_ram", "auto") != "off":
            cmd += ["-nkvo"]
        if getattr(info, "mmproj", None):
            cmd += ["--mmproj", str(info.mmproj)]
        return cmd

    def env(self, info, port, ctx, cfg):
        e = dict(os.environ)
        e.pop("CUDA_VISIBLE_DEVICES", None)  # every GPU
        return e


ENGINES: dict[str, Engine] = {e.id: e for e in (LlamaCpp(), Strata(), KoboldCpp(), IkLlama())}


# --- support cache / updates ----------------------------------------------------

def _reread(c: dict, e: Engine, tag: str) -> str:
    arches = e.fetch_arches(tag)
    if not arches:
        return f"{tag}: no architecture list found, kept the old one"
    c[e.id] = {"version": tag, "arches": arches, "checked": int(time.time())}
    return f"updated to {tag} ({len(arches)} architectures)"


def refresh_support(force: bool = False, online: bool = False) -> dict:
    """Default (boot path): local only, no network; reports what is cached.
    online=True (engine commands/status): also look up each engine's latest
    release so an update can be offered, and fill a missing list or one built
    for an older version than the one installed.
    force=True (`minillama cache rebuild`): re-read every list online.
    Failures keep the old cache."""
    c = _read_cache()
    report = {}
    for e in ENGINES.values():
        if e.id == LLAMACPP:
            continue
        old = c.get(e.id) or {}
        if not (force or online):
            report[e.id] = f"cached ({old.get('version') or 'built-in list'})"
            continue
        try:
            inst = e.installed_version() if e.installed() else None
            tag = e.latest_tag()
            c.setdefault("_latest", {})[e.id] = tag
            if force or not old.get("arches"):
                report[e.id] = _reread(c, e, inst or tag)
            elif inst and old.get("version") != inst:
                report[e.id] = _reread(c, e, inst)
            else:
                report[e.id] = f"cached ({old.get('version')}), latest {tag}"
        except Exception as exc:  # noqa: BLE001
            report[e.id] = f"check failed: {exc}"
    if force or online:
        _write_cache(c)
    return report


def refresh_engine(engine_id: str) -> str:
    """Re-read one engine's list for the version now installed (after install/update)."""
    e = get(engine_id)
    c = _read_cache()
    tag = e.installed_version() or e.latest_tag()
    msg = _reread(c, e, tag)
    _write_cache(c)
    return msg


def check_updates() -> dict:
    """Installed engines vs. the latest release seen by refresh_support()."""
    c = _read_cache()
    out = {}
    for e in ENGINES.values():
        if e.id == LLAMACPP or not e.installed():
            continue
        cur, latest = e.installed_version(), (c.get("_latest") or {}).get(e.id)
        out[e.id] = {"installed": cur, "latest": latest, "update_available": bool(latest and cur and latest != cur)}
    return out


# --- per-model choice -----------------------------------------------------------

def get(engine_id: str) -> Engine:
    return ENGINES.get(engine_id) or ENGINES[LLAMACPP]


def supported(info) -> list[Engine]:
    out = []
    for e in ENGINES.values():
        if e.id == LLAMACPP:
            continue
        try:
            if e.supports(info):
                out.append(e)
        except Exception:  # noqa: BLE001
            pass
    return out


def _choices() -> dict[str, str]:
    c = config.load().get("engine_choice") or {}
    return dict(c) if isinstance(c, dict) else {}


def saved(info) -> Optional[str]:
    return _choices().get(info.name)


def pending_question(info) -> Optional[Engine]:
    """First engine to ask about (Strata, KoboldCpp, ik_llama.cpp order), or None."""
    if config.load().get("engine_prompt", True) is False or saved(info):
        return None
    opts = supported(info)
    return opts[0] if opts else None


def question_text(eng: Engine, info) -> str:
    state = "already installed" if eng.installed() else "not installed yet, it downloads only if you say yes"
    return (f"{eng.name} supports {info.name} ({eng.blurb}; {state}).\n"
            f"Use {eng.name} for this model instead of llama.cpp?")


def answer(info, engine_id: str, yes: bool) -> None:
    c = _choices()
    c[info.name] = engine_id if yes else LLAMACPP
    config.update(engine_choice=c)


def set_engine(model_name: str, engine_id: str) -> None:
    c = _choices()
    if engine_id:
        if engine_id not in ENGINES:
            raise ValueError(f"unknown engine {engine_id}; choose from {', '.join(ENGINES)}")
        c[model_name] = engine_id
    else:
        c.pop(model_name, None)
    config.update(engine_choice=c)


def chosen(info) -> Engine:
    """Engine to use now. Never installs; unsupported or missing -> llama.cpp."""
    e = get(saved(info) or LLAMACPP)
    if e.id != LLAMACPP and (not e.supports(info) or not e.installed()):
        return ENGINES[LLAMACPP]
    return e


# --- Strata tuning ----------------------------------------------------------
# Strata's tuner finds the fastest settings for a model on this machine (a few
# minutes of full GPU load) and stores the result; later starts reuse it with
# no measuring. MiniLlama never tunes on its own: once per Strata version
# (fresh install or update) it asks, and only a yes measures. Settings that
# change answers (--tune-allow-small, --turbo) are never used.
# config["strata_tune"] = {model: {"tuned": ver, "declined": ver, "pending": bool}}

def _tune_state(cfg: dict | None = None) -> dict:
    t = (cfg if cfg is not None else config.load()).get("strata_tune") or {}
    return dict(t) if isinstance(t, dict) else {}


def _tunable(info) -> bool:
    """Strata's own engines for Inkling-2 and Hy4 set speed and memory placement
    themselves and skip --tune (Strata: "Inkling-2-Mini needs no tuning")."""
    a = (getattr(info, "arch", "") or "").lower()
    return not (a.startswith("inkling") or a.startswith("hy4") or "inkling" in info.name.lower())


def _tune_flags(info, cfg: dict) -> list[str]:
    if not _tunable(info):
        return []
    st = _tune_state(cfg).get(info.name) or {}
    if st.get("pending"):
        return ["--tune", "quick", "--retune"]  # user opted in: measure now
    if st.get("tuned"):
        return ["--tune", "quick"]  # reuse the stored result, no measuring
    return []


def _tune_done(info, cfg: dict) -> None:
    t = _tune_state(cfg)
    st = dict(t.get(info.name) or {})
    if not st.get("pending"):
        return
    st.pop("pending", None)
    st["tuned"] = ENGINES[STRATA].version() or "?"
    t[info.name] = st
    config.update(strata_tune=t)


def tune_question(info) -> Optional[str]:
    """Question to show when this model runs on Strata and Strata was installed
    or updated since it was last tuned (or the tune was declined). None = don't ask."""
    e = ENGINES[STRATA]
    if saved(info) != STRATA or not e.installed() or not _tunable(info):
        return None
    v = e.version()
    if not v:
        return None
    st = _tune_state().get(info.name) or {}
    if st.get("pending") or v in (st.get("tuned"), st.get("declined")):
        return None
    what = "was updated" if st else "is new for this model"
    return (f"Strata {v} {what}. Tune {info.name} for your GPUs now?\n"
            f"It measures for a few minutes at full GPU load on the next start, then saves the "
            f"fastest settings (answers stay exactly the same). Ask again after the next Strata update.")


def tune_answer(info, yes: bool) -> None:
    """Save the answer for this Strata version. Yes = tune on the next start."""
    t = _tune_state()
    st = dict(t.get(info.name) or {})
    v = ENGINES[STRATA].version() or "?"
    if yes:
        st["pending"] = True
        st.pop("declined", None)
    else:
        st["declined"] = v
        st.pop("pending", None)
    t[info.name] = st
    config.update(strata_tune=t)


def status() -> list[dict[str, Any]]:
    c = _read_cache()
    return [{"id": e.id, "name": e.name, "installed": e.installed(), "version": e.installed_version(),
             "latest": (c.get("_latest") or {}).get(e.id), "arches": len(e.arches()) if e.id != LLAMACPP else None}
            for e in ENGINES.values()]


# --- ComfyUI helper & unified all-engine updater -----------------------------

def _norm_ver(ver: Optional[str]) -> str:
    s = str(ver or "").strip().lower()
    if s.startswith("v") and len(s) > 1 and s[1].isdigit():
        s = s[1:]
    return s


def _find_git(comfy_home: Optional[Path] = None) -> Optional[str]:
    if comfy_home is not None:
        for rel in (
            ("git", "cmd", "git.exe"),
            ("git", "bin", "git.exe"),
            ("git", "bin", "git"),
            ("MinGit", "cmd", "git.exe"),
        ):
            cand = comfy_home.joinpath(*rel)
            if cand.is_file():
                return str(cand)
    return shutil.which("git")


def _read_comfy_version_py(repo_dir: Path) -> Optional[str]:
    vf = repo_dir / "comfyui_version.py"
    if not vf.is_file():
        return None
    try:
        m = _COMFY_VER_RE.search(vf.read_text(encoding="utf-8", errors="replace"))
        return m.group(1).strip() if m else None
    except OSError:
        return None


def _read_git_head_file(repo_dir: Path) -> Optional[str]:
    git_entry = repo_dir / ".git"
    if not git_entry.exists():
        return None
    git_dir = git_entry
    if git_entry.is_file():
        try:
            raw = git_entry.read_text(encoding="utf-8", errors="replace").strip()
            if raw.lower().startswith("gitdir:"):
                target = Path(raw.split(":", 1)[1].strip())
                git_dir = target if target.is_absolute() else (repo_dir / target)
        except OSError:
            return None
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head = head_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if head.startswith("ref:"):
        ref_name = head.split(":", 1)[1].strip()
        ref_path = git_dir / ref_name
        if ref_path.is_file():
            try:
                sha = ref_path.read_text(encoding="utf-8", errors="replace").strip()
                return sha[:7] if sha else None
            except OSError:
                return None
        packed = git_dir / "packed-refs"
        if packed.is_file():
            try:
                for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_name:
                        return parts[0][:7]
            except OSError:
                return None
        return ref_name.rsplit("/", 1)[-1] or None
    return head[:7] if head else None


class ComfyUI:
    """Status and safe git-based updater for a local ComfyUI installation."""

    id = COMFYUI
    name = "ComfyUI"
    kind = "media"
    repo = COMFYUI_REPO

    def home(self) -> Path:
        from . import comfy
        return comfy.home()

    def repo_dir(self) -> Path:
        from . import comfy
        try:
            return comfy._comfy_root()
        except Exception:  # noqa: BLE001
            return self.home() / "ComfyUI"

    def installed(self) -> bool:
        from . import comfy
        try:
            return bool(comfy.installed())
        except Exception:  # noqa: BLE001
            return False

    def has_git(self) -> bool:
        return (self.repo_dir() / ".git").exists()

    def can_update(self) -> bool:
        return self.installed() and self.has_git()

    def installed_version(self) -> Optional[str]:
        if not self.installed():
            return None
        rdir = self.repo_dir()
        pyver = _read_comfy_version_py(rdir)
        if self.has_git():
            git = _find_git(self.home())
            if git:
                try:
                    r = subprocess.run(
                        [git, "-C", str(rdir), "describe", "--tags", "--exact-match"],
                        capture_output=True, text=True, creationflags=_NO_WINDOW, timeout=15,
                    )
                    if r.returncode == 0 and (r.stdout or "").strip():
                        return r.stdout.strip()
                except Exception:  # noqa: BLE001
                    pass
                if pyver:
                    return pyver
                try:
                    r = subprocess.run(
                        [git, "-C", str(rdir), "rev-parse", "--short", "HEAD"],
                        capture_output=True, text=True, creationflags=_NO_WINDOW, timeout=15,
                    )
                    if r.returncode == 0 and (r.stdout or "").strip():
                        return r.stdout.strip()
                except Exception:  # noqa: BLE001
                    pass
            return pyver or _read_git_head_file(rdir)
        return pyver or "portable"

    def latest_tag(self) -> str:
        return str(_json(GH_API.format(repo=self.repo))["tag_name"])

    def status(self, latest: Optional[str] = None, online: bool = False) -> dict[str, Any]:
        inst = self.installed()
        ver = self.installed_version() if inst else None
        if online:
            try:
                latest = self.latest_tag()
                c = _read_cache()
                c.setdefault("_latest", {})[self.id] = latest
                _write_cache(c)
            except Exception:  # noqa: BLE001
                pass
        has_git = inst and self.has_git()
        upd = bool(
            inst
            and ver
            and latest
            and ver != "portable"
            and _norm_ver(latest) != _norm_ver(ver)
        )
        return {
            "id": self.id,
            "name": self.name,
            "installed": inst,
            "version": ver,
            "latest": latest,
            "update_available": upd,
            "kind": self.kind,
            "can_update": bool(has_git),
            "portable": bool(inst and not has_git),
        }

    def update(self, progress: Optional[Callable] = None, force: bool = False) -> dict[str, Any]:
        if not self.installed():
            raise RuntimeError("ComfyUI is not installed")
        if not self.has_git():
            msg = (
                "ComfyUI is a portable install without .git; update it with "
                "ComfyUI's built-in updater or a fresh portable release."
            )
            if progress:
                progress(1, 1)
            return {
                "updated": False,
                "status": "portable",
                "version": self.installed_version(),
                "message": msg,
            }
        git = _find_git(self.home())
        if not git:
            raise RuntimeError("git is not installed or not on PATH; cannot update ComfyUI")
        rdir = self.repo_dir()
        if progress:
            progress(0, 1)

        def _git(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
            return subprocess.run(
                [git, "-C", str(rdir), *args],
                capture_output=True, text=True, creationflags=_NO_WINDOW, timeout=timeout,
            )

        log_parts: list[str] = []

        def _write_log(text: str) -> None:
            if text:
                log_parts.append(text)
            try:
                (config.logs_dir() / "comfyui-update.log").write_text(
                    "".join(log_parts), encoding="utf-8"
                )
            except OSError:
                pass

        # Determine if HEAD is on a local branch or detached (typical for tagged portable builds).
        on_branch = False
        head_file = rdir / ".git" / "HEAD"
        if head_file.is_file():
            try:
                on_branch = head_file.read_text(encoding="utf-8", errors="replace").strip().startswith("ref: refs/heads/")
            except OSError:
                on_branch = False
        if not on_branch:
            sym = _git("symbolic-ref", "-q", "HEAD", timeout=15)
            on_branch = sym.returncode == 0

        if on_branch:
            r = _git("pull", "--ff-only", timeout=600)
            _write_log((r.stdout or "") + (r.stderr or ""))
            if r.returncode != 0:
                err = (r.stderr or r.stdout or "").strip()
                raise RuntimeError(f"ComfyUI git pull --ff-only failed: {err[:300]}")
            out_low = (r.stdout or "").lower()
            already = "already up to date" in out_low or "already up-to-date" in out_low
        else:
            old_ver = self.installed_version()
            f_res = _git("fetch", "--tags", "origin", timeout=600)
            if f_res.returncode != 0:
                _write_log((f_res.stdout or "") + (f_res.stderr or ""))
                err = (f_res.stderr or f_res.stdout or "").strip()
                raise RuntimeError(f"ComfyUI git fetch failed: {err[:300]}")

            target = None
            try:
                latest = self.latest_tag()
                if latest and _git("rev-parse", "--verify", "--quiet", f"refs/tags/{latest}^{{commit}}", timeout=15).returncode == 0:
                    target = latest
            except Exception:  # noqa: BLE001
                pass
            if not target:
                oh = _git("symbolic-ref", "--quiet", "refs/remotes/origin/HEAD", timeout=15)
                if oh.returncode == 0 and (oh.stdout or "").strip():
                    target = oh.stdout.strip().replace("refs/remotes/", "", 1)
                else:
                    for cand in ("origin/master", "origin/main"):
                        if _git("rev-parse", "--verify", "--quiet", f"{cand}^{{commit}}", timeout=15).returncode == 0:
                            target = cand
                            break
            if not target:
                raise RuntimeError("Could not determine target release or branch for ComfyUI update")

            cur_sha = (_git("rev-parse", "HEAD", timeout=15).stdout or "").strip()
            tgt_sha = (_git("rev-parse", f"{target}^{{commit}}", timeout=15).stdout or "").strip()
            if cur_sha and tgt_sha and cur_sha == tgt_sha:
                already = True
                _write_log(f"Already at {target} ({cur_sha[:7]})\n")
            else:
                co = _git("checkout", "--detach", target, timeout=120)
                _write_log((co.stdout or "") + (co.stderr or ""))
                if co.returncode != 0:
                    err = (co.stderr or co.stdout or "").strip()
                    raise RuntimeError(f"ComfyUI checkout {target} failed: {err[:300]}")
                already = False

        if not already or force:
            try:
                from . import comfy
                if comfy.running():
                    comfy.stop()
            except Exception:  # noqa: BLE001
                pass
            req_file = rdir / "requirements.txt"
            if req_file.is_file():
                try:
                    from . import comfy
                    py = comfy._python()
                except Exception:  # noqa: BLE001
                    py = None
                if py is not None and py.is_file():
                    if progress:
                        progress(1, 2)
                    pip_res = subprocess.run(
                        [str(py), "-s", "-m", "pip", "install", "-r", str(req_file)],
                        capture_output=True, text=True, creationflags=_NO_WINDOW, timeout=600,
                    )
                    _write_log("\n" + (pip_res.stdout or "") + (pip_res.stderr or ""))
                    if pip_res.returncode != 0:
                        err = (pip_res.stderr or pip_res.stdout or "").strip()
                        raise RuntimeError(f"ComfyUI dependencies install failed: {err[:300]}")

        if progress:
            progress(1, 1)
        new_ver = self.installed_version()
        if new_ver:
            c = _read_cache()
            c.setdefault("_installed", {})[self.id] = new_ver
            _write_cache(c)
        return {
            "updated": not already,
            "status": "up_to_date" if already else "updated",
            "version": new_ver,
            "message": (
                "ComfyUI is already up to date"
                if already
                else f"ComfyUI updated to {new_ver or 'latest'}"
            ),
        }


COMFYUI_ENGINE = ComfyUI()
ALL_ENGINE_IDS = (LLAMACPP, STRATA, "koboldcpp", "ik_llama", COMFYUI)


def all_status(online: bool = False) -> list[dict[str, Any]]:
    """Unified status for all engines: llamacpp, strata, koboldcpp, ik_llama, comfyui.

    Each item has: id, name, installed, version, latest, update_available, kind, can_update.
    When online=False (default), no network requests are made.
    """
    from . import engine as llama_engine

    c = _read_cache()
    latest_map = dict(c.get("_latest") or {})
    changed = False

    if online:
        try:
            latest_map[LLAMACPP] = llama_engine.latest_build()
            changed = True
        except Exception:  # noqa: BLE001
            pass
        for e in ENGINES.values():
            if e.id == LLAMACPP:
                continue
            try:
                latest_map[e.id] = e.latest_tag()
                changed = True
            except Exception:  # noqa: BLE001
                pass
        try:
            latest_map[COMFYUI] = COMFYUI_ENGINE.latest_tag()
            changed = True
        except Exception:  # noqa: BLE001
            pass
        if changed:
            c["_latest"] = latest_map
            _write_cache(c)

    rows: list[dict[str, Any]] = []
    for e in ENGINES.values():
        inst = e.installed()
        if e.id == LLAMACPP:
            ver = llama_engine.current() if inst else None
        else:
            ver = e.installed_version()
            if not ver and inst and hasattr(e, "version"):
                try:
                    ver = e.version()
                except Exception:  # noqa: BLE001
                    ver = None
        latest = latest_map.get(e.id)
        if e.id == LLAMACPP and inst and ver and latest:
            vn, ln = llama_engine._build_num(ver), llama_engine._build_num(latest)
            upd = (ln > vn) if (vn >= 0 and ln >= 0) else (_norm_ver(latest) != _norm_ver(ver))
        else:
            upd = bool(inst and ver and latest and _norm_ver(latest) != _norm_ver(ver))
        rows.append({
            "id": e.id,
            "name": e.name,
            "installed": inst,
            "version": ver,
            "latest": latest,
            "update_available": upd,
            "kind": "llm",
            "can_update": True,
        })

    rows.append(COMFYUI_ENGINE.status(latest=latest_map.get(COMFYUI), online=False))
    return rows


# --- auto-update config helpers ----------------------------------------------

def auto_update_mode() -> str:
    """Return configured auto_update_engines mode ('off', 'check', or 'auto')."""
    raw = str(config.get("auto_update_engines", "check") or "check").strip().lower()
    return raw if raw in AUTO_UPDATE_MODES else "check"


def set_auto_update(mode: str) -> str:
    """Validate and save auto_update_engines ('off' | 'check' | 'auto')."""
    val = str(mode or "").strip().lower()
    if val not in AUTO_UPDATE_MODES:
        raise ValueError(
            f"auto_update_engines must be one of {', '.join(AUTO_UPDATE_MODES)}; got {mode!r}"
        )
    config.update(auto_update_engines=val)
    return val


def run_auto_update() -> dict[str, Any]:
    """Honor auto_update_engines setting: off -> noop, check -> online check,
    auto -> check and kick off background update for outdated installed engines."""
    mode = auto_update_mode()
    if mode == "off":
        return {"mode": mode, "checked": False, "started": False, "outdated": []}
    rows = all_status(online=True)
    outdated = [
        r["id"] for r in rows
        if r.get("installed") and r.get("update_available") and r.get("can_update")
    ]
    started = False
    if mode == "auto" and outdated:
        start_update("all")
        started = True
    return {"mode": mode, "checked": True, "started": started, "outdated": outdated}


# --- background engine updater manager ---------------------------------------

_UPDATE_LOCK = threading.Lock()
_UPDATE_THREAD: Optional[threading.Thread] = None
_UPDATE_STATE: dict[str, Any] = {
    "state": "idle",
    "current_engine": None,
    "progress": 0,
    "message": "",
    "results": {},
    "error": None,
}


def update_state() -> dict[str, Any]:
    """Return a thread-safe snapshot of the background engine updater state."""
    with _UPDATE_LOCK:
        out = dict(_UPDATE_STATE)
        out["results"] = {k: dict(v) for k, v in (_UPDATE_STATE.get("results") or {}).items()}
        return out


def _reset_update_state() -> None:
    """Reset background updater state to idle (used by tests)."""
    global _UPDATE_THREAD
    with _UPDATE_LOCK:
        _UPDATE_THREAD = None
        _UPDATE_STATE.clear()
        _UPDATE_STATE.update(
            state="idle",
            current_engine=None,
            progress=0,
            message="",
            results={},
            error=None,
        )


def wait_update(timeout: float = 30.0) -> dict[str, Any]:
    """Wait for any active background update thread to finish and return state."""
    t = _UPDATE_THREAD
    if t is not None and t.is_alive():
        t.join(timeout=timeout)
    return update_state()


def _engine_display_name(eid: str) -> str:
    if eid == COMFYUI:
        return COMFYUI_ENGINE.name
    e = ENGINES.get(eid)
    return e.name if e is not None else eid


def _engine_is_installed(eid: str) -> bool:
    if eid == COMFYUI:
        return COMFYUI_ENGINE.installed()
    e = ENGINES.get(eid)
    return bool(e and e.installed())


def _update_single_engine(eid: str, progress: Optional[Callable] = None) -> dict[str, Any]:
    name = _engine_display_name(eid)
    try:
        if eid == LLAMACPP:
            from . import engine as llama_engine
            llama_engine.install(progress=progress)
            ver = llama_engine.current()
            if ver:
                c = _read_cache()
                c.setdefault("_installed", {})[LLAMACPP] = ver
                _write_cache(c)
            return {
                "ok": True,
                "version": ver,
                "status": "updated",
                "message": f"{name} ready ({ver or 'latest'})",
                "error": None,
            }
        if eid == COMFYUI:
            res = COMFYUI_ENGINE.update(progress=progress)
            return {
                "ok": True,
                "version": res.get("version"),
                "status": res.get("status", "updated"),
                "message": res.get("message", "ComfyUI updated"),
                "error": None,
            }
        eng = ENGINES[eid]
        eng.update(progress=progress)
        ver = eng.installed_version()
        if not ver and hasattr(eng, "version"):
            try:
                ver = eng.version()
            except Exception:  # noqa: BLE001
                ver = None
        return {
            "ok": True,
            "version": ver,
            "status": "updated",
            "message": f"{name} ready ({ver or 'latest'})",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "version": None,
            "status": "error",
            "message": f"{name} update failed: {exc}",
            "error": str(exc),
        }


def start_update(engine_id: str) -> dict[str, Any]:
    """Start a background update for a single engine id or 'all' installed engines.

    Supported ids: 'all', 'llamacpp', 'strata', 'koboldcpp', 'ik_llama', 'comfyui'.
    Returns the current update_state() snapshot.
    """
    global _UPDATE_THREAD
    eid = str(engine_id or "").strip().lower()
    if eid != "all" and eid not in ALL_ENGINE_IDS:
        choices = ", ".join(("all", *ALL_ENGINE_IDS))
        raise ValueError(f"unknown engine {engine_id!r}; choose from {choices}")

    with _UPDATE_LOCK:
        if _UPDATE_THREAD is not None and _UPDATE_THREAD.is_alive():
            out = dict(_UPDATE_STATE)
            out["results"] = {k: dict(v) for k, v in (_UPDATE_STATE.get("results") or {}).items()}
            return out

        if eid == "all":
            targets = [item for item in ALL_ENGINE_IDS if _engine_is_installed(item)]
        else:
            targets = [eid]

        if not targets:
            _UPDATE_STATE.update(
                state="done",
                current_engine=None,
                progress=100,
                message="No installed engines to update",
                results={},
                error=None,
            )
            return dict(_UPDATE_STATE, results={})

        first = targets[0]
        _UPDATE_STATE.update(
            state="running",
            current_engine=first,
            progress=1,
            message=f"Updating {_engine_display_name(first)}...",
            results={},
            error=None,
        )

        def _worker() -> None:
            total_n = len(targets)
            results: dict[str, dict[str, Any]] = {}
            for idx, cur_id in enumerate(targets):
                disp = _engine_display_name(cur_id)
                base_pct = int(idx * 100 / total_n)
                with _UPDATE_LOCK:
                    _UPDATE_STATE.update(
                        current_engine=cur_id,
                        progress=max(1, min(99, base_pct)),
                        message=f"Updating {disp} ({idx + 1}/{total_n})..." if total_n > 1 else f"Updating {disp}...",
                        results={k: dict(v) for k, v in results.items()},
                    )

                def _on_progress(done: Any, total: Any = None, _idx: int = idx, _disp: str = disp) -> None:
                    try:
                        d_val = float(done or 0)
                        t_val = float(total or 0)
                        frac = min(1.0, max(0.0, d_val / t_val)) if t_val > 0 else 0.5
                    except (TypeError, ValueError):
                        frac = 0.5
                    pct = int(((_idx + frac) / total_n) * 100)
                    pct = max(1, min(99, pct))
                    with _UPDATE_LOCK:
                        _UPDATE_STATE["progress"] = pct

                res = _update_single_engine(cur_id, progress=_on_progress)
                results[cur_id] = res
                with _UPDATE_LOCK:
                    _UPDATE_STATE["results"] = {k: dict(v) for k, v in results.items()}

            errors = [f"{k}: {v['error']}" for k, v in results.items() if not v.get("ok")]
            with _UPDATE_LOCK:
                if errors:
                    any_ok = any(v.get("ok") for v in results.values())
                    _UPDATE_STATE.update(
                        state="error",
                        current_engine=None,
                        progress=100 if any_ok else 0,
                        message=(
                            errors[0]
                            if total_n == 1
                            else f"Update finished with {len(errors)}/{total_n} error(s)"
                        ),
                        results={k: dict(v) for k, v in results.items()},
                        error="; ".join(errors),
                    )
                else:
                    summary = (
                        results[targets[0]]["message"]
                        if total_n == 1
                        else f"Updated {total_n} engine(s)"
                    )
                    _UPDATE_STATE.update(
                        state="done",
                        current_engine=None,
                        progress=100,
                        message=summary,
                        results={k: dict(v) for k, v in results.items()},
                        error=None,
                    )

        _UPDATE_THREAD = threading.Thread(target=_worker, name="minillama-engine-updater", daemon=True)
        _UPDATE_THREAD.start()
        out = dict(_UPDATE_STATE)
        out["results"] = {}
        return out
