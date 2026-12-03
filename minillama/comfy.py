"""ComfyUI inside MiniLlama.

ComfyUI runs from a self-contained portable build (own Python + PyTorch, nothing
in MiniLlama's venv) under <data>/engines/ComfyUI_windows_portable. MiniLlama
starts it on 127.0.0.1 only and builds the workflow itself from the model file,
so any supported model works without hand-made graphs:

    image  : SD 1.5, SDXL / Pony / Illustrious, SD3, Flux checkpoints (+ LoRAs, img2img, upscale)
    video  : Wan 2.x, LTX-Video (text-to-video, and image-to-video when an image is given)
    music  : YuE2 (text-to-music, and audio-to-music covers with SheetSage2), ACE-Step 1.0 / 1.5

Interface for server.py / cli.py / tray.py / dashboard:
    installed() -> bool                  home() -> Path
    start(progress=None) -> None         ComfyUI up on 127.0.0.1:PORT (waits until ready)
    stop() -> None                       stop it, frees all of its VRAM
    running() -> bool                    free() -> None   unload ComfyUI's models, keep it up
    list_models() -> [dict]              {"name","kind": image|video|music,"family","path","gb"}
    loras(family=None) -> [str]   (family: a model family, e.g. "sdxl" or "wan5b")
    generate(model, prompt, negative="", image=None, loras=None, audio=None, **opts) -> [Path]
                                  (loras=None: the family's defaults; () = none)
        blocks until done; image = path of a start image (img2img / image-to-video);
        audio = path of a reference audio file (YuE2 music cover / ACE-Step 1.5 reference)
    build_workflow(model, prompt, ...) -> dict   the ComfyUI API graph (for tests / dashboard)

MiniLlama's rule "only one model type loaded at a time" is server.py's job: it
calls stop() (or free()) before loading an LLM, and unloads the LLM before
generate().
"""
from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import requests

from . import config

PORT = 8188
HOST = "127.0.0.1"
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_proc: Optional[subprocess.Popen] = None

MODEL_DIRS = ("checkpoints", "diffusion_models", "unet")
EXTS = (".safetensors", ".ckpt", ".pt", ".gguf")

# defaults per family: (width, height, steps, cfg, sampler, scheduler)
DEFAULTS = {
    "sd15": (512, 768, 28, 7.0, "dpmpp_2m", "karras"),
    "sdxl": (832, 1216, 28, 6.0, "euler_ancestral", "normal"),
    "sd3": (1024, 1024, 28, 4.5, "euler", "sgm_uniform"),
    "flux": (896, 1152, 24, 1.0, "euler", "simple"),
    "wan5b": (1280, 704, 20, 5.0, "uni_pc", "simple"),
    "wan14b": (832, 480, 20, 3.5, "uni_pc", "simple"),
    "ltxv": (768, 512, 25, 3.0, "euler", "simple"),
    "yue2": (0, 0, 32, 1.0, "dpm_2", "sgm_uniform"),
    "acestep": (0, 0, 50, 5.0, "euler", "simple"),
}
VIDEO = ("wan5b", "wan14b", "ltxv")
MUSIC = ("yue2", "acestep")
VIDEO_MAX_SHORT = 780
VIDEO_MAX_LONG = 1376
ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "3:2": 3 / 2, "2:3": 2 / 3, "21:9": 21 / 9, "9:21": 9 / 21}

# Full ComfyUI KSampler sampler & scheduler lists.
SAMPLERS = (
    "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp",
    "heun", "heunpp2", "exp_heun_2_x0", "exp_heun_2_x0_sde", "dpm_2", "dpm_2_ancestral",
    "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_cfg_pp", "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu", "ddpm", "lcm", "ipndm", "ipndm_v", "deis", "cfgpp_ud10_ab",
    "res_multistep", "res_multistep_cfg_pp", "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp", "gradient_estimation", "gradient_estimation_cfg_pp",
    "er_sde", "seeds_2", "seeds_3", "sa_solver", "sa_solver_pece", "ddim", "uni_pc", "uni_pc_bh2",
)
SCHEDULERS = (
    "simple", "sgm_uniform", "karras", "exponential", "ddim_uniform",
    "beta", "normal", "linear_quadratic", "kl_optimal",
)


def samplers_and_schedulers() -> tuple[list[str], list[str]]:
    """Return available ComfyUI samplers and schedulers (live /object_info + built-in lists)."""
    samplers = list(SAMPLERS)
    schedulers = list(SCHEDULERS)
    if running():
        try:
            info = requests.get(url("/object_info/KSampler"), timeout=2).json()
            req = ((info.get("KSampler") or {}).get("input") or {}).get("required") or {}
            live_samp = (req.get("sampler_name") or [[]])[0]
            live_sched = (req.get("scheduler") or [[]])[0]
            if isinstance(live_samp, list):
                for s in live_samp:
                    if isinstance(s, str) and s not in samplers:
                        samplers.append(s)
            if isinstance(live_sched, list):
                for sc in live_sched:
                    if isinstance(sc, str) and sc not in schedulers:
                        schedulers.append(sc)
        except Exception:  # noqa: BLE001
            pass
    return samplers, schedulers


def _parse_aspect(aspect: str) -> float:
    raw = str(aspect or "").strip()
    if raw in ASPECTS:
        return ASPECTS[raw]
    if ":" in raw:
        left, right = raw.split(":", 1)
        try:
            a, b = float(left.strip()), float(right.strip())
            if a > 0 and b > 0:
                return min(4.0, max(0.25, a / b))
        except ValueError:
            pass
    raise ValueError(f"aspect must be auto, W:H, or one of {', '.join(ASPECTS)}")


def clamp_video_size(width: int, height: int, max_short: int = VIDEO_MAX_SHORT,
                     max_long: int = VIDEO_MAX_LONG) -> tuple[int, int]:
    """Keep video dimensions at or below 780p (max short side 768, multiple of 32)."""
    w, h = float(max(32, int(width))), float(max(32, int(height)))
    short = min(w, h)
    long_side = max(w, h)
    scale = 1.0
    if short > max_short:
        scale = min(scale, max_short / short)
    if long_side * scale > max_long:
        scale = min(scale, max_long / long_side)
    w, h = w * scale, h * scale
    if scale < 1.0:
        return max(64, (int(w) // 32) * 32), max(64, (int(h) // 32) * 32)
    rw = max(64, round(w / 32) * 32)
    rh = max(64, round(h / 32) * 32)
    if min(rw, rh) > max_short or max(rw, rh) > max_long:
        return max(64, (int(w) // 32) * 32), max(64, (int(h) // 32) * 32)
    return rw, rh


def size_for(family: str, aspect: str = "auto", image_size: Optional[tuple] = None) -> tuple[int, int]:
    """Width/height for this model family at the given aspect ratio, keeping the
    model's native pixel count. "auto" follows the uploaded image's shape (or
    the family default without one). Video sizes are capped at max 780p."""
    W, H = DEFAULTS[family][:2]
    asp = str(aspect or "auto").strip()
    if asp.lower() == "auto":
        if image_size and image_size[0] > 0 and image_size[1] > 0:
            r = min(4.0, max(0.25, image_size[0] / image_size[1]))
        else:
            return clamp_video_size(W, H) if family in VIDEO else (W, H)
    else:
        r = _parse_aspect(asp)
    step = 32 if family in VIDEO else 64
    area = W * H
    w = max(step, round((area * r) ** 0.5 / step) * step)
    h = max(step, round((area / r) ** 0.5 / step) * step)
    if family in VIDEO:
        return clamp_video_size(w, h)
    return w, h


def image_size(path) -> Optional[tuple[int, int]]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def _is_windows() -> bool:
    return os.name == "nt"


def home() -> Path:
    eng = config.data_dir() / "engines"
    legacy = config.data_dir() / "comfyui"
    if _is_windows():
        portable = eng / "ComfyUI_windows_portable"
        native = eng / "ComfyUI"
        if portable.exists():
            return portable
        if native.exists():
            return native
        if (legacy / "main.py").exists():
            return legacy
        return portable
    native = eng / "ComfyUI"
    portable = eng / "ComfyUI_windows_portable"
    if native.exists():
        return native
    if portable.exists():
        return portable
    if (legacy / "main.py").exists():
        return legacy
    return native


def _comfy_root() -> Path:
    h = home()
    nested = h / "ComfyUI"
    return nested if (nested / "main.py").exists() or (nested / "models").exists() else h


def models_dir() -> Path:
    return _comfy_root() / "models"


def output_dir() -> Path:
    return config.data_dir() / "outputs"


def _python() -> Path:
    h = home()
    embed_cpp = config.data_dir() / "python_embed"
    if _is_windows():
        for cand in (
            h / "python_embeded" / "python.exe",
            h / "venv" / "Scripts" / "python.exe",
            h / ".venv" / "Scripts" / "python.exe",
            embed_cpp / "python.exe",
        ):
            if cand.exists():
                return cand
        return h / "python_embeded" / "python.exe"
    for cand in (
        h / "venv" / "bin" / "python",
        h / ".venv" / "bin" / "python",
        h / "python_embeded" / "bin" / "python",
        embed_cpp / "bin" / "python3",
        embed_cpp / "python" / "bin" / "python3",
    ):
        if cand.exists():
            return cand
    return h / "venv" / "bin" / "python"


def installed() -> bool:
    return _python().exists() and (_comfy_root() / "main.py").exists()


def url(path: str = "") -> str:
    return f"http://{HOST}:{PORT}{path}"


# ---------------------------------------------------------------- process
def running() -> bool:
    try:
        return requests.get(url("/system_stats"), timeout=2).status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _nvidia_count() -> int:
    try:
        from . import hw
        return sum(1 for g in hw.detect_gpus() if "nvidia" in str(g.get("vendor", g.get("name", ""))).lower())
    except Exception:  # noqa: BLE001
        return 1


def gpu_count() -> int:
    """GPUs the running ComfyUI can use."""
    try:
        devs = requests.get(url("/system_stats"), timeout=5).json().get("devices", [])
        return sum(1 for d in devs if str(d.get("type", "")).lower() == "cuda" or "cuda" in str(d.get("name", "")))
    except Exception:  # noqa: BLE001
        return 1


def place_on_helper(wf: dict, device: str = "gpu:1", vae: bool = False) -> dict:
    """Move the text encoder(s) and optionally VAE onto a secondary GPU, so the
    main GPU only holds the diffusion model."""
    outs = {"CheckpointLoaderSimple": {1: "CLIP", 2: "VAE"}, "CLIPLoader": {0: "CLIP"},
            "DualCLIPLoader": {0: "CLIP"}, "TripleCLIPLoader": {0: "CLIP"}, "VAELoader": {0: "VAE"}}
    sel = {"CLIP": ("SelectCLIPDevice", "clip"), "VAE": ("SelectVAEDevice", "vae")}
    if not vae:
        outs = {k: {i: t for i, t in v.items() if t != "VAE"} for k, v in outs.items()}
    n = max(int(k) for k in wf) + 1
    for nid, node in list(wf.items()):
        for idx, kind in outs.get(node["class_type"], {}).items():
            cls, inp = sel[kind]
            new = str(n)
            n += 1
            for other in wf.values():
                for k, v in other["inputs"].items():
                    if v == [nid, idx]:
                        other["inputs"][k] = [new, 0]
            wf[new] = {"class_type": cls, "inputs": {inp: [nid, idx], "device": device}}
    return wf


def start(progress: Optional[Callable[[float, str], None]] = None, timeout: float = 300) -> None:
    global _proc
    if running():
        return
    if not installed():
        raise RuntimeError(f"ComfyUI is not installed at {home()}")
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(_python()), "-s", str(_comfy_root() / "main.py")]
    if os.name == "nt":
        cmd.append("--windows-standalone-build")
    cmd += ["--listen", HOST, "--port", str(PORT), "--disable-auto-launch", "--output-directory", str(out)]
    env = dict(os.environ)
    if _nvidia_count() > 1:
        # ComfyUI hides every GPU but the first on Windows unless told otherwise.
        # PCI bus order keeps the numbering the same as nvidia-smi's.
        cmd += ["--cuda-device", "all"]
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    log = open(config.logs_dir() / "comfyui.log", "ab")
    _proc = subprocess.Popen(cmd, cwd=str(home()), stdout=log, stderr=subprocess.STDOUT, env=env,
                             creationflags=_NO_WINDOW)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _proc.poll() is not None:
            raise RuntimeError("ComfyUI stopped while starting, see logs\\comfyui.log")
        if running():
            if progress:
                progress(1.0, "ComfyUI ready")
            return
        if progress:
            progress(min(0.95, (time.time() - t0) / 60), "Starting ComfyUI")
        time.sleep(1)
    stop()
    raise RuntimeError("ComfyUI did not answer within 5 minutes, see logs\\comfyui.log")


def free() -> None:
    """Unload every model ComfyUI holds (VRAM back to zero-ish), keep it running."""
    if running():
        try:
            requests.post(url("/free"), json={"unload_models": True, "free_memory": True}, timeout=30)
        except Exception:  # noqa: BLE001
            pass


def stop() -> None:
    global _proc
    p, _proc = _proc, None
    if p and p.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, creationflags=_NO_WINDOW)
        else:
            p.terminate()
        try:
            p.wait(30)
        except Exception:  # noqa: BLE001
            pass
        return
    if running():  # started by someone else (e.g. before a MiniLlama restart)
        _kill_by_port()
        for _ in range(30):
            if not running():
                break
            time.sleep(0.5)


def _kill_by_port() -> None:
    if os.name != "nt":
        try:
            import psutil
            for conn in psutil.net_connections(kind="tcp"):
                if conn.laddr and conn.laddr.port == PORT and conn.status == psutil.CONN_LISTEN and conn.pid:
                    try:
                        proc = psutil.Process(conn.pid)
                        proc.terminate()
                        proc.wait(5)
                    except Exception:  # noqa: BLE001
                        pass
            return
        except Exception:  # noqa: BLE001
            pass
        try:
            out = subprocess.check_output(["lsof", "-ti", f"tcp:{PORT}"], text=True)
            for pid_s in out.split():
                if pid_s.isdigit():
                    os.kill(int(pid_s), 15)
        except Exception:  # noqa: BLE001
            pass
        return
    r = subprocess.run(
        ["netstat", "-ano", "-p", "TCP"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW,
    )
    for line in (r.stdout or "").splitlines():
        parts = line.split()
        # Match by foreign address, not the state word: it is localized
        # (German "ABHÖREN") and its umlaut decodes differently per code page.
        if len(parts) >= 5 and parts[1].endswith(f":{PORT}") and parts[2] in ("0.0.0.0:0", "[::]:0") and parts[4] != "0":
            subprocess.run(["taskkill", "/PID", parts[4], "/T", "/F"], capture_output=True, creationflags=_NO_WINDOW)


# ---------------------------------------------------------------- models
def _st_keys(path: Path) -> tuple[dict, dict]:
    """Tensor names -> shapes from a .safetensors header (reads only the header)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 200_000_000:
            raise ValueError("bad header")
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {}) or {}
    return {k: v.get("shape") for k, v in h.items()}, meta


def detect_family(path: Path) -> Optional[str]:
    p = Path(path)
    name = p.name.lower()
    if p.suffix.lower() != ".safetensors":
        if "yue2" in name:
            return "yue2"
        if any(tok in name for tok in ("acestep", "ace_step", "ace-step")):
            return "acestep"
        if "ltx" in name:
            return "ltxv"
        if "wan" in name:
            return "wan5b" if "5b" in name else "wan14b"
        if "flux" in name:
            return "flux"
        return None
    try:
        keys, meta = _st_keys(p)
    except Exception:  # noqa: BLE001
        return None
    if meta.get("yue2_format") or "yue2" in str(meta.get("source") or "").lower():
        return "yue2"
    ks = keys.keys()
    def has(s):
        return any(s in k for k in ks)
    if has("vae.decoder.layers.") and (has("text_encoders.") or "yue2" in name):
        return "yue2"
    if (has("genre_embedder.weight") or has("lyric_encoder.layers.")
            or (any(tok in name for tok in ("acestep", "ace_step", "ace-step")) and has("decoder.layers."))):
        return "acestep"
    if has("adaln_single.emb.timestep_embedder.") or (has("caption_projection.") and has("transformer_blocks.") and has("patchify_proj.")):
        return "ltxv"
    if has("patch_embedding") and has("cross_attn"):  # Wan 2.x DiT
        shp = next((v for k, v in keys.items() if k.endswith("patch_embedding.weight")), None) or []
        return "wan5b" if (len(shp) > 1 and shp[1] == 48) or "5b" in name else "wan14b"
    if has("double_blocks.") and has("single_blocks."):
        return "flux"
    if has("joint_blocks."):
        return "sd3"
    if has("conditioner.embedders.1"):
        return "sdxl"
    if has("cond_stage_model.") or has("model.diffusion_model.input_blocks"):
        return "sd15"
    return None


def _extra_dirs() -> dict[str, list[Path]]:
    """Folders ComfyUI also reads, from its extra_model_paths.yaml, so models can
    stay where they are (e.g. in Forge). Parses that file's simple layout:
    top-level sections holding `base_path:` and `kind: path` or `kind: |` lists."""
    f = home() / "ComfyUI" / "extra_model_paths.yaml"
    out: dict[str, list[Path]] = {}
    if not f.exists():
        return out
    sections: list[dict] = []
    cur, block = None, None
    for raw in f.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        ind = len(raw) - len(raw.lstrip())
        text = raw.strip()
        if ind == 0:
            cur, block = {"base": None, "items": []}, None
            sections.append(cur)
            continue
        if cur is None:
            continue
        if block is not None and ind > block[1]:
            cur["items"].append((block[0], text.strip("'\"")))
            continue
        block = None
        k, sep, v = text.partition(": ") if ": " in text else text.rpartition(":")
        k, v = k.strip(), v.strip().strip("'\"")
        if not k:
            continue
        if k == "base_path":
            cur["base"] = v
        elif k == "is_default":
            continue
        elif v == "|":
            block = (k, ind)
        elif v:
            cur["items"].append((k, v))
    for sec in sections:
        base = Path(sec["base"]) if sec["base"] else None
        for k, v in sec["items"]:
            p = Path(v)
            if not p.is_absolute() and base is not None:
                p = base / p
            out.setdefault(k, []).append(p)
    return out


def _dirs(sub: str) -> list[Path]:
    """models/<sub> first, then any extra folders for that kind."""
    ds = [models_dir() / sub] + _extra_dirs().get(sub, [])
    seen, out = set(), []
    for d in ds:
        k = str(d).lower()
        if k not in seen and d.is_dir():
            seen.add(k)
            out.append(d)
    return out


UPSCALE_EXTS = (".safetensors", ".pth", ".pt", ".ckpt")


def _walk(sub: str, exts: tuple[str, ...] = EXTS) -> list[tuple[Path, Path]]:
    """(root, file) for every model file of this kind; first root wins on a name clash."""
    out, names = [], set()
    for d in _dirs(sub):
        for f in sorted(d.rglob("*")):
            if f.is_file() and f.suffix.lower() in exts:
                r = _relp(d, f)
                if r.lower() not in names:
                    names.add(r.lower())
                    out.append((d, f))
    return out


def _relp(root: Path, f: Path) -> str:
    r = str(f.relative_to(root))
    return r.replace("/", "\\") if os.name == "nt" else r


def _files(sub: str) -> list[tuple[Path, Path]]:
    return [(d, f) for d, f in _walk(sub) if f.stat().st_size > 50_000_000]


def list_models() -> list[dict]:
    """Every image/video model ComfyUI can load, with its detected family."""
    out = []
    for sub in MODEL_DIRS:
        for d, f in _files(sub):
            if "seedvr2" in f.name.lower():  # upscaler, not a generator
                continue
            fam = detect_family(f)
            if not fam:
                continue
            kind = "music" if fam in MUSIC else ("video" if fam in VIDEO else "image")
            out.append({"name": f.stem, "file": _relp(d, f), "dir": sub, "path": str(f), "family": fam,
                        "kind": kind, "gb": round(f.stat().st_size / 1e9, 1)})
    return out


# Optional fallback map; user preferences come from config.load().get("default_loras", {}).
DEFAULT_LORAS: dict[str, tuple[str, ...]] = {}
_lora_cache: dict[tuple[str, float], str] = {}


def lora_family(path: Path) -> str:
    """'wan5b' / 'wan14b' / 'ltxv' for video LoRAs, else 'image'."""
    p = Path(path)
    key = (str(p), p.stat().st_mtime)
    if key in _lora_cache:
        return _lora_cache[key]
    fam = "image"
    if p.suffix.lower() == ".safetensors":
        try:
            keys, _ = _st_keys(p)
        except Exception:  # noqa: BLE001
            keys = {}
        ks = list(keys)
        unet_style = any(x in k for k in ks for x in ("input_blocks", "down_blocks", "lora_unet", "lora_te", "double_blocks"))
        if not unet_style and any("adaln_single" in k or ("transformer_blocks." in k and "attn2." in k) for k in ks):
            fam = "ltxv"
        elif not unet_style and any("cross_attn" in k for k in ks) and any("blocks." in k for k in ks):
            fam = "wan14b"
            for k, shp in keys.items():
                if "cross_attn" in k and (k.endswith("lora_B.weight") or k.endswith("lora_up.weight")) and shp:
                    fam = "wan5b" if shp[0] == 3072 else "wan14b"
                    break
    _lora_cache[key] = fam
    return fam


def loras(family: Optional[str] = None) -> list[str]:
    """LoRA names for ComfyUI. With a family, only the ones that fit it."""
    out = []
    for d, f in _walk("loras"):
        if family is not None:
            lf = lora_family(f)
            if (family in VIDEO and lf != family) or (family not in VIDEO and lf != "image"):
                continue
        out.append(_relp(d, f))
    return out


def _configured_default_loras() -> dict[str, tuple[str, ...]]:
    merged: dict[str, tuple[str, ...]] = {k: tuple(str(v).lower() for v in vals) for k, vals in DEFAULT_LORAS.items()}
    try:
        raw = config.load().get("default_loras")
    except Exception:  # noqa: BLE001
        raw = None
    if isinstance(raw, dict):
        for fam, items in raw.items():
            if isinstance(items, str):
                vals = tuple(p.strip().lower() for p in items.replace(";", ",").split(",") if p.strip())
            elif isinstance(items, (list, tuple)):
                vals = tuple(str(p).strip().lower() for p in items if str(p).strip())
            else:
                vals = ()
            merged[str(fam)] = vals
    return merged


def default_loras(family: str) -> list[str]:
    want = _configured_default_loras().get(family, ())
    if not want:
        return []
    return [n for n in loras(family) if any(w in n.lower() for w in want)]


def _pick(sub: str, *needles: str, exts: tuple[str, ...] = EXTS) -> Optional[str]:
    fs = _walk(sub, exts=exts)
    for n in needles:
        for d, f in fs:
            if not n or n in f.name.lower():
                return _relp(d, f)
    return None


def music_cover_encoder() -> Optional[str]:
    """Detected SheetSage2 audio encoder filename in models/audio_encoders, if installed."""
    return _pick("audio_encoders", "sheetsage2", "sheetsage")


def _is_acestep_15(m: dict) -> bool:
    name = f"{m.get('name', '')} {m.get('file', '')}".lower()
    if any(tok in name for tok in ("1.5", "1_5", "v15", "ace15")):
        return True
    path = m.get("path")
    if path and Path(path).suffix.lower() == ".safetensors" and Path(path).is_file():
        try:
            keys, _ = _st_keys(Path(path))
            return any("lyric_encoder.layers." in k for k in keys)
        except Exception:  # noqa: BLE001
            pass
    return False


def _find(model: str) -> dict:
    for m in list_models():
        if model in (m["name"], m["file"], m["path"]):
            return m
    raise ValueError(f"unknown ComfyUI model {model!r}")


# ---------------------------------------------------------------- workflows
def build_workflow(model: str | dict, prompt: str, negative: str = "", image: Optional[str] = None,
                   loras: Optional[Iterable] = None, width: int = 0, height: int = 0, steps: int = 0, cfg: float = 0,
                   seed: Optional[int] = None, denoise: float = 0.6, frames: int = 0, fps: int = 0,
                   prefix: str = "minillama", upscale_to: int = 0, aspect: str = "auto",
                   image_size: Optional[tuple] = None, lyrics: str = "", planning: Optional[str] = None,
                   duration: float = 120.0, abc: str = "", temperature: float = 1.0, top_p: float = 0.95,
                   top_k: int = 100, repetition_penalty: float = 1.2, audio_format: str = "mp3",
                   audio: Optional[str] = None, bpm: int = 120,
                   sampler: Optional[str] = None, scheduler: Optional[str] = None) -> dict:
    """ComfyUI API graph for this model. `image` and `audio` are file names
    already uploaded to ComfyUI's input folder. loras: names or (name, strength);
    None = the family's configured defaults, () = none. upscale_to=1080 runs
    videos through SeedVR2 and images through SeedVR2 or an upscale model in
    models/upscale_models so the short side becomes `upscale_to` px. aspect:
    "auto" (match image_size) or W:H ratio; an explicit width/height wins.
    Video dimensions are capped at max 780p.
    For music (YuE2 / ACE-Step), `prompt` is the musical style and `lyrics` is
    optional song lyrics (blank for instrumental). Passing `audio` with YuE2
    runs a SheetSage2 audio-to-music cover."""
    m = model if isinstance(model, dict) else _find(model)
    fam = m["family"]
    loras = default_loras(fam) if loras is None else list(loras)
    W, H, S, C, def_sampler, def_sched = DEFAULTS[fam]
    sampler = (sampler or "").strip() or def_sampler
    sched = (scheduler or "").strip() or def_sched
    seed = random.randint(0, 2**48) if seed is None else seed
    g: dict[str, dict] = {}
    n = iter(range(1, 1000))

    def add(cls, **inputs):
        k = str(next(n))
        g[k] = {"class_type": cls, "inputs": inputs}
        return k

    if fam in MUSIC:
        fmt = (audio_format or "mp3").strip().lower()
        if fam == "acestep":
            dur = max(5.0, min(600.0, float(duration or 120.0)))
            is_15 = _is_acestep_15(m)
            is_turbo = "turbo" in str(m.get("name") or "").lower()
            if m["dir"] == "checkpoints":
                ck = add("CheckpointLoaderSimple", ckpt_name=m["file"])
                mdl, clip_out, vae_out = [ck, 0], [ck, 1], [ck, 2]
            elif is_15:
                mdl = [add("UNETLoader", unet_name=m["file"], weight_dtype="default"), 0]
                c1 = _pick("text_encoders", "qwen_0.6b_ace", "qwen_0.6b") or _pick("clip", "qwen_0.6b_ace", "qwen_0.6b") or "qwen_0.6b_ace15.safetensors"
                c2 = _pick("text_encoders", "qwen_4b_ace", "qwen_4b") or _pick("clip", "qwen_4b_ace", "qwen_4b") or "qwen_4b_ace15.safetensors"
                clip_out = [add("DualCLIPLoader", clip_name1=c1, clip_name2=c2, type="ace"), 0]
                vae_out = [add("VAELoader", vae_name=_pick("vae", "ace_1.5_vae", "ace15", "ace") or "ace_1.5_vae.safetensors"), 0]
            else:
                mdl = [add("UNETLoader", unet_name=m["file"], weight_dtype="default"), 0]
                te = _pick("text_encoders", "umt5", "ace") or _pick("clip", "umt5", "ace") or "umt5_base.safetensors"
                clip_out = [add("CLIPLoader", clip_name=te, type="ace", device="default"), 0]
                vae_out = [add("VAELoader", vae_name=_pick("vae", "ace") or "ace_vae.safetensors"), 0]
            if is_15:
                mdl = [add("ModelSamplingAuraFlow", model=mdl, shift=3.0), 0]
                pos = [add(
                    "TextEncodeAceStepAudio1.5",
                    clip=clip_out,
                    tags=prompt,
                    lyrics=lyrics or "",
                    seed=seed,
                    bpm=max(10, min(300, int(bpm or 120))),
                    duration=dur,
                    timesignature="4",
                    language="en",
                    keyscale="C major",
                    generate_audio_codes=not bool(audio),
                    cfg_scale=float(cfg or 2.0),
                    temperature=float(temperature if temperature is not None else 0.85),
                    top_p=float(top_p if top_p is not None else 0.9),
                    top_k=int(top_k if top_k is not None else 0),
                    min_p=0.0,
                ), 0]
                if audio:
                    la = add("LoadAudio", audio=audio)
                    enc_a = add("VAEEncodeAudio", audio=[la, 0], vae=vae_out)
                    pos = [add("ReferenceTimbreAudio", conditioning=pos, latent=[enc_a, 0]), 0]
                neg = [add("ConditioningZeroOut", conditioning=pos), 0]
                lat = [add("EmptyAceStep1.5LatentAudio", seconds=dur, batch_size=1), 0]
                ace_steps = int(steps or (8 if is_turbo else S))
                ace_cfg = float(cfg or (1.0 if is_turbo else 3.0))
            else:
                pos = [add("TextEncodeAceStepAudio", clip=clip_out, tags=prompt, lyrics=lyrics or "", lyrics_strength=1.0), 0]
                neg = [add("ConditioningZeroOut", conditioning=pos), 0]
                lat = [add("EmptyAceStepLatentAudio", seconds=dur, batch_size=1), 0]
                ace_steps = int(steps or S)
                ace_cfg = float(cfg or C)
            ks = add(
                "KSampler",
                model=mdl,
                positive=pos,
                negative=neg,
                latent_image=lat,
                seed=seed,
                steps=ace_steps,
                cfg=ace_cfg,
                sampler_name=sampler,
                scheduler=sched,
                denoise=1.0,
            )
            dec = add("VAEDecodeAudio", samples=[ks, 0], vae=vae_out)
            if fmt == "flac":
                add("SaveAudio", audio=[dec, 0], filename_prefix=f"{prefix}/music")
            else:
                add("SaveAudioMP3", audio=[dec, 0], filename_prefix=f"{prefix}/music", quality="320k")
            return g

        # YuE2 (text-to-music or audio-to-music cover via SheetSage2)
        steps = int(steps or S)
        ck = add("CheckpointLoaderSimple", ckpt_name=m["file"])
        raw_plan = (planning or "").strip().lower()
        max_dur = max(8.0, min(900.0, float(duration or 120.0)))
        abc_in: Any = str(abc or "")
        if audio and not abc_in.strip():
            enc_name = music_cover_encoder()
            if not enc_name:
                raise RuntimeError("YuE2 music cover needs SheetSage2 (sheetsage2_bf16.safetensors) in models\\audio_encoders")
            cover_mode = raw_plan if raw_plan in ("melody", "full") else "melody"
            la = add("LoadAudio", audio=audio)
            ae = add("AudioEncoderLoader", audio_encoder_name=enc_name)
            ss = add("SheetSage2AudioToABC", audio_encoder=[ae, 0], audio=[la, 0], mode=cover_mode)
            abc_in = [ss, 0]
            music_mode = cover_mode
            cfg_scale = float(cfg) if cfg else 1.0
        else:
            plan_mode = raw_plan if raw_plan in ("full", "melody", "off") else "full"
            if not abc_in.strip() and plan_mode != "off":
                abc_node = add(
                    "YuE2GenerateABC",
                    clip=[ck, 1],
                    style=prompt,
                    lyrics=lyrics or "",
                    seed=seed,
                    mode=plan_mode,
                    max_abc_tokens=8192,
                    temperature=0.7,
                    top_p=0.9,
                    top_k=30,
                    repetition_penalty=1.005,
                    penalty_window=100,
                )
                abc_in = [abc_node, 0]
            music_mode = plan_mode if plan_mode in ("full", "melody") else "full"
            cfg_scale = float(cfg) if cfg else (1.01 if plan_mode == "off" and not str(abc or "").strip() else 1.0)
        gen = add(
            "YuE2GenerateMusic",
            clip=[ck, 1],
            style=prompt,
            lyrics=lyrics or "",
            abc=abc_in,
            seed=seed,
            mode=music_mode,
            max_duration=max_dur,
            temperature=float(temperature if temperature is not None else 1.0),
            top_p=float(top_p if top_p is not None else 0.95),
            top_k=int(top_k if top_k is not None else 100),
            repetition_penalty=float(repetition_penalty if repetition_penalty is not None else 1.2),
            cfg_scale=cfg_scale,
        )
        neg = add("ConditioningZeroOut", conditioning=[gen, 0])
        lat = add("EmptyYuE2LatentAudio", seconds=[gen, 1], batch_size=1)
        ks = add(
            "KSampler",
            model=[ck, 0],
            positive=[gen, 0],
            negative=[neg, 0],
            latent_image=[lat, 0],
            seed=seed,
            steps=steps,
            cfg=1.0,
            sampler_name=sampler,
            scheduler=sched,
            denoise=1.0,
        )
        dec = add("VAEDecodeAudio", samples=[ks, 0], vae=[ck, 2])
        if fmt == "flac":
            add("SaveAudio", audio=[dec, 0], filename_prefix=f"{prefix}/music")
        else:
            add("SaveAudioMP3", audio=[dec, 0], filename_prefix=f"{prefix}/music", quality="320k")
        return g

    aw, ah = size_for(fam, aspect, image_size)
    width, height, steps, cfg = width or aw, height or ah, steps or S, cfg or C
    if fam in VIDEO:
        width, height = clamp_video_size(width, height)
    else:
        width, height = (max(8, round(int(v) / 8) * 8) for v in (width, height))

    if fam == "ltxv":
        te = _pick("text_encoders", "t5xxl", "t5", "gemma") or _pick("clip", "t5xxl", "t5", "gemma")
        if m["dir"] == "checkpoints":
            ck = add("CheckpointLoaderSimple", ckpt_name=m["file"])
            mdl, vae_out = [ck, 0], [ck, 2]
            clip_out = [add("CLIPLoader", clip_name=te, type="ltxv", device="default"), 0] if te else [ck, 1]
        else:
            vae_name = _pick("vae", "ltxv", "ltx")
            if not te or not vae_name:
                raise RuntimeError("LTX-Video needs a T5 text encoder in models\\text_encoders and an LTX VAE in models\\vae")
            mdl = [add("UNETLoader", unet_name=m["file"], weight_dtype="default"), 0]
            clip_out = [add("CLIPLoader", clip_name=te, type="ltxv", device="default"), 0]
            vae_out = [add("VAELoader", vae_name=vae_name), 0]
        for l in loras:
            name, s = (l, 1.0) if isinstance(l, str) else l
            mdl = [add("LoraLoaderModelOnly", model=mdl, lora_name=name, strength_model=float(s)), 0]
        mdl = [add("ModelSamplingLTXV", model=mdl, max_shift=2.05, base_shift=0.95), 0]
        pos = add("CLIPTextEncode", clip=clip_out, text=prompt)
        neg = add("CLIPTextEncode", clip=clip_out, text=negative or "low quality, worst quality, deformed, distorted, motion smear, watermark, text")
        fps_val = float(fps or 25)
        cond = add("LTXVConditioning", positive=[pos, 0], negative=[neg, 0], frame_rate=fps_val)
        p_, n_ = [cond, 0], [cond, 1]
        fr = max(9, ((int(frames or 97) - 1) // 8) * 8 + 1)
        if image:
            iv = add("LTXVImgToVideo", positive=p_, negative=n_, vae=vae_out,
                     image=[add("LoadImage", image=image), 0], width=width, height=height,
                     length=fr, batch_size=1, strength=1.0)
            p_, n_, lat = [iv, 0], [iv, 1], [iv, 2]
        else:
            lat = [add("EmptyLTXVLatentVideo", width=width, height=height, length=fr, batch_size=1), 0]
        ks = add("KSampler", model=mdl, positive=p_, negative=n_, latent_image=lat, seed=seed, steps=steps,
                 cfg=cfg, sampler_name=sampler, scheduler=sched, denoise=1.0)
        dec = [add("VAEDecode", samples=[ks, 0], vae=vae_out), 0]
        if upscale_to:
            dec = _seedvr2(add, dec, width, height, int(upscale_to), seed)
        vid = add("CreateVideo", images=dec, fps=fps_val)
        add("SaveVideo", video=[vid, 0], filename_prefix=f"{prefix}/video", format="auto", codec="auto")
        return g

    if fam in VIDEO:
        unet = add("UNETLoader", unet_name=m["file"], weight_dtype="default")
        te = _pick("text_encoders", "umt5") or _pick("clip", "umt5")
        vae_name = _pick("vae", "wan2.2_vae" if fam == "wan5b" else "wan_2.1_vae", "wan")
        if not te or not vae_name:
            raise RuntimeError("Wan needs umt5 in models\\text_encoders and its VAE in models\\vae")
        clip = add("CLIPLoader", clip_name=te, type="wan", device="default")
        vae = add("VAELoader", vae_name=vae_name)
        mdl, clip_out = [unet, 0], [clip, 0]
        for l in loras:
            name, s = (l, 1.0) if isinstance(l, str) else l
            mdl = [add("LoraLoaderModelOnly", model=mdl, lora_name=name, strength_model=float(s)), 0]
        mdl = [add("ModelSamplingSD3", model=mdl, shift=8.0 if fam == "wan5b" else 5.0), 0]
        pos = add("CLIPTextEncode", clip=clip_out, text=prompt)
        neg = add("CLIPTextEncode", clip=clip_out, text=negative or "blurry, low quality, static, distorted, watermark, text")
        fr = frames or (121 if fam == "wan5b" else 81)
        if fam == "wan5b":
            li = {"vae": [vae, 0], "width": width, "height": height, "length": fr, "batch_size": 1}
            if image:
                li["start_image"] = [add("LoadImage", image=image), 0]
            lat = [add("Wan22ImageToVideoLatent", **li), 0]
            p_, n_ = [pos, 0], [neg, 0]
        else:
            if image:
                iv = add("WanImageToVideo", positive=[pos, 0], negative=[neg, 0], vae=[vae, 0], width=width,
                         height=height, length=fr, batch_size=1, start_image=[add("LoadImage", image=image), 0])
                p_, n_, lat = [iv, 0], [iv, 1], [iv, 2]
            else:
                lat = [add("EmptyHunyuanLatentVideo", width=width, height=height, length=fr, batch_size=1), 0]
                p_, n_ = [pos, 0], [neg, 0]
        ks = add("KSampler", model=mdl, positive=p_, negative=n_, latent_image=lat, seed=seed, steps=steps,
                 cfg=cfg, sampler_name=sampler, scheduler=sched, denoise=1.0)
        dec = [add("VAEDecode", samples=[ks, 0], vae=[vae, 0]), 0]
        if upscale_to:
            dec = _seedvr2(add, dec, width, height, int(upscale_to), seed)
        vid = add("CreateVideo", images=dec, fps=float(fps or (24 if fam == "wan5b" else 16)))
        add("SaveVideo", video=[vid, 0], filename_prefix=f"{prefix}/video", format="auto", codec="auto")
        return g

    # images: all-in-one checkpoints
    if m["dir"] == "checkpoints":
        ck = add("CheckpointLoaderSimple", ckpt_name=m["file"])
        mdl, clip_out, vae_out = [ck, 0], [ck, 1], [ck, 2]
    else:  # bare diffusion model (Flux / SD3 unet files)
        mdl = [add("UNETLoader", unet_name=m["file"], weight_dtype="default"), 0]
        if fam == "flux":
            c = add("DualCLIPLoader", clip_name1=_pick("text_encoders", "clip_l") or "clip_l.safetensors",
                    clip_name2=_pick("text_encoders", "t5xxl") or "t5xxl_fp8_e4m3fn.safetensors", type="flux")
            vae_out = [add("VAELoader", vae_name=_pick("vae", "ae.", "flux") or "ae.safetensors"), 0]
        else:
            c = add("TripleCLIPLoader", clip_name1=_pick("text_encoders", "clip_g") or "clip_g.safetensors",
                    clip_name2=_pick("text_encoders", "clip_l") or "clip_l.safetensors",
                    clip_name3=_pick("text_encoders", "t5xxl") or "t5xxl_fp8_e4m3fn.safetensors")
            vae_out = [add("VAELoader", vae_name=_pick("vae", "sd3") or "sd3_vae.safetensors"), 0]
        clip_out = [c, 0]
    for l in loras:
        name, s = (l, 1.0) if isinstance(l, str) else l
        lo = add("LoraLoader", model=mdl, clip=clip_out, lora_name=name, strength_model=float(s), strength_clip=float(s))
        mdl, clip_out = [lo, 0], [lo, 1]
    pos = [add("CLIPTextEncode", clip=clip_out, text=prompt), 0]
    if fam == "flux":
        pos = [add("FluxGuidance", conditioning=pos, guidance=3.5), 0]
    neg = [add("CLIPTextEncode", clip=clip_out, text=negative), 0]
    if image:
        enc = add("VAEEncode", pixels=[add("LoadImage", image=image), 0], vae=vae_out)
        lat, dn = [enc, 0], denoise
    else:
        cls = "EmptySD3LatentImage" if fam in ("flux", "sd3") else "EmptyLatentImage"
        lat, dn = [add(cls, width=width, height=height, batch_size=1), 0], 1.0
    ks = add("KSampler", model=mdl, positive=pos, negative=neg, latent_image=lat, seed=seed, steps=steps,
             cfg=cfg, sampler_name=sampler, scheduler=sched, denoise=dn)
    dec = [add("VAEDecode", samples=[ks, 0], vae=vae_out), 0]
    if upscale_to:
        dec = _upscale_image(add, dec, width, height, int(upscale_to), seed)
    add("SaveImage", images=dec, filename_prefix=f"{prefix}/image")
    return g


def upscale_models() -> tuple[Optional[str], Optional[str]]:
    """(SeedVR2 model, SeedVR2 VAE) file names, biggest model that fits first."""
    names = [_relp(root, f) for root, f in _walk("diffusion_models") if "seedvr2" in f.name.lower()]
    order = ("3b_fp16", "3b_mxfp8", "3b_int8", "3b_fp8", "7b")
    names.sort(key=lambda r: next((i for i, k in enumerate(order) if k in r.lower()), 99))
    return (names[0] if names else None), _pick("vae", "seedvr2", "ema_vae")


def image_upscale_model() -> Optional[str]:
    """First available single-image upscale model in models/upscale_models."""
    return _pick("upscale_models", "ultrasharp", "esrgan", "remacri", "swinir", "4x", "2x", "", exts=UPSCALE_EXTS)


def has_image_upscaler() -> bool:
    """True when either SeedVR2 (model + VAE) or a single-image upscale model is installed."""
    return all(upscale_models()) or bool(image_upscale_model())


def upscale_size(width: int, height: int, short: int) -> tuple[int, int]:
    """Keep the aspect ratio, short side = `short`, both sides even."""
    if width >= height:
        return int(round(width * short / height / 2)) * 2, short
    return short, int(round(height * short / width / 2)) * 2


def _seedvr2(add, images: list, width: int, height: int, short: int, seed: int) -> list:
    """Append ComfyUI's native SeedVR2 restore/upscale chain (one step,
    split into chunks that fit free VRAM, colours matched to the original)."""
    model, vae = upscale_models()
    if not model or not vae:
        raise RuntimeError("1080p upscale needs the SeedVR2 model and VAE "
                           "(place them in ComfyUI/models/diffusion_models and ComfyUI/models/vae)")
    W, H = upscale_size(width, height, short)
    sm = [add("UNETLoader", unet_name=model, weight_dtype="default"), 0]
    sv = [add("VAELoader", vae_name=vae), 0]
    big = [add("ImageScale", image=images, upscale_method="lanczos", width=W, height=H, crop="disabled"), 0]
    pre = [add("SeedVR2Preprocess", resized_images=big), 0]
    enc = [add("VAEEncodeTiled", pixels=pre, vae=sv, tile_size=512, overlap=128, temporal_size=64,
               temporal_overlap=8), 0]
    ch = add("SeedVR2TemporalChunk", latent=enc, temporal_overlap=0, chunking_mode="auto")
    cond = add("SeedVR2Conditioning", model=sm, vae_conditioning=[ch, 0])
    ks = add("KSampler", model=sm, positive=[cond, 0], negative=[cond, 1], latent_image=[ch, 0], seed=seed,
             steps=1, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    mg = add("SeedVR2TemporalMerge", latents=[ks, 0], temporal_overlap=[ch, 1])
    dec = [add("VAEDecodeTiled", samples=[mg, 0], vae=sv, tile_size=512, overlap=128, temporal_size=64,
               temporal_overlap=8), 0]
    return [add("SeedVR2PostProcessing", images=dec, original_resized_images=big, color_correction_method="lab"), 0]


def _upscale_image(add, images: list, width: int, height: int, short: int, seed: int) -> list:
    """Upscale a generated image using SeedVR2 if installed, else an upscale model."""
    if all(upscale_models()):
        return _seedvr2(add, images, width, height, short, seed)
    up_model = image_upscale_model()
    if up_model:
        um = add("UpscaleModelLoader", model_name=up_model)
        up = [add("ImageUpscaleWithModel", upscale_model=[um, 0], image=images), 0]
        W, H = upscale_size(width, height, short)
        return [add("ImageScale", image=up, upscale_method="lanczos", width=W, height=H, crop="disabled"), 0]
    raise RuntimeError("Image upscale needs SeedVR2 or an upscale model in models\\upscale_models")


# ---------------------------------------------------------------- run
def _upload(image: str | Path) -> str:
    p = Path(image)
    with open(p, "rb") as f:
        r = requests.post(url("/upload/image"), files={"image": (p.name, f, "application/octet-stream")},
                     data={"overwrite": "true"}, timeout=120)
    r.raise_for_status()
    js = r.json()
    return f"{js['subfolder']}/{js['name']}" if js.get("subfolder") else js["name"]


def _upload_audio(audio_path: str | Path) -> str:
    """Upload a local audio file into ComfyUI's input directory for LoadAudio.
    ComfyUI serves all input uploads (image and audio) through POST /upload/image."""
    p = Path(audio_path)
    with open(p, "rb") as f:
        r = requests.post(url("/upload/image"), files={"image": (p.name, f, "application/octet-stream")},
                     data={"overwrite": "true"}, timeout=120)
    r.raise_for_status()
    js = r.json()
    return f"{js['subfolder']}/{js['name']}" if js.get("subfolder") else js["name"]


def generate(model: str, prompt: str, negative: str = "", image: Optional[str | Path] = None,
             loras: Optional[Iterable] = None, progress: Optional[Callable[[float, str], None]] = None,
             timeout: float = 3600, helper_gpu: bool = False, audio: Optional[str | Path] = None,
             **opts) -> list[Path]:
    """Run one generation and return the saved files (images, videos, or music).
    Runs on the main GPU by default; helper_gpu=True moves text encoders onto a
    secondary GPU when the main card is tight on VRAM."""
    start(progress)
    img = _upload(image) if image else None
    if image and "image_size" not in opts:
        opts["image_size"] = image_size(image)
    if audio:
        opts["audio"] = _upload_audio(audio)
    wf = build_workflow(model, prompt, negative, img, loras, **opts)
    if helper_gpu and gpu_count() > 1:
        wf = place_on_helper(wf)
    cid = uuid.uuid4().hex
    r = requests.post(url("/prompt"), json={"prompt": wf, "client_id": cid}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI refused the workflow: {r.text[:500]}")
    pid = r.json()["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = requests.get(url(f"/history/{pid}"), timeout=30).json().get(pid)
        if h:
            st = h.get("status") or {}
            if st.get("status_str") == "error":
                msg = next((m[1].get("exception_message") for m in st.get("messages", []) if m[0] == "execution_error"), "")
                raise RuntimeError(f"ComfyUI failed: {msg}")
            files = []
            for out in (h.get("outputs") or {}).values():
                for k in ("images", "videos", "gifs", "video", "audio", "audios"):
                    for it in out.get(k) or []:
                        if isinstance(it, dict) and it.get("filename"):
                            files.append(output_dir() / (it.get("subfolder") or "") / it["filename"])
            if files or st.get("completed"):
                try:
                    from . import prompts as _prompts
                    for _fp in files:
                        _p = Path(_fp)
                        if _p.is_file() and _p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                            _meta = _prompts.extract_workflow_meta(
                                wf,
                                fallback_model=model,
                                fallback_prompt=prompt,
                                fallback_negative=negative,
                                image_path=_p,
                            )
                            if opts.get("upscale_to"):
                                _meta["upscale_to"] = opts["upscale_to"]
                            _txt = _prompts.format_a1111_parameters(**_meta)
                            _prompts.embed_sd_metadata(_p, _txt)
                except Exception:  # noqa: BLE001
                    pass
                return files
        if progress:
            progress(min(0.95, (time.time() - t0) / 120), "Generating")
        time.sleep(1)
    raise RuntimeError("ComfyUI generation timed out")
