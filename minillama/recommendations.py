"""Hardware-aware live Hugging Face trending model recommender (PC & Phone).

Strictly checks real-time AVAILABLE (free) GPU VRAM (or available system RAM on CPU-only
hosts) FIRST before filtering or recommending any models. Outbound requests to Hugging Face
use a generic anonymous User-Agent ('Mozilla/5.0') and fixed public query strings so zero
device, GPU, VRAM, OS, or user details ever leave the machine.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.request
from typing import Any, Optional

from . import engine, hw, models

_LOG = logging.getLogger("minillama.recommendations")

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, Any]] = {}
_CACHE_TTL = 600.0  # 10 minutes for anonymous public HF trending lists

_LLM_SKIP_KEYWORDS = (
    "embed",
    "rerank",
    "bge-",
    "whisper",
    "kokoro",
    "orpheus",
    "parakeet",
    "canary",
    "flux",
    "sdxl",
    "stable-diffusion",
    "illustrious",
    "pony",
    "wan2",
    "wan_",
    "wan-",
    "ltx-video",
    "ltx_video",
    "ltx2",
    "hunyuanvideo",
    "hunyuan-video",
    "mochi",
    "cogvideo",
    "hidream",
    "chroma",
    "z-image",
    "ace-step",
    "acestep",
    "mmproj-only",
)

_IMAGE_DIFFUSION_KEYWORDS = (
    "flux",
    "sdxl",
    "stable-diffusion",
    "illustrious",
    "dreamshaper",
    "juggernaut",
    "realvis",
    "hidream",
    "chroma",
    "z-image",
    "playground-v2",
    "kolors",
)

_VIDEO_DIFFUSION_KEYWORDS = (
    "wan2",
    "wan_",
    "wan-",
    "wanvideo",
    "ltx-video",
    "ltx_video",
    "ltx2",
    "hunyuanvideo",
    "hunyuan-video",
    "cogvideo",
    "mochi",
)

_MUSIC_KEYWORDS = (
    "ace-step",
    "acestep",
    "ace_step",
    "yue",
    "stable-audio",
    "musicgen",
    "audioldm",
    "diffrhythm",
    "songbloom",
)

_SPLIT_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.(?:gguf|safetensors)$", re.IGNORECASE)
_PARAM_B_RE = re.compile(r"(?:^|[-_/ ])(\d+(?:\.\d+)?)\s*[bB](?:[-_/. ]|$)")

_QUANT_PREF = (
    ("Q4_K_M", 0.62),
    ("Q4_K_S", 0.58),
    ("IQ4_XS", 0.55),
    ("Q4_0", 0.58),
    ("Q5_K_M", 0.74),
    ("Q5_K_S", 0.70),
    ("Q6_K", 0.86),
    ("Q8_0", 1.10),
    ("FP8", 1.05),
    ("BF16", 2.05),
    ("F16", 2.05),
)

_CURATED_LLMS: list[dict[str, Any]] = [
    {
        "id": "Qwen/Qwen3-0.6B-GGUF",
        "name": "Qwen3 0.6B",
        "spec": "Qwen/Qwen3-0.6B-GGUF:Q8_0",
        "quant": "Q8_0",
        "params_b": 0.6,
        "est_gb": 0.8,
        "vision": False,
        "desc": "Ultra-light reasoning & chat model — fits even when under 1.5 GB VRAM is free.",
        "tags": ["Fast", "Reasoning", "Tiny"],
    },
    {
        "id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "name": "Qwen2.5 1.5B Instruct",
        "spec": "Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "quant": "Q4_K_M",
        "params_b": 1.5,
        "est_gb": 1.2,
        "vision": False,
        "desc": "Compact everyday assistant with strong multilingual and coding fundamentals.",
        "tags": ["Compact", "Chat", "Low VRAM"],
    },
    {
        "id": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "name": "Llama 3.2 3B Instruct",
        "spec": "bartowski/Llama-3.2-3B-Instruct-GGUF:Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "params_b": 3.2,
        "est_gb": 2.3,
        "vision": False,
        "desc": "Crisp instruction following, summarization, and fast local chat under 2.5 GB.",
        "tags": ["Balanced", "Fast", "3B"],
    },
    {
        "id": "Qwen/Qwen3-4B-GGUF",
        "name": "Qwen3 4B",
        "spec": "Qwen/Qwen3-4B-GGUF:Q4_K_M",
        "quant": "Q4_K_M",
        "params_b": 4.0,
        "est_gb": 2.9,
        "vision": False,
        "desc": "Hybrid thinking + instant chat model punching far above its 4B size class.",
        "tags": ["Reasoning", "4B"],
    },
    {
        "id": "ggml-org/gemma-3-4b-it-GGUF",
        "name": "Gemma 3 4B Vision",
        "spec": "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M",
        "quant": "Q4_K_M",
        "params_b": 4.3,
        "est_gb": 3.4,
        "vision": True,
        "desc": "Multimodal vision + text assistant capable of analyzing images and documents.",
        "tags": ["Vision", "Multimodal", "4B"],
    },
    {
        "id": "Qwen/Qwen3-8B-GGUF",
        "name": "Qwen3 8B",
        "spec": "Qwen/Qwen3-8B-GGUF:Q4_K_M",
        "quant": "Q4_K_M",
        "params_b": 8.2,
        "est_gb": 5.4,
        "vision": False,
        "desc": "Sweet-spot 8B reasoning, coding, and creative writing model for 6 GB+ free VRAM.",
        "tags": ["Coding", "8B"],
    },
    {
        "id": "ggml-org/gemma-3-12b-it-GGUF",
        "name": "Gemma 3 12B Vision",
        "spec": "ggml-org/gemma-3-12b-it-GGUF:Q4_K_M",
        "quant": "Q4_K_M",
        "params_b": 12.2,
        "est_gb": 8.1,
        "vision": True,
        "desc": "High-accuracy multimodal vision + text powerhouse for 9 GB+ free VRAM.",
        "tags": ["Vision", "12B"],
    },
    {
        "id": "Qwen/Qwen3-14B-GGUF",
        "name": "Qwen3 14B",
        "spec": "Qwen/Qwen3-14B-GGUF:Q4_K_M",
        "quant": "Q4_K_M",
        "params_b": 14.8,
        "est_gb": 9.6,
        "vision": False,
        "desc": "Near-frontier reasoning, math, and software engineering on 10 GB+ free VRAM.",
        "tags": ["Reasoning", "Coding", "14B"],
    },
    {
        "id": "ggml-org/gemma-3-27b-it-GGUF",
        "name": "Gemma 3 27B Vision",
        "spec": "ggml-org/gemma-3-27b-it-GGUF:Q4_K_M",
        "quant": "Q4_K_M",
        "params_b": 27.0,
        "est_gb": 17.2,
        "vision": True,
        "desc": "Flagship open multimodal model with deep visual understanding for 18 GB+ free VRAM.",
        "tags": ["Flagship", "Vision", "27B"],
    },
    {
        "id": "Qwen/Qwen3-32B-GGUF",
        "name": "Qwen3 32B",
        "spec": "Qwen/Qwen3-32B-GGUF:Q4_K_M",
        "quant": "Q4_K_M",
        "params_b": 32.8,
        "est_gb": 20.4,
        "vision": False,
        "desc": "Desktop powerhouse for complex architecture, deep research, and multi-step reasoning.",
        "tags": ["Flagship", "Coding", "32B"],
    },
]

_CURATED_MEDIA: dict[str, list[dict[str, Any]]] = {
    "image": [
        {
            "id": "Comfy-Org/stable-diffusion-v1-5-archive",
            "name": "Stable Diffusion 1.5 (FP16)",
            "source": "hf:Comfy-Org/stable-diffusion-v1-5-archive:v1-5-pruned-emaonly-fp16.safetensors",
            "target_type": "checkpoint",
            "category": "image",
            "family": "sd15",
            "est_gb": 2.1,
            "phone_ok": True,
            "desc": "Fast, lightweight 512px–768px image generation (~2.1 GB VRAM).",
            "tags": ["Fast", "Low VRAM", "PC & Phone"],
        },
        {
            "id": "Lykon/dreamshaper-8",
            "name": "DreamShaper 8 (SD 1.5)",
            "source": "https://huggingface.co/Lykon/dreamshaper-8/resolve/main/DreamShaper_8_pruned.safetensors",
            "target_type": "checkpoint",
            "category": "image",
            "family": "sd15",
            "est_gb": 2.1,
            "phone_ok": True,
            "desc": "Popular artistic & photorealistic SD 1.5 checkpoint (~2.1 GB VRAM).",
            "tags": ["Art & Photo", "PC & Phone"],
        },
        {
            "id": "OnomaAIResearch/Illustrious-xl-early-release-v0",
            "name": "Illustrious XL v0.1",
            "source": "https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/resolve/main/Illustrious-XL-v0.1.safetensors",
            "target_type": "checkpoint",
            "category": "image",
            "family": "illustrious",
            "est_gb": 6.5,
            "phone_ok": True,
            "desc": "High-resolution illustration and stylized concept art SDXL checkpoint.",
            "tags": ["Illustration", "SDXL", "1024px"],
        },
        {
            "id": "city96/FLUX.1-schnell-gguf",
            "name": "FLUX.1 Schnell (Q4_K_S GGUF)",
            "source": "https://huggingface.co/city96/FLUX.1-schnell-gguf/resolve/main/flux1-schnell-Q4_K_S.gguf",
            "target_type": "diffusion_model",
            "category": "image",
            "family": "flux",
            "est_gb": 6.8,
            "phone_ok": False,
            "desc": "4-step quantized FLUX.1 Schnell GGUF with crisp prompt adherence & typography.",
            "tags": ["GGUF", "Typography", "FLUX"],
        },
        {
            "id": "stabilityai/sdxl-turbo",
            "name": "SDXL Turbo 1.0 (FP16)",
            "source": "hf:stabilityai/sdxl-turbo:sd_xl_turbo_1.0_fp16.safetensors",
            "target_type": "checkpoint",
            "category": "image",
            "family": "sdxl",
            "est_gb": 6.9,
            "phone_ok": True,
            "desc": "1–4 step real-time SDXL synthesis with crisp composition.",
            "tags": ["1-4 Steps", "SDXL", "Fast"],
        },
        {
            "id": "Comfy-Org/flux1-schnell",
            "name": "FLUX.1 Schnell FP8 All-in-One",
            "source": "https://huggingface.co/Comfy-Org/flux1-schnell/resolve/main/flux1-schnell-fp8.safetensors",
            "target_type": "checkpoint",
            "category": "image",
            "family": "flux",
            "est_gb": 11.9,
            "phone_ok": False,
            "desc": "Single-file FP8 FLUX.1 Schnell checkpoint (encoders + VAE included) for 12 GB+ free VRAM.",
            "tags": ["All-in-One", "FP8", "12GB+"],
        },
    ],
    "music": [
        {
            "id": "Comfy-Org/ACE-Step_ComfyUI_repackaged",
            "name": "ACE-Step v1 3.5B (All-in-One)",
            "source": "https://huggingface.co/Comfy-Org/ACE-Step_ComfyUI_repackaged/resolve/main/all_in_one/ace_step_v1_3.5b.safetensors",
            "target_type": "checkpoint",
            "category": "music",
            "est_gb": 3.8,
            "desc": "Full-song vocals + instrumentals generator from lyrics and genre tags.",
            "tags": ["Full Songs", "Low VRAM"],
        },
        {
            "id": "Comfy-Org/stable-audio-open-1.0_repackaged",
            "name": "Stable Audio Open 1.0",
            "source": "https://huggingface.co/Comfy-Org/stable-audio-open-1.0_repackaged/resolve/main/stable-audio-open-1.0.safetensors",
            "target_type": "checkpoint",
            "category": "music",
            "est_gb": 4.9,
            "desc": "44.1 kHz stereo soundscapes, drum loops, ambient textures, and instrumental stems.",
            "tags": ["Instrumental", "44.1kHz"],
        },
        {
            "id": "Comfy-Org/ace_step_1.5_ComfyUI_files",
            "name": "ACE-Step 1.5 Turbo (AIO)",
            "source": "https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files/resolve/main/checkpoints/ace_step_1.5_turbo_aio.safetensors",
            "target_type": "checkpoint",
            "category": "music",
            "est_gb": 5.6,
            "desc": "Next-gen ACE-Step 1.5 all-in-one checkpoint with rich studio vocals & arrangement.",
            "tags": ["Studio Vocals", "ACE-Step 1.5"],
        },
    ],
    "video": [
        {
            "id": "Comfy-Org/Wan_2.1_ComfyUI_repackaged:1.3B",
            "name": "Wan 2.1 T2V 1.3B (FP16)",
            "source": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
            "target_type": "diffusion_model",
            "category": "video",
            "est_gb": 2.9,
            "desc": "Compact Wan 2.1 video diffusion model designed for 3.5 GB+ free VRAM.",
            "tags": ["Low VRAM", "Text-to-Video", "Wan 2.1"],
        },
        {
            "id": "Lightricks/LTX-Video",
            "name": "LTX-Video 2B v0.9.5",
            "source": "https://huggingface.co/Lightricks/LTX-Video/resolve/main/ltx-video-2b-v0.9.5.safetensors",
            "target_type": "checkpoint",
            "category": "video",
            "est_gb": 4.4,
            "desc": "Real-time capable DiT text-to-video & image-to-video checkpoint from Lightricks.",
            "tags": ["Fast Video", "T2V & I2V"],
        },
        {
            "id": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "name": "Wan 2.2 TI2V 5B (FP16)",
            "source": "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
            "target_type": "diffusion_model",
            "category": "video",
            "est_gb": 9.8,
            "desc": "Unified text + image-to-video 5B model with crisp motion coherence.",
            "tags": ["Wan 2.2", "HD Motion"],
        },
        {
            "id": "Comfy-Org/Wan_2.1_ComfyUI_repackaged:14B",
            "name": "Wan 2.1 T2V 14B (FP8)",
            "source": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_t2v_14B_fp8_e4m3fn.safetensors",
            "target_type": "diffusion_model",
            "category": "video",
            "est_gb": 14.3,
            "desc": "Cinema-grade 14B FP8 video generation model for 15 GB+ free VRAM.",
            "tags": ["Cinema 14B", "FP8"],
        },
    ],
}


def _in_tests() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ


def _avail_ram_mb(total_mb: int) -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available // (1024 * 1024))
    except Exception:  # noqa: BLE001
        return max(512, int(total_mb * 0.55))


def detect_available_vram_budget(override_vram_gb: Optional[float] = None) -> dict[str, Any]:
    """Measure real-time AVAILABLE (free) GPU VRAM and system RAM before recommending."""
    sys_info = hw.system()
    total_ram_mb = int(sys_info.get("ram_mb") or 0)
    avail_ram_mb = _avail_ram_mb(total_ram_mb)
    ram_total_gb = round(max(1.0, total_ram_mb / 1024.0), 1)
    ram_avail_gb = round(max(0.5, avail_ram_mb / 1024.0), 1)

    # Force a fresh GPU query so memory.free reflects right-now available VRAM
    gpus = hw.detect_gpus(fresh=True)

    # If a non-NVIDIA GPU lacked free_mb from WMI/lspci, check llama-server --list-devices if installed
    if gpus and all(g.get("free_mb") is None for g in gpus) and not _in_tests():
        try:
            exe = engine.server_binary()
            if exe:
                devs = hw.list_devices(exe)
                for g in gpus:
                    for d in devs:
                        if d.get("free_mb") is not None and d.get("total_mb"):
                            g["free_mb"] = int(d["free_mb"])
                            break
        except Exception:  # noqa: BLE001
            pass

    best_gpu = None
    best_avail_mb = -1
    for g in gpus:
        tot = int(g.get("vram_mb") or 0)
        free = g.get("free_mb")
        avail = int(free) if free is not None else tot
        if best_gpu is None or avail > best_avail_mb:
            best_gpu = g
            best_avail_mb = avail

    gpu_name = (best_gpu or {}).get("name") or sys_info.get("cpu_name") or "Local Device"
    total_vram_mb = int((best_gpu or {}).get("vram_mb") or 0)
    free_raw = (best_gpu or {}).get("free_mb")
    avail_vram_mb = int(free_raw) if free_raw is not None else total_vram_mb
    used_vram_mb = max(0, total_vram_mb - avail_vram_mb)

    vram_total_gb = round(total_vram_mb / 1024.0, 1) if total_vram_mb > 0 else 0.0
    vram_avail_gb = round(avail_vram_mb / 1024.0, 1) if total_vram_mb > 0 else 0.0
    vram_used_gb = round(used_vram_mb / 1024.0, 1) if total_vram_mb > 0 else 0.0

    if override_vram_gb is not None and override_vram_gb > 0:
        budget_gb = round(float(override_vram_gb), 1)
        mode = "custom"
    elif total_vram_mb >= 1024:
        # Strictly cap recommendations to AVAILABLE (free) VRAM minus 0.5 GB KV-cache safety margin
        budget_gb = round(max(0.0, vram_avail_gb - 0.5), 1)
        mode = "gpu"
    else:
        # CPU / unified RAM fallback: strictly use AVAILABLE free RAM minus 1.0 GB OS headroom
        budget_gb = round(max(0.5, ram_avail_gb - 1.0), 1)
        mode = "ram"

    return {
        "gpu_name": gpu_name,
        "backend": (best_gpu or {}).get("backend") or hw.best_backend(),
        "vram_gb": vram_total_gb,
        "vram_total_gb": vram_total_gb,
        "vram_avail_gb": vram_avail_gb,
        "vram_used_gb": vram_used_gb,
        "free_measured": free_raw is not None,
        "ram_gb": ram_total_gb,
        "ram_total_gb": ram_total_gb,
        "ram_avail_gb": ram_avail_gb,
        "budget_gb": budget_gb,
        "mode": mode,
        "checked_at": round(time.time(), 1),
    }


def _http_json_anonymous(url: str, timeout: float = 5.0, refresh: bool = False) -> Any:
    """Fetch a static public Hugging Face JSON endpoint with zero device/OS/hardware metadata."""
    now = time.time()
    with _CACHE_LOCK:
        cached = _CACHE.get(url)
        if not refresh and cached and (now - cached[0]) < _CACHE_TTL:
            return cached[1]
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    with _CACHE_LOCK:
        _CACHE[url] = (now, data)
    return data


def _infer_params_b(repo_id: str, gguf_meta: Optional[dict[str, Any]]) -> Optional[float]:
    if isinstance(gguf_meta, dict):
        total = gguf_meta.get("total")
        if isinstance(total, (int, float)) and total > 50_000_000:
            return round(float(total) / 1e9, 2)
    m = _PARAM_B_RE.search(repo_id)
    if m:
        try:
            val = float(m.group(1))
            if 0.1 <= val <= 500.0:
                return val
        except ValueError:
            pass
    return None


def _pick_gguf_sibling(siblings: list[dict[str, Any]]) -> tuple[Optional[str], str, float, bool]:
    files: list[str] = []
    has_vision = False
    for s in siblings or []:
        rfn = str((s or {}).get("rfilename") or "")
        low = rfn.lower()
        if "mmproj" in low and low.endswith(".gguf"):
            has_vision = True
            continue
        if not low.endswith(".gguf"):
            continue
        if _SPLIT_SHARD_RE.search(low):
            continue
        if "/" in rfn and any(k in low for k in ("bf16/", "f16/", "fp16/")):
            continue
        files.append(rfn)

    if not files:
        return None, "Q4_K_M", 0.62, has_vision

    upper_map = [(f, f.upper()) for f in files]
    for quant_name, bpp in _QUANT_PREF:
        for orig, up in upper_map:
            if quant_name in up:
                return orig, quant_name, bpp, has_vision

    return files[0], "GGUF", 0.68, has_vision


def _clean_display_name(repo_id: str) -> str:
    tail = repo_id.split("/", 1)[-1]
    tail = re.sub(r"[-_]?GGUF$", "", tail, flags=re.IGNORECASE)
    return tail.replace("_", " ")


def _fetch_live_hf_trending_all(
    budget_gb: float,
    refresh: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], bool]:
    """Fetch anonymous public HF trending lists and filter locally against available VRAM budget."""
    empty_media: dict[str, list[dict[str, Any]]] = {"image": [], "music": [], "video": []}
    if _in_tests() and not refresh:
        return [], empty_media, False

    gguf_url = (
        "https://huggingface.co/api/models?"
        "filter=gguf&sort=trendingScore&direction=-1&limit=56"
        "&expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=siblings&expand[]=pipeline_tag"
    )
    rows: list[Any] = []
    live_ok = False
    try:
        fetched = _http_json_anonymous(gguf_url, timeout=5.0, refresh=refresh)
        if isinstance(fetched, list):
            rows = fetched
            live_ok = True
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("HF trending GGUF fetch skipped: %s", exc)

    llms: list[dict[str, Any]] = []
    media_live: dict[str, list[dict[str, Any]]] = {"image": [], "music": [], "video": []}
    seen_llm_keys: set[str] = set()

    for idx, item in enumerate(rows):
        if not isinstance(item, dict):
            continue
        repo_id = str(item.get("id") or "").strip()
        if not repo_id or "/" not in repo_id:
            continue
        low_id = repo_id.lower()
        ptag = str(item.get("pipeline_tag") or "").lower()
        gguf_meta = item.get("gguf") if isinstance(item.get("gguf"), dict) else None
        siblings = item.get("siblings") if isinstance(item.get("siblings"), list) else []
        chosen_file, quant, bpp, has_vision = _pick_gguf_sibling(siblings)

        # Route trending Image / Video GGUF diffusion models into their studio buckets if they fit available VRAM!
        if any(skip_m in low_id for skip_m in ("lora", "imagesr", "upscal", "controlnet", "inpaint-adapter")):
            continue
        is_img_gguf = ptag in ("text-to-image",) or any(k in low_id for k in _IMAGE_DIFFUSION_KEYWORDS)
        is_vid_gguf = ptag in ("text-to-video", "image-to-video") or any(k in low_id for k in _VIDEO_DIFFUSION_KEYWORDS)
        if (is_img_gguf or is_vid_gguf) and chosen_file:
            params_b = _infer_params_b(repo_id, gguf_meta) or (12.0 if "flux" in low_id else 5.0 if "5b" in low_id else 14.0 if "14b" in low_id else 6.5)
            est_gb = round(max(1.5, params_b * bpp + 0.4), 1)
            if est_gb <= budget_gb:
                bucket = "video" if is_vid_gguf else "image"
                if len(media_live[bucket]) < 4:
                    clean_nm = _clean_display_name(repo_id)
                    media_live[bucket].append({
                        "id": repo_id,
                        "name": f"{clean_nm} ({quant})",
                        "source": f"hf:{repo_id}:{chosen_file}",
                        "target_type": "diffusion_model",
                        "category": bucket,
                        "family": "sdxl" if "sdxl" in low_id or "illustrious" in low_id else ("sd15" if "1.5" in low_id else "flux"),
                        "est_gb": est_gb,
                        "phone_ok": bool(bucket == "image" and any(k in low_id for k in ("sdxl", "illustrious", "1.5", "dreamshaper"))),
                        "trending": True,
                        "fits": True,
                        "desc": f"Trending #{idx + 1} on Hugging Face · ~{est_gb} GB {quant} GGUF (fits your {budget_gb} GB available VRAM).",
                        "tags": [f"Trending #{idx + 1}", quant, "GGUF"],
                    })
            continue

        if any(bad in low_id for bad in _LLM_SKIP_KEYWORDS):
            continue
        if ptag and ptag not in ("text-generation", "image-text-to-text", "conversational", "any-to-any"):
            continue
        if not chosen_file and not gguf_meta:
            continue

        params_b = _infer_params_b(repo_id, gguf_meta)
        if params_b is None:
            continue

        est_gb = round(max(0.4, params_b * bpp + (0.45 if has_vision else 0.30)), 1)
        if est_gb > budget_gb:
            continue

        clean_nm = _clean_display_name(repo_id)
        dedup_key = re.sub(r"[^a-z0-9]+", "", clean_nm.lower())
        if dedup_key in seen_llm_keys:
            continue
        seen_llm_keys.add(dedup_key)

        spec = f"{repo_id}:{chosen_file}" if chosen_file else f"{repo_id}:{quant}"
        arch = str((gguf_meta or {}).get("architecture") or "").strip()
        ctx = int((gguf_meta or {}).get("context_length") or 0)
        tags = [f"Trending #{idx + 1}", quant]
        if has_vision or ptag == "image-text-to-text":
            tags.append("Vision")
        if ctx >= 32768:
            tags.append(f"{ctx // 1024}K Ctx")

        llms.append({
            "id": repo_id,
            "name": clean_nm,
            "spec": spec,
            "quant": quant,
            "params_b": round(params_b, 1),
            "est_gb": est_gb,
            "vision": bool(has_vision or ptag == "image-text-to-text"),
            "likes": int(item.get("likes") or 0),
            "downloads": int(item.get("downloads") or 0),
            "trending": True,
            "arch": arch or "gguf",
            "desc": f"Trending on Hugging Face ({repo_id.split('/')[0]}) · ~{est_gb} GB {quant} GGUF.",
            "tags": tags,
        })
        if len(llms) >= 8:
            break

    # Also check trending single-file Image / Music / Video checkpoints on Hugging Face
    extra_queries = (
        ("image", "https://huggingface.co/api/models?pipeline_tag=text-to-image&sort=trendingScore&direction=-1&limit=20&expand[]=siblings&expand[]=likes"),
        ("music", "https://huggingface.co/api/models?pipeline_tag=text-to-audio&sort=trendingScore&direction=-1&limit=16&expand[]=siblings&expand[]=likes"),
        ("video", "https://huggingface.co/api/models?pipeline_tag=image-to-video&sort=trendingScore&direction=-1&limit=16&expand[]=siblings&expand[]=likes"),
    )
    for cat, q_url in extra_queries:
        if len(media_live[cat]) >= 3:
            continue
        try:
            mrows = _http_json_anonymous(q_url, timeout=4.0, refresh=refresh)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(mrows, list):
            continue
        for rank_i, mitem in enumerate(mrows):
            if not isinstance(mitem, dict):
                continue
            rid = str(mitem.get("id") or "").strip()
            low_r = rid.lower()
            if not rid or "/" not in rid:
                continue
            if mitem.get("gated"):
                continue
            if any(bad_m in low_r for bad_m in ("lora", "adapter", "controlnet", "upscal", "imagesr", "black-forest-labs/flux.1-dev")):
                continue
            if cat == "music" and not any(k in low_r for k in _MUSIC_KEYWORDS):
                continue
            if cat == "video" and not any(k in low_r for k in _VIDEO_DIFFUSION_KEYWORDS):
                continue
            sibs = mitem.get("siblings") if isinstance(mitem.get("siblings"), list) else []
            single_weights = [
                str(s.get("rfilename") or "")
                for s in sibs
                if isinstance(s, dict)
                and str(s.get("rfilename") or "").lower().endswith((".safetensors", ".gguf"))
                and not _SPLIT_SHARD_RE.search(str(s.get("rfilename") or ""))
                and "/" not in str(s.get("rfilename") or "")
            ]
            if not single_weights:
                continue
            best_w = single_weights[0]
            for cand in single_weights:
                clow = cand.lower()
                if any(q in clow for q in ("fp8", "q4_k", "pruned", "fp16", "turbo")):
                    best_w = cand
                    break
            pb = _infer_params_b(rid, None)
            min_cat_gb = 3.8 if cat == "music" else (2.8 if cat == "video" else 1.8)
            if pb:
                est = round(max(min_cat_gb, pb * (1.05 if "fp8" in best_w.lower() else 0.65 if best_w.lower().endswith(".gguf") else 2.0)), 1)
            else:
                est = 2.1 if (cat == "image" and "1.5" in low_r) else (6.6 if any(x in low_r for x in ("xl", "illustrious", "pony")) else (5.6 if (cat == "music" and "1.5" in low_r) else (4.8 if cat == "music" else 6.8)))
            if est > budget_gb:
                continue
            if any(x["id"].lower() == rid.lower() for x in media_live[cat]):
                continue
            media_live[cat].append({
                "id": rid,
                "name": _clean_display_name(rid),
                "source": f"hf:{rid}:{best_w}",
                "target_type": "diffusion_model" if best_w.lower().endswith(".gguf") else "checkpoint",
                "category": cat,
                "family": "sd15" if "1.5" in low_r else ("illustrious" if "illustrious" in low_r else ("sdxl" if "xl" in low_r else "other")),
                "est_gb": est,
                "phone_ok": bool(cat == "image" and any(x in low_r for x in ("1.5", "sdxl", "illustrious", "dreamshaper"))),
                "trending": True,
                "fits": True,
                "desc": f"Trending on Hugging Face · {best_w} (~{est} GB).",
                "tags": [f"Trending #{rank_i + 1}", f"~{est} GB"],
            })
            if len(media_live[cat]) >= 4:
                break

    return llms, media_live, live_ok


def get_recommendations(
    *,
    vram_gb: Optional[float] = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Check real-time AVAILABLE VRAM first, then recommend fitting trending models."""
    hw_info = detect_available_vram_budget(override_vram_gb=vram_gb)
    budget = float(hw_info["budget_gb"])

    installed_names = {m.name.lower() for m in models.list_models()}

    live_llms, live_media, live_ok = _fetch_live_hf_trending_all(budget, refresh=refresh)
    seen_ids = {m["id"].lower() for m in live_llms}

    curated_fit = [
        dict(c, trending=False, likes=0, downloads=0)
        for c in _CURATED_LLMS
        if float(c["est_gb"]) <= budget and c["id"].lower() not in seen_ids
    ]
    curated_fit.sort(key=lambda x: float(x["est_gb"]), reverse=True)

    combined_llms = (live_llms + curated_fit)[:8]
    for item in combined_llms:
        repo_tail = item["id"].split("/")[-1].lower()
        item["installed"] = any(repo_tail in nm or item["name"].lower().replace(" ", "-") in nm for nm in installed_names)
        item["fits"] = True

    media_out: dict[str, list[dict[str, Any]]] = {}
    for cat in ("image", "music", "video"):
        live_cat = list(live_media.get(cat) or [])
        seen_m = {m["id"].lower() for m in live_cat}
        fitted = list(live_cat)
        for entry in _CURATED_MEDIA.get(cat, []):
            if entry["id"].lower() in seen_m:
                continue
            if float(entry["est_gb"]) <= budget:
                cp = dict(entry)
                cp["fits"] = True
                cp["trending"] = False
                fitted.append(cp)
        media_out[cat] = fitted[:6]

    return {
        "ok": True,
        "live_hf": live_ok,
        "hardware": hw_info,
        "llm": combined_llms,
        "image": media_out["image"],
        "music": media_out["music"],
        "video": media_out["video"],
    }
