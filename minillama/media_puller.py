"""Stable Diffusion, Video & Music ComfyUI model puller (Civitai, Hugging Face, and direct URLs)."""
from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, quote, urlencode, urlparse

from . import comfy, config, net

_LOG = logging.getLogger("minillama.media_puller")
_LOCK = threading.Lock()
_THREAD: Optional[threading.Thread] = None
_STATE: dict[str, Any] = {
    "state": "idle",
    "source": None,
    "category": None,
    "target_type": None,
    "filename": None,
    "progress": 0,
    "downloaded": 0,
    "total": 0,
    "message": "",
    "path": None,
    "error": None,
}

TYPE_TO_FOLDER: dict[str, str] = {
    "checkpoint": "checkpoints",
    "checkpoints": "checkpoints",
    "lora": "loras",
    "loras": "loras",
    "locon": "loras",
    "diffusion_model": "diffusion_models",
    "diffusion_models": "diffusion_models",
    "unet": "diffusion_models",
    "vae": "vae",
    "text_encoder": "text_encoders",
    "text_encoders": "text_encoders",
    "clip": "text_encoders",
    "upscaler": "upscale_models",
    "upscale_models": "upscale_models",
    "audio_encoder": "audio_encoders",
    "audio_encoders": "audio_encoders",
    "controlnet": "controlnet",
}

_CIVITAI_TYPE_MAP = {
    "checkpoint": "checkpoint",
    "lora": "lora",
    "locon": "lora",
    "dora": "lora",
    "vae": "vae",
    "upscaler": "upscaler",
    "controlnet": "controlnet",
}

_WEIGHT_EXTS = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth")

MEDIA_PRESETS: dict[str, dict[str, Any]] = {
    "video": {
        "searches": [
            "Wan 2.2 5B",
            "Wan 2.1 14B",
            "LTX-Video",
            "Wan LoRA",
            "UMT5 text encoder",
            "SeedVR2 upscale",
        ],
        "hf_repos": [
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "label": "Wan 2.2 (Comfy-Org)",
                "desc": "TI2V-5B / 14B diffusion models, Wan 2.2 VAE & UMT5 encoder",
            },
            {
                "repo": "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                "label": "Wan 2.1 (Comfy-Org)",
                "desc": "14B T2V/I2V diffusion models, VAE & UMT5",
            },
            {
                "repo": "Lightricks/LTX-Video",
                "label": "LTX-Video (Lightricks)",
                "desc": "Official LTX-Video checkpoints",
            },
            {
                "repo": "Kijai/WanVideo_comfy",
                "label": "WanVideo Comfy (Kijai)",
                "desc": "Quantized Wan video models & LoRAs",
            },
        ],
    },
    "music": {
        "searches": [
            "ACE-Step 1.5",
            "ACE-Step",
            "YuE2",
            "SheetSage2",
            "music LoRA",
            "audio diffusion",
        ],
        "hf_repos": [
            {
                "repo": "Comfy-Org/ace_step_1.5_ComfyUI_files",
                "label": "ACE-Step 1.5 (Comfy-Org)",
                "desc": "ACE-Step 1.5 checkpoints, DiT, Qwen encoders & VAE",
            },
            {
                "repo": "Comfy-Org/ACE-Step_ComfyUI_repackaged",
                "label": "ACE-Step 1.0 (Comfy-Org)",
                "desc": "All-in-one ACE-Step checkpoint",
            },
            {
                "repo": "ACE-Step/Ace-Step1.5",
                "label": "ACE-Step 1.5 Official",
                "desc": "Official ACE-Step 1.5 weights",
            },
        ],
    },
    "image": {
        "searches": [
            "SDXL",
            "Pony",
            "Illustrious",
            "Flux",
            "SD3.5",
            "LoRA",
        ],
        "hf_repos": [
            {
                "repo": "Comfy-Org/flux1-dev",
                "label": "Flux.1 Dev (Comfy-Org)",
                "desc": "FP8 Flux checkpoints & encoders",
            },
            {
                "repo": "Comfy-Org/stable-diffusion-3.5-fp8",
                "label": "SD 3.5 FP8 (Comfy-Org)",
                "desc": "SD3.5 checkpoints & CLIP/T5",
            },
            {
                "repo": "stabilityai/stable-diffusion-xl-base-1.0",
                "label": "SDXL 1.0 Base",
                "desc": "Official SDXL checkpoint",
            },
        ],
    },
}


def media_pull_status() -> dict[str, Any]:
    with _LOCK:
        return dict(_STATE)


def reset() -> None:
    global _THREAD
    with _LOCK:
        _THREAD = None
        _STATE.clear()
        _STATE.update(
            state="idle", source=None, category=None, target_type=None, filename=None,
            progress=0, downloaded=0, total=0, message="", path=None, error=None,
        )


def _fmt_bytes(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.0f} KB"
    return f"{n} B"


def _allow_host_for(url: str) -> None:
    host = (urlparse(url).hostname or "").strip().lower()
    if host and host not in ("127.0.0.1", "localhost", "::1"):
        net.allow(host)


def _allow_hf_hosts() -> None:
    net.allow("huggingface.co")
    net.allow("*.huggingface.co")
    net.allow("*.hf.co")


def _allow_civitai_hosts() -> None:
    net.allow("civitai.com")
    net.allow("*.civitai.com")
    net.allow("*.r2.cloudflarestorage.com")


def _civitai_api_key(override: Optional[str] = None) -> str:
    if override and str(override).strip():
        return str(override).strip()
    return str(config.load().get("civitai_api_key") or os.environ.get("CIVITAI_API_KEY") or "").strip()


def _hf_token(override: Optional[str] = None) -> str:
    if override and str(override).strip():
        return str(override).strip()
    cfg = config.load()
    return str(
        cfg.get("hf_token")
        or cfg.get("huggingface_token")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()


def infer_target_type(
    filename: str = "",
    *,
    base_model: str = "",
    model_type: str = "",
    category: str = "",
    repo_path: str = "",
) -> str:
    """Infer the ComfyUI target_type ('checkpoint', 'diffusion_model', 'lora', etc.)."""
    fn = str(filename or "").strip().lower()
    rp = str(repo_path or "").strip().lower()
    bm = str(base_model or "").strip().lower()
    mt = str(model_type or "").strip().lower()
    cat = str(category or "").strip().lower()
    hay = f"{rp}/{fn}".strip("/")

    if mt in ("lora", "locon", "dora"):
        return "lora"
    if mt == "vae":
        return "vae"
    if mt == "controlnet":
        return "controlnet"
    if mt in ("upscaler", "upscale_models"):
        return "upscaler"
    if mt in ("audio_encoder", "audio_encoders"):
        return "audio_encoder"
    if mt in ("text_encoder", "text_encoders", "clip"):
        return "text_encoder"
    if mt in ("diffusion_model", "diffusion_models", "unet"):
        return "diffusion_model"

    if "sheetsage" in hay or "audio_encoder" in hay or "/audio_encoders/" in f"/{hay}":
        return "audio_encoder"
    if "/loras/" in f"/{hay}" or "lora" in fn:
        return "lora"
    if "/controlnet/" in f"/{hay}" or "controlnet" in fn:
        return "controlnet"
    if "/vae/" in f"/{hay}" or re.search(r"(^|[_\-.])vae([_\-.]|$)", fn) or fn == "ae.safetensors":
        return "vae"
    if "/text_encoders/" in f"/{hay}" or "/clip/" in f"/{hay}" or any(
        tok in fn for tok in ("umt5", "t5xxl", "clip_l", "clip_g", "qwen_0.6b_ace", "qwen_4b_ace", "text_encoder")
    ):
        return "text_encoder"
    if "seedvr2" in hay:
        return "vae" if "vae" in fn else "diffusion_model"
    if "/upscale_models/" in f"/{hay}" or any(tok in fn for tok in ("esrgan", "ultrasharp", "4x-", "upscal")):
        return "upscaler"
    if "/diffusion_models/" in f"/{hay}" or "/unet/" in f"/{hay}":
        return "diffusion_model"

    if "wan" in bm or "hunyuan" in bm or "wan" in fn or "hunyuan" in fn:
        return "diffusion_model"
    if "yue2" in hay:
        return "checkpoint"
    if any(tok in hay for tok in ("acestep", "ace_step", "ace-step")):
        return "diffusion_model" if ("dit" in fn or "unet" in fn) else "checkpoint"
    if "ltx" in hay or "ltxv" in bm:
        return "diffusion_model" if ("unet" in fn or "diffusion" in hay) else "checkpoint"

    if cat == "video":
        return "diffusion_model"
    return "checkpoint"


def get_presets(category: Optional[str] = None) -> dict[str, Any]:
    """Return curated searches & Hugging Face starter repos for a studio category or all."""
    if category is None:
        return {k: {"searches": list(v["searches"]), "hf_repos": [dict(r) for r in v["hf_repos"]]} for k, v in MEDIA_PRESETS.items()}
    cat = str(category or "").strip().lower()
    entry = MEDIA_PRESETS.get(cat) or MEDIA_PRESETS["image"]
    return {"searches": list(entry["searches"]), "hf_repos": [dict(r) for r in entry["hf_repos"]]}


def _clean_hf_repo(repo_id: str) -> str:
    raw = str(repo_id or "").strip()
    if raw.lower().startswith("hf:"):
        raw = raw[3:].strip()
    if raw.startswith("http://") or raw.startswith("https://"):
        parsed = urlparse(raw)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2:
            raw = f"{parts[0]}/{parts[1]}"
    raw = raw.strip("/")
    if not re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", raw):
        raise ValueError("Invalid Hugging Face repo id; expected 'owner/repo'")
    return raw


def _filter_hf_files(
    repo_id: str,
    siblings: list[dict[str, Any]],
    *,
    category: str = "",
    model_type: str = "",
) -> list[dict[str, Any]]:
    want_mt = str(model_type or "").strip().lower()
    if want_mt == "auto":
        want_mt = ""
    rows: list[dict[str, Any]] = []
    for sib in siblings or []:
        if not isinstance(sib, dict):
            continue
        rfn = str(sib.get("rfilename") or "").strip()
        if not rfn:
            continue
        low = rfn.lower()
        if not any(low.endswith(ext) for ext in _WEIGHT_EXTS):
            continue
        if "training_args" in low or "optimizer" in low or "scheduler" in low and low.endswith(".pt"):
            continue
        fname = Path(rfn).name
        lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else {}
        size_bytes = int(lfs.get("size") or sib.get("size") or 0)
        tt = infer_target_type(fname, category=category, repo_path=rfn)
        ext_rank = 0 if low.endswith(".safetensors") else (1 if low.endswith(".gguf") else 2)
        mt_rank = 0 if (want_mt and tt == want_mt) else 1
        rows.append({
            "rfilename": rfn,
            "filename": fname,
            "size_bytes": size_bytes,
            "size_label": _fmt_bytes(size_bytes) if size_bytes else "",
            "target_type": tt,
            "folder": TYPE_TO_FOLDER.get(tt, "checkpoints"),
            "source": f"hf:{repo_id}:{rfn}",
            "_rank": (mt_rank, ext_rank, rfn.lower()),
        })
    rows.sort(key=lambda r: r.pop("_rank"))
    return rows


def list_huggingface_files(
    repo_id: str,
    *,
    category: Optional[str] = None,
    model_type: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> list[dict[str, Any]]:
    """List downloadable model files in a Hugging Face repository with auto-routed folders."""
    cleaned = _clean_hf_repo(repo_id)
    _allow_hf_hosts()
    headers: dict[str, str] = {}
    tok = _hf_token(hf_token)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    url = f"https://huggingface.co/api/models/{cleaned}?blobs=true"
    r = net.get(url, headers=headers or None, timeout=30)
    r.raise_for_status()
    data = r.json()
    return _filter_hf_files(
        cleaned,
        data.get("siblings") or [],
        category=str(category or ""),
        model_type=str(model_type or ""),
    )


def search_huggingface(
    query: str,
    *,
    category: Optional[str] = None,
    model_type: Optional[str] = None,
    limit: int = 12,
    hf_token: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Search Hugging Face model repositories and return normalized cards with model files."""
    q = str(query or "").strip()
    if not q:
        raise ValueError("query is required")
    _allow_hf_hosts()
    headers: dict[str, str] = {}
    tok = _hf_token(hf_token)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    params = {
        "search": q,
        "limit": max(1, min(24, int(limit or 12))),
        "sort": "downloads",
        "direction": "-1",
        "full": "true",
    }
    url = f"https://huggingface.co/api/models?{urlencode(params)}"
    r = net.get(url, headers=headers or None, timeout=30)
    r.raise_for_status()
    items = r.json()
    if not isinstance(items, list):
        items = items.get("items") or items.get("models") or []
    cat = str(category or "")
    mt = str(model_type or "")
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        repo_id = str(item.get("id") or item.get("modelId") or "").strip()
        if not repo_id:
            continue
        all_files = _filter_hf_files(repo_id, item.get("siblings") or [], category=cat, model_type=mt)
        files = all_files[:20]
        primary = files[0] if files else None
        tt = primary["target_type"] if primary else infer_target_type(repo_id, category=cat, model_type=mt)
        out.append({
            "source_kind": "huggingface",
            "id": repo_id,
            "repo_id": repo_id,
            "name": repo_id,
            "type": "HF Repo",
            "pipeline_tag": item.get("pipeline_tag") or "",
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "gated": bool(item.get("gated")),
            "files": files,
            "file_count": len(all_files),
            "primary_file": primary,
            "target_type": tt,
            "folder": TYPE_TO_FOLDER.get(tt, "checkpoints"),
            "filename": primary["filename"] if primary else "",
            "source": primary["source"] if primary else f"hf:{repo_id}",
            "size_bytes": primary["size_bytes"] if primary else 0,
            "size_label": primary["size_label"] if primary else "",
            "page_url": f"https://huggingface.co/{repo_id}",
        })
    return out


def search_civitai(
    query: str,
    *,
    model_type: Optional[str] = None,
    category: Optional[str] = None,
    base_model: Optional[str] = None,
    limit: int = 12,
    api_key: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Search Civitai models/LoRAs/VAEs/Upscalers and return normalized cards."""
    q = str(query or "").strip()
    if not q:
        raise ValueError("query is required")
    _allow_civitai_hosts()
    params: dict[str, Any] = {"query": q, "limit": max(1, min(24, int(limit or 12)))}
    if model_type:
        mt_map = {
            "checkpoint": "Checkpoint",
            "diffusion_model": "Checkpoint",
            "lora": "LORA",
            "vae": "VAE",
            "upscaler": "Upscaler",
            "controlnet": "Controlnet",
        }
        mapped = mt_map.get(str(model_type).strip().lower())
        if mapped:
            params["types"] = mapped
    if base_model and str(base_model).strip():
        params["baseModels"] = str(base_model).strip()
    headers = {}
    key = _civitai_api_key(api_key)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    url = f"https://civitai.com/api/v1/models?{urlencode(params)}"
    r = net.get(url, headers=headers or None, timeout=30)
    r.raise_for_status()
    data = r.json()
    out: list[dict[str, Any]] = []
    for item in data.get("items") or []:
        versions = item.get("modelVersions") or []
        ver = versions[0] if versions else {}
        files = ver.get("files") or []
        primary = next((f for f in files if f.get("primary")), files[0] if files else {})
        images = ver.get("images") or []
        thumb = images[0].get("url") if images and isinstance(images[0], dict) else ""
        size_kb = float(primary.get("sizeKB") or 0)
        mtype = str(item.get("type") or "Checkpoint")
        bm_val = ver.get("baseModel") or ""
        fname = primary.get("name") or ""
        mapped_civitai = _CIVITAI_TYPE_MAP.get(mtype.lower(), "checkpoint")
        tt = infer_target_type(fname, base_model=bm_val, model_type=mapped_civitai, category=category or "")
        out.append({
            "source_kind": "civitai",
            "source": f"civitai:{item.get('id')}",
            "id": item.get("id"),
            "version_id": ver.get("id"),
            "version_name": ver.get("name") or "",
            "name": item.get("name") or "",
            "type": mtype,
            "target_type": tt,
            "folder": TYPE_TO_FOLDER.get(tt, "checkpoints"),
            "base_model": bm_val,
            "filename": fname,
            "size_bytes": int(size_kb * 1024),
            "size_label": _fmt_bytes(int(size_kb * 1024)) if size_kb else "",
            "download_url": primary.get("downloadUrl") or ver.get("downloadUrl") or "",
            "thumbnail": thumb,
            "page_url": f"https://civitai.com/models/{item.get('id')}",
        })
    return out


def resolve_media_source(
    source: str,
    *,
    target_type: Optional[str] = None,
    filename: Optional[str] = None,
    api_key: Optional[str] = None,
    category: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """Resolve a Civitai URL/ID, Hugging Face URL/spec, or direct URL into download metadata."""
    raw = str(source or "").strip()
    if not raw:
        raise ValueError("source URL or Civitai/HF spec is required")
    explicit_tt = None if (not target_type or str(target_type).strip().lower() == "auto") else str(target_type).strip().lower()
    cat = str(category or "").strip().lower()
    key = _civitai_api_key(api_key)
    hf_tok = _hf_token(hf_token)
    headers: dict[str, str] = {}

    # 1. Civitai model URL / version URL / civitai:<id>
    civ_m = re.match(r"^(?:civitai:|https?://(?:www\.)?civitai\.com/models/)(\d+)", raw, re.I)
    civ_dl = re.match(r"^https?://(?:www\.)?civitai\.com/api/download/models/(\d+)", raw, re.I)
    if civ_m:
        model_id = civ_m.group(1)
        qs = parse_qs(urlparse(raw).query) if raw.startswith("http") else {}
        want_ver = (qs.get("modelVersionId") or [None])[0]
        _allow_civitai_hosts()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        r = net.get(f"https://civitai.com/api/v1/models/{model_id}", headers=headers or None, timeout=30)
        r.raise_for_status()
        data = r.json()
        versions = data.get("modelVersions") or []
        ver = next((v for v in versions if str(v.get("id")) == str(want_ver)), None) if want_ver else (versions[0] if versions else None)
        if not ver:
            raise LookupError(f"Civitai model {model_id} has no downloadable versions")
        files = ver.get("files") or []
        primary = next((f for f in files if f.get("primary")), files[0] if files else None)
        if not primary:
            raise LookupError(f"Civitai version {ver.get('id')} has no files")
        dl_url = primary.get("downloadUrl") or ver.get("downloadUrl")
        if key and "token=" not in dl_url:
            sep = "&" if "?" in dl_url else "?"
            dl_url = f"{dl_url}{sep}token={quote(key)}"
        fname = filename or primary.get("name") or f"civitai_{model_id}.safetensors"
        mapped_civitai = _CIVITAI_TYPE_MAP.get(str(data.get("type") or "").lower(), "checkpoint")
        inferred_type = infer_target_type(
            fname,
            base_model=str(ver.get("baseModel") or ""),
            model_type=mapped_civitai,
            category=cat,
        )
        sha = (primary.get("hashes") or {}).get("SHA256")
        return {
            "url": dl_url,
            "filename": Path(fname).name,
            "target_type": (explicit_tt or inferred_type).lower(),
            "size_bytes": int(float(primary.get("sizeKB") or 0) * 1024),
            "sha256": sha,
            "headers": headers,
        }

    if civ_dl:
        _allow_civitai_hosts()
        dl_url = raw
        if key and "token=" not in dl_url:
            sep = "&" if "?" in dl_url else "?"
            dl_url = f"{dl_url}{sep}token={quote(key)}"
        fname = filename or f"civitai_{civ_dl.group(1)}.safetensors"
        inferred = infer_target_type(fname, category=cat)
        return {
            "url": dl_url,
            "filename": Path(fname).name,
            "target_type": (explicit_tt or inferred).lower(),
            "size_bytes": 0,
            "sha256": None,
            "headers": headers,
        }

    # 2. Hugging Face shorthand hf:user/repo:path/to/file.safetensors
    if raw.lower().startswith("hf:") and raw.count(":") >= 2:
        _, repo, fpath = raw.split(":", 2)
        repo_clean = _clean_hf_repo(repo)
        _allow_hf_hosts()
        if hf_tok:
            headers["Authorization"] = f"Bearer {hf_tok}"
        dl_url = f"https://huggingface.co/{repo_clean}/resolve/main/{quote(fpath.lstrip('/'), safe='/')}"
        fname = filename or Path(fpath).name
        inferred = infer_target_type(fname, category=cat, repo_path=fpath)
        return {
            "url": dl_url,
            "filename": Path(fname).name,
            "target_type": (explicit_tt or inferred).lower(),
            "size_bytes": 0,
            "sha256": None,
            "headers": headers,
        }

    # 2b. Bare HF repo spec hf:user/repo or https://huggingface.co/user/repo (pick primary matching file)
    bare_hf_url = re.match(r"^https?://(?:www\.)?huggingface\.co/([^/]+/[^/?#]+)/?$", raw, re.I)
    if (raw.lower().startswith("hf:") and raw.count(":") == 1) or bare_hf_url:
        repo_spec = bare_hf_url.group(1) if bare_hf_url else raw
        repo_clean = _clean_hf_repo(repo_spec)
        repo_files = list_huggingface_files(repo_clean, category=cat, model_type=explicit_tt, hf_token=hf_tok)
        if not repo_files:
            raise LookupError(f"Hugging Face repo {repo_clean} has no downloadable .safetensors/.gguf/.ckpt weights")
        pick = repo_files[0]
        _allow_hf_hosts()
        if hf_tok:
            headers["Authorization"] = f"Bearer {hf_tok}"
        dl_url = f"https://huggingface.co/{repo_clean}/resolve/main/{quote(pick['rfilename'].lstrip('/'), safe='/')}"
        fname = filename or pick["filename"]
        return {
            "url": dl_url,
            "filename": Path(fname).name,
            "target_type": (explicit_tt or pick["target_type"]).lower(),
            "size_bytes": int(pick.get("size_bytes") or 0),
            "sha256": None,
            "headers": headers,
        }

    if "huggingface.co/" in raw.lower() and "/blob/" in raw:
        raw = raw.replace("/blob/", "/resolve/", 1)

    if not re.match(r"^https?://", raw, re.I):
        raise ValueError("Provide a Civitai URL/ID (civitai:12345), Hugging Face URL (hf:user/repo:file.safetensors), or https:// URL")

    _allow_host_for(raw)
    host = (urlparse(raw).hostname or "").strip().lower()
    if hf_tok and (host.endswith("huggingface.co") or host.endswith("hf.co")):
        _allow_hf_hosts()
        headers["Authorization"] = f"Bearer {hf_tok}"
    url_path = urlparse(raw).path
    url_name = Path(url_path).name
    fname = filename or url_name or "model.safetensors"
    inferred = infer_target_type(fname, category=cat, repo_path=url_path)
    return {
        "url": raw,
        "filename": Path(fname).name,
        "target_type": (explicit_tt or inferred).lower(),
        "size_bytes": 0,
        "sha256": None,
        "headers": headers,
    }


def start_media_pull(
    source: str,
    *,
    target_type: Optional[str] = None,
    filename: Optional[str] = None,
    api_key: Optional[str] = None,
    category: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """Start downloading a Stable Diffusion / Video / Music ComfyUI model in the background."""
    global _THREAD
    resolved = resolve_media_source(
        source,
        target_type=target_type,
        filename=filename,
        api_key=api_key,
        category=category,
        hf_token=hf_token,
    )
    folder_name = TYPE_TO_FOLDER.get(resolved["target_type"])
    if not folder_name:
        raise ValueError(f"Unsupported target_type '{resolved['target_type']}'. Valid: {', '.join(sorted(set(TYPE_TO_FOLDER.values())))}")

    dest_dir = comfy.models_dir() / folder_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r'[<>:"/\\|?*]+', "_", resolved["filename"]).strip() or "model.safetensors"
    dest_path = dest_dir / safe_name

    if resolved["size_bytes"]:
        free = shutil.disk_usage(dest_dir).free
        if free < resolved["size_bytes"] + (512 << 20):
            raise OSError(f"Not enough free space in {dest_dir} for {_fmt_bytes(resolved['size_bytes'])}")

    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return dict(_STATE)
        _STATE.update(
            state="running",
            source=source,
            category=category,
            target_type=folder_name,
            filename=safe_name,
            progress=0,
            downloaded=0,
            total=resolved["size_bytes"],
            message=f"Starting download of {safe_name} → models/{folder_name}/...",
            path=None,
            error=None,
        )

        def _worker() -> None:
            last_upd = [0.0, -1]
            start_mono = [0.0]
            start_bytes = [0]

            def _fmt_eta(sec: float) -> str:
                s = max(1, int(round(sec)))
                if s < 60:
                    return f"~{s}s left"
                m, r = divmod(s, 60)
                if m < 60:
                    return f"~{m}m {r:02d}s left"
                h, m = divmod(m, 60)
                return f"~{h}h {m:02d}m left"

            try:
                part = dest_path.with_name(dest_path.name + ".part")

                def _on_prog(done: int, total: Optional[int] = None) -> None:
                    d_i = max(0, int(done or 0))
                    t_i = max(0, int(total or resolved["size_bytes"] or 0))
                    pct = min(99, max(0, int(d_i * 100 / t_i))) if t_i else 0
                    now = time.monotonic()
                    if start_mono[0] == 0.0:
                        start_mono[0] = now
                        start_bytes[0] = d_i
                    if now - last_upd[0] < 0.15 and pct == last_upd[1] and (not t_i or d_i < t_i):
                        return
                    last_upd[0], last_upd[1] = now, pct
                    dt = max(0.25, now - start_mono[0])
                    delta_b = max(0, d_i - start_bytes[0])
                    bps = delta_b / dt if delta_b > 0 else 0.0
                    eta_s = int(round((t_i - d_i) / bps)) if (t_i > d_i and bps > 1024) else None
                    eta_str = _fmt_eta(eta_s) if eta_s is not None else ""
                    rate_str = f"{bps / (1 << 20):.1f} MB/s" if bps >= (100 << 10) else ""
                    extra = " · ".join(x for x in (rate_str, eta_str) if x)
                    if t_i:
                        msg = f"Downloading {safe_name} ({_fmt_bytes(d_i)} / {_fmt_bytes(t_i)}{(' · ' + extra) if extra else ''})"
                    else:
                        msg = f"Downloading {safe_name} ({_fmt_bytes(d_i)}{(' · ' + rate_str) if rate_str else ''})"
                    with _LOCK:
                        _STATE.update(
                            progress=pct,
                            downloaded=d_i,
                            total=t_i,
                            speed_bps=int(bps),
                            eta_seconds=eta_s,
                            eta_text=eta_str,
                            message=msg,
                        )

                net.download(
                    resolved["url"],
                    part,
                    resume=True,
                    progress=_on_prog,
                    sha256=resolved.get("sha256"),
                    headers=resolved.get("headers") or None,
                )
                os.replace(part, dest_path)
                _LOG.info("Downloaded ComfyUI model %s -> %s", safe_name, dest_path)
                with _LOCK:
                    _STATE.update(
                        state="done",
                        progress=100,
                        message=f"Saved {safe_name} to models/{folder_name}/",
                        path=str(dest_path),
                        error=None,
                    )
            except Exception as exc:  # noqa: BLE001
                _LOG.exception("ComfyUI model pull failed for %s", source)
                with _LOCK:
                    _STATE.update(
                        state="error",
                        progress=0,
                        message=f"Pull failed: {exc}",
                        path=None,
                        error=str(exc),
                    )

        _THREAD = threading.Thread(target=_worker, name="minillama-media-puller", daemon=True)
        _THREAD.start()
        return dict(_STATE)
