"""Image, video, and music generation + persistent media gallery API for MiniLlama.

Talks to comfy.py for ComfyUI workflows and outputs. The unload-first switch
lives in server.unload_for_load().
"""
from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

DEFAULT_VIDEO_MODEL = "wan2.2_ti2v_5B_fp16"  # Wan 2.2 TI2V 5B
MAX_UPLOAD = 25 * 1024 * 1024
MAX_AUDIO_UPLOAD = 50 * 1024 * 1024
AUDIO_UPLOAD_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a", ".webm")
GALLERY_EXTS: dict[str, str] = {
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".mp4": "video",
    ".webm": "video",
    ".mkv": "video",
    ".mp3": "music",
    ".flac": "music",
    ".wav": "music",
    ".ogg": "music",
    ".opus": "music",
}
VIDEO_720P = (1280, 704)  # Wan 5B native
_JOBS: dict[str, dict[str, Any]] = {}
_BATCHES: dict[str, dict[str, Any]] = {}
_JOB_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()  # one generation at a time


def _comfy():
    from . import comfy
    return comfy


def comfy_available() -> dict[str, Any]:
    try:
        comfy = _comfy()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "installed": False, "running": False, "error": str(exc)}
    installed = bool(getattr(comfy, "installed", lambda: False)())
    running = False
    try:
        running = bool(getattr(comfy, "running", lambda: False)())
    except Exception:  # noqa: BLE001
        running = False
    return {"ok": True, "installed": installed, "running": running, "error": None}


def list_models(kind: Optional[str] = None) -> list[dict[str, Any]]:
    try:
        comfy = _comfy()
    except Exception:  # noqa: BLE001
        return []
    fn = getattr(comfy, "list_models", None)
    if not callable(fn):
        return []
    rows = list(fn() or [])
    if kind:
        kind = str(kind).lower()
        rows = [m for m in rows if str(m.get("kind") or "").lower() == kind]
    return rows


def default_video_model() -> Optional[str]:
    models = list_models("video")
    for needle in (DEFAULT_VIDEO_MODEL, "ti2v", "wan2.2", "wan"):
        for m in models:
            blob = " ".join(str(m.get(k) or "") for k in ("name", "file", "path")).lower()
            if needle.lower() in blob:
                return m.get("name")
    return models[0]["name"] if models else DEFAULT_VIDEO_MODEL


def default_image_model() -> Optional[str]:
    models = list_models("image")
    for family in ("sdxl", "sd15", "flux", "sd3"):
        for m in models:
            if str(m.get("family") or "").lower() == family:
                return m.get("name")
    return models[0]["name"] if models else None


def default_music_model() -> Optional[str]:
    models = list_models("music")
    for needle in ("yue2", "ace", "music"):
        for m in models:
            blob = " ".join(str(m.get(k) or "") for k in ("name", "file", "family")).lower()
            if needle in blob:
                return m.get("name")
    return models[0]["name"] if models else None


def _jobs_dir() -> Path:
    from . import config
    path = config.data_dir() / "media_jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path



def uploads_dir() -> Path:
    from . import config
    path = config.data_dir() / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


class UnsupportedImage(ValueError):
    """Not a PNG, JPEG, or WebP image. The server maps this to HTTP 415."""
    http_status = 415


class UnsupportedAudio(ValueError):
    """Not a supported audio upload format. The server maps this to HTTP 415."""
    http_status = 415


def sniff_image_type(data: bytes) -> str | None:
    """Return .png, .jpg, or .webp from magic bytes. Extension is ignored."""
    if not data or len(data) < 12:
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


def sniff_audio_type(data: bytes, filename: str = "") -> str | None:
    """Return canonical audio extension from magic bytes (disambiguating .ogg/.opus)."""
    if not data or len(data) < 12:
        return None
    if data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ".wav"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"OggS":
        ext_hint = Path(str(filename).replace("\\", "/")).suffix.lower()
        if ext_hint == ".opus" or b"OpusHead" in data[:64]:
            return ".opus"
        return ".ogg"
    if data[4:8] == b"ftyp":
        return ".m4a"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    return None


def _sniff_ext(filename: str, data: bytes) -> str:
    ext = sniff_image_type(data)
    if not ext:
        raise UnsupportedImage("only PNG, JPEG, and WebP images are accepted")
    return ext


def _safe_basename(filename: str) -> str:
    return Path(str(filename or "").replace("\\", "/")).name


def save_upload_bytes(data: bytes, filename: str = "upload.png") -> dict[str, Any]:
    if len(data) > MAX_UPLOAD:
        raise ValueError("image is larger than 25 MB")
    if len(data) < 24:
        raise ValueError("image is empty")
    uid = uuid.uuid4().hex[:16]
    ext = _sniff_ext(filename, data)
    dest = uploads_dir() / f"{uid}{ext}"
    dest.write_bytes(data)
    return {
        "id": uid,
        "name": dest.name,
        "path": str(dest),
        "url": f"/api/media/uploads/{uid}",
        "bytes": len(data),
        "filename": _safe_basename(filename) or dest.name,
    }


def save_audio_upload_bytes(data: bytes, filename: str = "upload.mp3") -> dict[str, Any]:
    """Validate and save an uploaded audio file (max 50 MB) under uploads_dir()."""
    if len(data) > MAX_AUDIO_UPLOAD:
        raise ValueError("audio is larger than 50 MB")
    if len(data) < 12:
        raise ValueError("audio is empty")
    ext = sniff_audio_type(data, filename)
    if not ext or ext not in AUDIO_UPLOAD_EXTS:
        raise UnsupportedAudio("only MP3, WAV, FLAC, OGG, OPUS, M4A, and WebM audio files are accepted")
    uid = uuid.uuid4().hex[:16]
    dest = uploads_dir() / f"{uid}{ext}"
    dest.write_bytes(data)
    return {
        "id": uid,
        "name": dest.name,
        "path": str(dest),
        "url": f"/api/media/uploads/{uid}",
        "bytes": len(data),
        "filename": _safe_basename(filename) or dest.name,
        "kind": "audio",
    }


def get_upload(uid: str) -> Path:
    token = "".join(ch for ch in str(uid) if ch.isalnum())
    if not token or token != str(uid):
        raise KeyError("unknown upload")
    matches = list(uploads_dir().glob(token + ".*"))
    if not matches:
        raise KeyError("unknown upload")
    return matches[0]


def public_upload(uid: str) -> dict[str, Any]:
    path = get_upload(uid)
    return {
        "id": uid,
        "name": path.name,
        "path": str(path),
        "url": f"/api/media/uploads/{uid}",
        "bytes": path.stat().st_size,
    }




def _model_family(model: Optional[str] = None, kind: str = "video") -> Optional[str]:
    rows = list_models(kind)
    want = (model or (default_video_model() if kind == "video" else default_image_model()) or "").lower()
    for m in rows:
        if str(m.get("name") or "").lower() == want:
            fam = str(m.get("family") or "").strip()
            return fam or None
    if rows:
        fam = str(rows[0].get("family") or "").strip()
        return fam or None
    return None


def list_video_loras(family: Optional[str] = None, model: Optional[str] = None) -> list[dict[str, Any]]:
    """LoRAs for a video model family, from comfy.loras(family). Defaults pre-marked."""
    try:
        comfy = _comfy()
    except Exception:  # noqa: BLE001
        return []
    fn = getattr(comfy, "loras", None)
    if not callable(fn):
        return []
    fam = family or _model_family(model, "video")
    try:
        names = list(fn(fam) if fam else (fn() or []))
    except Exception:  # noqa: BLE001
        return []
    defaults = set(default_video_loras(family=fam, model=model))
    return [{"name": n, "file": n, "default": n in defaults} for n in names]


def default_video_loras(family: Optional[str] = None, model: Optional[str] = None) -> list[str]:
    """Configured default LoRAs for a video model family from comfy.default_loras(family)."""
    try:
        comfy = _comfy()
    except Exception:  # noqa: BLE001
        return []
    fn = getattr(comfy, "default_loras", None)
    if not callable(fn):
        return []
    fam = family or _model_family(model, "video")
    if not fam:
        return []
    try:
        return list(fn(fam) or [])
    except Exception:  # noqa: BLE001
        return []


def default_image_loras(family: Optional[str] = None, model: Optional[str] = None) -> list[str]:
    """Configured default LoRAs for an image model family from comfy.default_loras(family)."""
    try:
        comfy = _comfy()
    except Exception:  # noqa: BLE001
        return []
    fn = getattr(comfy, "default_loras", None)
    if not callable(fn):
        return []
    fam = family or _model_family(model, "image") or "image"
    try:
        return list(fn(fam) or [])
    except Exception:  # noqa: BLE001
        return []


def list_image_loras(family: Optional[str] = None, model: Optional[str] = None) -> list[dict[str, Any]]:
    """Image LoRAs from comfy.loras(family), with configured defaults marked."""
    try:
        comfy = _comfy()
    except Exception:  # noqa: BLE001
        return []
    fn = getattr(comfy, "loras", None)
    if not callable(fn):
        return []
    fam = family or _model_family(model, "image") or "image"
    try:
        names = list(fn(fam) or [])
    except Exception:  # noqa: BLE001
        return []
    defaults = set(default_image_loras(family=fam, model=model))
    return [{"name": n, "file": n, "default": n in defaults} for n in names]


def video_loras_by_family() -> dict[str, dict[str, Any]]:
    families: list[str] = []
    for m in list_models("video"):
        fam = str(m.get("family") or "").strip()
        if fam and fam not in families:
            families.append(fam)
    if not families:
        fam = _model_family(kind="video")
        if fam:
            families.append(fam)
    out: dict[str, dict[str, Any]] = {}
    for fam in families:
        rows = list_video_loras(family=fam)
        out[fam] = {
            "family": fam,
            "loras": rows,
            "defaults": [row["name"] for row in rows if row.get("default")],
        }
    return out


def _coerce_loras(raw: Any) -> list[Any]:
    if raw is None or raw is False or raw == "":
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.replace(";", ",").split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        out: list[Any] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                name = item.get("name") or item.get("file") or item.get("lora")
                if not name:
                    continue
                if item.get("strength") is not None:
                    out.append((str(name), float(item["strength"])))
                else:
                    out.append(str(name))
            elif isinstance(item, (list, tuple)) and item:
                out.append(item)
        return out
    return []


def _comfy_accepts_loras() -> bool:
    import inspect
    try:
        comfy = _comfy()
        for fn_name in ("generate", "build_workflow"):
            fn = getattr(comfy, fn_name, None)
            if callable(fn) and "loras" in inspect.signature(fn).parameters:
                return True
    except Exception:  # noqa: BLE001
        return False
    return False


def _resolve_loras(kind: str, body: dict[str, Any], params: dict[str, Any], model: Optional[str] = None) -> tuple[Any, Optional[str]]:
    """loras=None uses comfy defaults; loras=() means none. Skip with a warning if unsupported."""
    specified = "loras" in body or "loras" in params
    if not _comfy_accepts_loras():
        wanted = False
        if specified:
            wanted = bool(_coerce_loras(body["loras"] if "loras" in body else params.get("loras")))
        elif kind == "video":
            wanted = bool(default_video_loras(model=model))
        if wanted:
            return (), (
                "LoRAs were requested but Dev 2's comfy.generate/build_workflow "
                "does not accept a loras argument yet; skipped."
            )
        return (None if (kind == "video" and not specified) else ()), None
    if specified:
        return tuple(_coerce_loras(body["loras"] if "loras" in body else params.get("loras"))), None
    if kind == "video":
        return None, None
    return (), None


def _resolve_image(body: dict[str, Any], job_id: str) -> Optional[Path]:
    """Turn image_id, source_job, or inline base64 into a local path."""
    image_id = body.get("image_id") or body.get("upload_id")
    if image_id:
        return get_upload(str(image_id))
    source_job = body.get("source_job") or body.get("image_job")
    if source_job is not None:
        idx = int(body.get("source_index") or body.get("image_index") or 0)
        return job_file(str(source_job), idx)
    image = body.get("image")
    if image and not isinstance(image, (bytes, bytearray)):
        return _save_upload(str(image), job_id)
    return None


def _save_audio_upload(audio: Optional[str], job_id: str) -> Optional[Path]:
    if not audio:
        return None
    raw = audio.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid audio data: {exc}") from exc
    if len(data) > MAX_AUDIO_UPLOAD:
        raise ValueError("audio is larger than 50 MB")
    if len(data) < 12:
        raise ValueError("audio is empty")
    suffix = sniff_audio_type(data)
    if not suffix or suffix not in AUDIO_UPLOAD_EXTS:
        raise UnsupportedAudio("only MP3, WAV, FLAC, OGG, OPUS, M4A, and WebM audio files are accepted")
    dest = _jobs_dir() / f"{job_id}_audio{suffix}"
    dest.write_bytes(data)
    return dest


def _resolve_audio(body: dict[str, Any], job_id: str) -> Optional[Path]:
    """Turn audio_id, audio_gallery_id, source_audio_job, or inline base64 into a local path."""
    audio_id = body.get("audio_id") or body.get("reference_audio_id")
    if audio_id:
        return get_upload(str(audio_id))
    gallery_id = body.get("audio_gallery_id")
    if gallery_id:
        return gallery_file(str(gallery_id))
    source_job = body.get("source_audio_job") or body.get("audio_job")
    if source_job is not None:
        idx = int(body.get("source_audio_index") or body.get("audio_index") or 0)
        return job_file(str(source_job), idx)
    audio = body.get("audio")
    if audio and not isinstance(audio, (bytes, bytearray)):
        raw = str(audio).strip()
        if raw.isalnum() and len(raw) <= 32:
            try:
                return get_upload(raw)
            except KeyError:
                pass
        return _save_audio_upload(raw, job_id)
    return None


def _comfy_accepts_kwarg(name: str) -> bool:
    """True if comfy.build_workflow takes *name* (generate's **opts is not enough)."""
    import inspect
    try:
        comfy = _comfy()
        fn = getattr(comfy, "build_workflow", None)
        if not callable(fn):
            return False
        sig = inspect.signature(fn)
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except Exception:  # noqa: BLE001
        return False


def _save_upload(image: Optional[str], job_id: str) -> Optional[Path]:
    if not image:
        return None
    raw = image.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid image data: {exc}") from exc
    if len(data) < 32:
        raise ValueError("image is empty")
    suffix = ".png"
    if data[:3] == b"\xff\xd8\xff":
        suffix = ".jpg"
    elif data[:4] == b"RIFF":
        suffix = ".webp"
    dest = _jobs_dir() / f"{job_id}_input{suffix}"
    dest.write_bytes(data)
    return dest


def get_job(job_id: str) -> Optional[dict[str, Any]]:
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def list_jobs() -> list[dict[str, Any]]:
    with _JOB_LOCK:
        return sorted((dict(j) for j in _JOBS.values()), key=lambda j: j.get("created", 0), reverse=True)


def _fmt_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"~{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"~{mins}m {rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"~{hrs}h {mins:02d}m"


def _compute_eta(started_at: Optional[float], progress: int, status: str) -> tuple[Optional[int], str]:
    if status != "running" or not started_at:
        return None, ""
    pct = int(progress or 0)
    if pct <= 3 or pct >= 100:
        return None, ""
    elapsed = max(0.0, time.time() - float(started_at))
    if elapsed < 1.0:
        return None, ""
    rem = elapsed * (100.0 - pct) / float(pct)
    if rem < 0.5:
        return 1, "~1s"
    return int(round(rem)), _fmt_eta(rem)


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    files = []
    for i, path in enumerate(job.get("files") or []):
        p = Path(path)
        files.append({"index": i, "name": p.name, "url": f"/api/media/jobs/{job['id']}/files/{i}"})
    out = {k: v for k, v in job.items() if k not in ("files_raw",)}
    out["files"] = files
    started = job.get("started_at") or job.get("created")
    elapsed = round(max(0.0, time.time() - float(started)), 1) if started else 0.0
    eta_sec, eta_txt = _compute_eta(job.get("started_at"), int(job.get("progress") or 0), str(job.get("status") or ""))
    out["elapsed_seconds"] = elapsed
    out["eta_seconds"] = eta_sec
    out["eta_text"] = eta_txt
    return out


def job_file(job_id: str, index: int) -> Path:
    job = get_job(job_id)
    if not job:
        raise KeyError("unknown job")
    files = job.get("files") or []
    if index < 0 or index >= len(files):
        raise KeyError("unknown file")
    path = Path(files[index])
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path


def _prepare_job_spec(body: dict[str, Any]) -> dict[str, Any]:
    kind = str(body.get("type") or body.get("kind") or "").strip().lower()
    if kind not in ("image", "video", "music"):
        raise ValueError("type must be image, video, or music")
    prompt = str(body.get("prompt") or body.get("style") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    params = dict(body.get("params") or {})
    if kind == "music":
        for mk in ("lyrics", "planning", "duration", "abc", "temperature", "top_p", "top_k", "repetition_penalty", "audio_format", "bpm"):
            if mk in body and body[mk] not in (None, ""):
                params.setdefault(mk, body[mk])
    for top_k in ("aspect", "sampler", "scheduler", "steps", "cfg", "seed", "width", "height", "denoise", "frames", "fps"):
        if top_k in body and body[top_k] not in (None, ""):
            params.setdefault(top_k, body[top_k])
    if "upscale_to" in body and body["upscale_to"] not in (None, "", 0, "0"):
        params.setdefault("upscale_to", body["upscale_to"])
    model = str(body.get("model") or "").strip()
    if not model:
        if kind == "video":
            model = default_video_model() or ""
        elif kind == "music":
            model = default_music_model() or ""
        else:
            model = default_image_model() or ""
    if not model:
        raise ValueError(f"no {kind} model is available yet")
    image = body.get("image")
    has_image = bool(image or body.get("image_id") or body.get("upload_id") or body.get("source_job") or body.get("image_job"))
    if kind == "video" and str(body.get("mode") or "").lower() in ("i2v", "image-to-video") and not has_image:
        raise ValueError("image-to-video needs an image")
    has_audio = bool(
        body.get("audio") or body.get("audio_id") or body.get("reference_audio_id")
        or body.get("audio_gallery_id") or body.get("source_audio_job") or body.get("audio_job")
    )
    if kind == "music" and str(body.get("mode") or "").lower() in ("cover", "audio-to-music") and not has_audio:
        raise ValueError("music cover needs a reference audio file")
    resolution = str(body.get("resolution") or params.get("resolution") or "").lower().replace("p", "")
    has_custom_video_size = bool(
        params.get("width") or params.get("height")
        or (params.get("aspect") and str(params.get("aspect")).strip().lower() != "auto")
    )
    if kind == "video" and resolution in ("720", "1080"):
        if not has_custom_video_size:
            params.setdefault("width", VIDEO_720P[0])
            params.setdefault("height", VIDEO_720P[1])
        if resolution == "1080":
            params["upscale_to"] = 1080
    loras_arg, lora_warning = _resolve_loras(kind, body, params, model=model)
    last_params = dict(params)
    if "mode" in body and body["mode"] not in (None, ""):
        last_params.setdefault("mode", body["mode"])
    if "resolution" in body and body["resolution"] not in (None, ""):
        last_params.setdefault("resolution", body["resolution"])
    if "loras" in body and isinstance(body["loras"], list):
        last_params["loras"] = list(body["loras"])
    elif loras_arg:
        last_params["loras"] = list(loras_arg)
    return {
        "kind": kind,
        "prompt": prompt,
        "negative": str(body.get("negative") or ""),
        "lyrics": str(params.get("lyrics") or "") if kind == "music" else "",
        "cover": bool(has_audio) if kind == "music" else False,
        "model": model,
        "params": params,
        "last_params": last_params,
        "loras_arg": loras_arg,
        "lora_warning": lora_warning,
        "loras_display": list(default_video_loras(model=model) if loras_arg is None else (loras_arg or [])),
        "body": dict(body),
    }


def _record_last_prompt(spec: dict[str, Any]) -> None:
    try:
        from . import prompts as _prompts
        _prompts.record_last(spec["kind"], {
            "prompt": spec["prompt"],
            "negative": spec["negative"],
            "lyrics": spec["lyrics"],
            "model": spec["model"],
            "params": spec["last_params"],
        })
    except Exception:  # noqa: BLE001
        pass


def _execute_job_spec(spec: dict[str, Any], job_id: str, progress_cb) -> tuple[list[str], Optional[str]]:
    kind = spec["kind"]
    prompt = spec["prompt"]
    model = spec["model"]
    params = spec["params"]
    body = spec["body"]
    loras_arg = spec["loras_arg"]
    warning = spec["lora_warning"] or None

    image_path = _resolve_image(body, job_id)
    if kind == "video" and not image_path and str(body.get("mode") or "").lower() in ("i2v", "image-to-video"):
        raise ValueError("image-to-video needs an image")
    audio_path = _resolve_audio(body, job_id) if kind == "music" else None
    if kind == "music" and not audio_path and str(body.get("mode") or "").lower() in ("cover", "audio-to-music"):
        raise ValueError("music cover needs a reference audio file")

    comfy = _comfy()
    if not getattr(comfy, "installed", lambda: False)():
        raise RuntimeError("ComfyUI is not installed")
    progress_cb(0.08, "Starting ComfyUI" if not comfy_available().get("running") else "Generating")

    opts: dict[str, Any] = {}
    allowed_keys = ("width", "height", "steps", "cfg", "seed", "denoise", "frames", "fps", "aspect", "sampler", "scheduler")
    if kind == "music":
        allowed_keys = (
            "steps", "cfg", "seed", "lyrics", "planning", "duration",
            "abc", "temperature", "top_p", "top_k", "repetition_penalty", "audio_format", "bpm",
            "sampler", "scheduler",
        )
    optional_kwargs = ("aspect", "sampler", "scheduler", "lyrics", "planning", "duration", "abc",
                       "temperature", "top_p", "top_k", "repetition_penalty", "audio_format", "bpm")
    for key in allowed_keys:
        if key in params and params[key] not in (None, "", []):
            if key in optional_kwargs and not _comfy_accepts_kwarg(key):
                continue
            opts[key] = params[key]

    if params.get("upscale_to"):
        up_px = int(params["upscale_to"])
        if kind == "image":
            has_up_fn = getattr(comfy, "has_image_upscaler", None)
            if callable(has_up_fn) and not has_up_fn():
                warning = (
                    (warning + " " if warning else "") +
                    "Image upscale was requested, but neither SeedVR2 nor an upscale model "
                    "in models/upscale_models is installed; generated at base resolution."
                )
            elif _comfy_accepts_kwarg("upscale_to"):
                opts["upscale_to"] = up_px
            else:
                warning = (
                    (warning + " " if warning else "") +
                    "Image upscale was requested, but the active ComfyUI backend does not support upscale_to."
                )
        elif _comfy_accepts_kwarg("upscale_to"):
            opts["upscale_to"] = up_px
        else:
            warning = (
                (warning + " " if warning else "") +
                "1080p (upscaled) was requested; generated at base resolution. "
                "SeedVR2 upscaler is not available."
            )

    gen_kw = dict(
        negative=spec["negative"],
        image=image_path,
        progress=progress_cb,
        prefix="minillama",
        **opts,
    )
    if audio_path is not None:
        if _comfy_accepts_kwarg("audio"):
            gen_kw["audio"] = audio_path
        else:
            warning = (
                (warning + " " if warning else "") +
                "Reference audio was provided, but the active ComfyUI backend does not accept an audio argument."
            )
    if _comfy_accepts_loras():
        gen_kw["loras"] = loras_arg
    files = comfy.generate(model, prompt, **gen_kw)
    if kind == "image":
        try:
            from . import prompts as _prompts
            for fp in (files or []):
                out_p = Path(fp)
                if out_p.is_file() and out_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    existing = _prompts.extract_image_prompt(out_p)
                    if existing.get("source") != "a1111":
                        txt = _prompts.format_a1111_parameters(
                            prompt,
                            spec["negative"],
                            steps=opts.get("steps"),
                            sampler=opts.get("sampler"),
                            scheduler=opts.get("scheduler"),
                            cfg=opts.get("cfg"),
                            seed=opts.get("seed"),
                            width=opts.get("width"),
                            height=opts.get("height"),
                            model=model,
                            denoise=opts.get("denoise"),
                            loras=spec["loras_display"],
                            upscale_to=opts.get("upscale_to"),
                        )
                        _prompts.embed_sd_metadata(out_p, txt)
        except Exception:  # noqa: BLE001
            pass
    return [str(p) for p in (files or [])], warning


def start_job(mgr, body: dict[str, Any]) -> dict[str, Any]:
    spec = _prepare_job_spec(body)
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "type": spec["kind"],
        "model": spec["model"],
        "prompt": spec["prompt"],
        "negative": spec["negative"],
        "lyrics": spec["lyrics"],
        "cover": spec["cover"],
        "params": dict(spec["last_params"]),
        "status": "queued",
        "progress": 0,
        "step": "Queued",
        "error": None,
        "files": [],
        "loras": spec["loras_display"],
        "created": time.time(),
    }
    with _JOB_LOCK:
        _JOBS[job_id] = job
    _record_last_prompt(spec)

    def work():
        from . import server
        with _RUN_LOCK:
            try:
                _update(job_id, status="running", progress=2, step="Unloading other model types", started_at=time.time())
                server.unload_for_load(mgr, incoming=spec["kind"])

                def progress(frac, step="Generating"):
                    pct = max(8, min(95, int(float(frac) * 100)))
                    _update(job_id, progress=pct, step=str(step))

                paths, warning = _execute_job_spec(spec, job_id, progress)
                extra = {"status": "done", "progress": 100, "step": "Done", "files": paths, "finished_at": time.time()}
                if warning:
                    extra["warning"] = warning
                _update(job_id, **extra)
            except Exception as exc:  # noqa: BLE001
                _update(job_id, status="error", step="Failed", error=str(exc), finished_at=time.time())

    threading.Thread(target=work, daemon=True, name=f"media-{job_id}").start()
    return _public_job(get_job(job_id) or job)


def get_batch(batch_id: str) -> Optional[dict[str, Any]]:
    with _JOB_LOCK:
        b = _BATCHES.get(batch_id)
        if not b:
            return None
        out = dict(b)
        out["items"] = [dict(it) for it in b.get("items") or []]
        return out


def _public_batch(batch: dict[str, Any]) -> dict[str, Any]:
    bid = batch["id"]
    pub_items = []
    for i, it in enumerate(batch.get("items") or []):
        files = []
        for j, p in enumerate(it.get("files") or []):
            files.append({"index": j, "name": Path(p).name, "url": f"/api/media/batches/{bid}/items/{i}/files/{j}"})
        item_out = {k: v for k, v in it.items() if k not in ("spec",)}
        item_out["files"] = files
        pub_items.append(item_out)
    out = {k: v for k, v in batch.items() if k != "items"}
    out["items"] = pub_items
    eta_sec, eta_txt = _compute_eta(batch.get("started_at") or batch.get("created"), int(batch.get("progress") or 0), str(batch.get("status") or ""))
    out["eta_seconds"] = eta_sec
    out["eta_text"] = eta_txt
    return out


def batch_file(batch_id: str, item_idx: int, file_idx: int) -> Path:
    batch = get_batch(batch_id)
    if not batch:
        raise KeyError("unknown batch")
    items = batch.get("items") or []
    if item_idx < 0 or item_idx >= len(items):
        raise KeyError("unknown batch item")
    files = items[item_idx].get("files") or []
    if file_idx < 0 or file_idx >= len(files):
        raise KeyError("unknown file")
    path = Path(files[file_idx])
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path


def _update_batch(batch_id: str, **kw) -> None:
    with _JOB_LOCK:
        b = _BATCHES.get(batch_id)
        if b:
            b.update(kw)


def _update_batch_item(batch_id: str, idx: int, **kw) -> None:
    with _JOB_LOCK:
        b = _BATCHES.get(batch_id)
        if b and 0 <= idx < len(b["items"]):
            b["items"][idx].update(kw)


def start_batch(mgr, body: dict[str, Any]) -> dict[str, Any]:
    """Run one or more media generations after explicit user consent, always unloading the LLM first."""
    if not isinstance(body, dict) or body.get("consent") is not True:
        raise ValueError("explicit user consent (consent: true) is required")
    raw_items = body.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("items must be a non-empty list")
    if len(raw_items) > 20:
        raise ValueError("at most 20 items may be queued in a single batch")

    specs = [_prepare_job_spec(it if isinstance(it, dict) else {}) for it in raw_items]
    reload_llm = bool(body.get("reload_llm"))
    prev_model = ""
    if reload_llm:
        info = getattr(mgr, "info", None)
        prev_model = str(getattr(info, "name", None) or body.get("reload_model") or "").strip()

    batch_id = uuid.uuid4().hex[:12]
    batch_items = [
        {
            "index": i,
            "type": sp["kind"],
            "model": sp["model"],
            "prompt": sp["prompt"],
            "negative": sp["negative"],
            "lyrics": sp["lyrics"],
            "params": dict(sp["last_params"]),
            "status": "queued",
            "progress": 0,
            "error": None,
            "warning": None,
            "files": [],
        }
        for i, sp in enumerate(specs)
    ]
    batch = {
        "id": batch_id,
        "status": "queued",
        "progress": 0,
        "step": "Queued",
        "total": len(specs),
        "completed": 0,
        "llm_unloaded": False,
        "reload_llm": reload_llm,
        "prev_model": prev_model,
        "error": None,
        "items": batch_items,
        "created": time.time(),
    }
    with _JOB_LOCK:
        _BATCHES[batch_id] = batch

    def work():
        from . import server
        with _RUN_LOCK:
            ok_count = 0
            try:
                _update_batch(batch_id, status="running", progress=2, step="Unloading LLM to free VRAM")
                if mgr is not None and hasattr(mgr, "unload"):
                    try:
                        mgr.unload()
                    except Exception:  # noqa: BLE001
                        pass
                server.unload_for_load(mgr, incoming=specs[0]["kind"])
                _update_batch(batch_id, llm_unloaded=True)

                total = len(specs)
                for i, sp in enumerate(specs):
                    _record_last_prompt(sp)
                    _update_batch_item(batch_id, i, status="running", progress=5)
                    _update_batch(batch_id, step=f"Item {i + 1}/{total}: Generating {sp['kind']}")

                    def progress(frac, step="Generating", idx=i):
                        ipct = max(5, min(95, int(float(frac) * 100)))
                        bpct = max(5, min(98, int(((idx + float(frac)) / total) * 100)))
                        _update_batch_item(batch_id, idx, progress=ipct)
                        _update_batch(batch_id, progress=bpct, step=f"Item {idx + 1}/{total}: {step}")

                    try:
                        paths, warning = _execute_job_spec(sp, f"{batch_id}_{i}", progress)
                        _update_batch_item(batch_id, i, status="done", progress=100, files=paths, warning=warning)
                        ok_count += 1
                    except Exception as exc:  # noqa: BLE001
                        _update_batch_item(batch_id, i, status="error", progress=100, error=str(exc))
                    _update_batch(batch_id, completed=i + 1, progress=min(99, int(((i + 1) / total) * 100)))

                if reload_llm and prev_model and mgr is not None and hasattr(mgr, "load"):
                    _update_batch(batch_id, step=f"Reloading {prev_model}")
                    try:
                        _comfy().stop()
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        mgr.load(prev_model)
                    except Exception:  # noqa: BLE001
                        pass

                final_status = "done" if ok_count > 0 else "error"
                final_err = None if ok_count > 0 else "All items in the batch failed"
                _update_batch(batch_id, status=final_status, progress=100, step="Done" if ok_count > 0 else "Failed", error=final_err)
            except Exception as exc:  # noqa: BLE001
                _update_batch(batch_id, status="error", step="Failed", error=str(exc))

    threading.Thread(target=work, daemon=True, name=f"batch-{batch_id}").start()
    return _public_batch(get_batch(batch_id) or batch)


def _update(job_id: str, **kw) -> None:
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        if job:
            job.update(kw)


# --------------------------------------------------------------------------- persistent media gallery


def _gallery_roots() -> list[tuple[str, Path]]:
    """Return existing gallery root directories as (root_key, resolved_path)."""
    try:
        comfy = _comfy()
    except Exception:  # noqa: BLE001
        return []
    candidates: list[tuple[str, Path]] = []
    out_fn = getattr(comfy, "output_dir", None)
    if callable(out_fn):
        candidates.append(("outputs", Path(out_fn())))
    home_fn = getattr(comfy, "home", None)
    if callable(home_fn):
        candidates.append(("comfy", Path(home_fn()) / "ComfyUI" / "output"))
    roots: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for key, p in candidates:
        if not p.is_dir():
            continue
        rp = p.resolve()
        norm = str(rp).lower()
        if norm in seen:
            continue
        seen.add(norm)
        roots.append((key, rp))
    return roots


def _encode_gallery_token(root_key: str, rel: str) -> str:
    raw = f"{root_key}:{rel}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_gallery_token(token: str) -> tuple[str, str]:
    if not isinstance(token, str) or not token or len(token) > 1024:
        raise KeyError("unknown gallery file")
    if any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for ch in token):
        raise KeyError("unknown gallery file")
    pad = "=" * (-len(token) % 4)
    try:
        decoded = base64.urlsafe_b64decode((token + pad).encode("ascii")).decode("utf-8")
    except Exception as exc:  # noqa: BLE001
        raise KeyError("unknown gallery file") from exc
    if ":" not in decoded:
        raise KeyError("unknown gallery file")
    root_key, rel = decoded.split(":", 1)
    if not root_key or not rel:
        raise KeyError("unknown gallery file")
    if "\x00" in rel or "\\" in rel or rel.startswith("/") or ":" in rel:
        raise KeyError("unknown gallery file")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise KeyError("unknown gallery file")
    return root_key, rel


def gallery_file(token: str) -> Path:
    """Resolve a gallery token to a verified file path inside an allowed output root."""
    root_key, rel = _decode_gallery_token(token)
    roots = dict(_gallery_roots())
    root_dir = roots.get(root_key)
    if root_dir is None:
        raise KeyError("unknown gallery file")
    candidate = root_dir.joinpath(*rel.split("/"))
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root_dir)
    except (OSError, ValueError) as exc:
        raise KeyError("unknown gallery file") from exc
    if resolved == root_dir or resolved.suffix.lower() not in GALLERY_EXTS:
        raise KeyError("unknown gallery file")
    if not resolved.is_file():
        raise KeyError("unknown gallery file")
    return resolved


def delete_gallery_file(token: str) -> dict[str, Any]:
    """Delete a verified gallery file by token."""
    path = gallery_file(token)
    path.unlink()
    return {"deleted": True, "id": token, "name": path.name}


def list_gallery(kind: Optional[str] = None, limit: int = 60) -> list[dict[str, Any]]:
    """List saved images, videos, and music across ComfyUI output directories, newest first."""
    want_kind = str(kind).strip().lower() if kind else None
    if want_kind == "audio":
        want_kind = "music"
    max_items = max(0, int(limit)) if limit is not None else 60
    items: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for root_key, root_dir in _gallery_roots():
        for f in root_dir.rglob("*"):
            if f.name.startswith("."):
                continue
            ext = f.suffix.lower()
            fkind = GALLERY_EXTS.get(ext)
            if not fkind:
                continue
            if want_kind and fkind != want_kind:
                continue
            try:
                resolved = f.resolve()
                rel_path = resolved.relative_to(root_dir)
            except (OSError, ValueError):
                continue
            if not resolved.is_file():
                continue
            norm = str(resolved).lower()
            if norm in seen_paths:
                continue
            seen_paths.add(norm)
            try:
                st = resolved.stat()
            except OSError:
                continue
            rel = rel_path.as_posix()
            token = _encode_gallery_token(root_key, rel)
            items.append({
                "id": token,
                "name": resolved.name,
                "kind": fkind,
                "rel": rel,
                "root": root_key,
                "size": st.st_size,
                "mtime": st.st_mtime,
                "url": f"/api/media/gallery/{token}",
            })
    items.sort(key=lambda it: (it["mtime"], it["name"]), reverse=True)
    return items[:max_items]


def models_payload(kind: Optional[str] = None) -> dict[str, Any]:
    avail = comfy_available()
    ok = bool(avail.get("ok"))
    comfy = _comfy() if ok else None
    ss_fn = getattr(comfy, "samplers_and_schedulers", None) if ok else None
    try:
        samplers, schedulers = ss_fn() if callable(ss_fn) else ([], [])
    except Exception:  # noqa: BLE001
        samplers, schedulers = [], []
    return {
        **avail,
        "models": list_models(kind),
        "loras": list(getattr(comfy, "loras", lambda: [])()) if ok else [],
        "image_loras": list_image_loras() if ok else [],
        "default_image_loras": default_image_loras() if ok else [],
        "video_loras": list_video_loras() if ok else [],
        "default_video_loras": default_video_loras() if ok else [],
        "video_loras_by_family": video_loras_by_family() if ok else {},
        "default_video_model": default_video_model(),
        "default_image_model": default_image_model(),
        "default_music_model": default_music_model(),
        "samplers": list(samplers),
        "schedulers": list(schedulers),
        "music_cover_available": bool(getattr(comfy, "music_cover_encoder", lambda: None)()) if ok else False,
        "has_image_upscaler": bool(getattr(comfy, "has_image_upscaler", lambda: False)()) if ok else False,
    }
