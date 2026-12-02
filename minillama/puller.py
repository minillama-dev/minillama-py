"""Background Hugging Face GGUF model puller for the MiniLlama dashboard.

Wraps minillama.models.pull() with a thread-safe progress tracker so the web
dashboard can trigger downloads (`user/repo:Q4_K_M`) and poll live status.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from . import models

_LOG = logging.getLogger("minillama.puller")

_LOCK = threading.Lock()
_THREAD: Optional[threading.Thread] = None
_STATE: dict[str, Any] = {
    "state": "idle",
    "spec": None,
    "progress": 0,
    "downloaded": 0,
    "total": 0,
    "message": "",
    "model": None,
    "error": None,
}


def _fmt_bytes(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.0f} KB"
    return f"{n} B"


def _snapshot() -> dict[str, Any]:
    out = dict(_STATE)
    if isinstance(out.get("model"), dict):
        out["model"] = dict(out["model"])
    return out


def pull_status() -> dict[str, Any]:
    """Return a thread-safe snapshot of the current model pull job."""
    with _LOCK:
        return _snapshot()


def reset() -> None:
    """Reset puller state to idle (used by tests)."""
    global _THREAD
    with _LOCK:
        _THREAD = None
        _STATE.clear()
        _STATE.update(
            state="idle",
            spec=None,
            progress=0,
            downloaded=0,
            total=0,
            message="",
            model=None,
            error=None,
        )


def wait_pull(timeout: float = 30.0) -> dict[str, Any]:
    """Wait for any running pull thread to finish and return pull_status()."""
    t = _THREAD
    if t is not None and t.is_alive():
        t.join(timeout=timeout)
    return pull_status()


def start_pull(spec: str, *, mmproj: bool = True) -> dict[str, Any]:
    """Start pulling a Hugging Face GGUF model in a background thread.

    *spec* is validated synchronously (e.g. 'user/repo:Q4_K_M' or 'hf.co/user/repo:Q4_K_M');
    invalid specs raise ValueError immediately. If a pull is already running,
    returns the current running pull_status() without starting a second job.
    """
    global _THREAD
    cleaned = str(spec or "").strip()
    if not cleaned:
        raise ValueError("model spec must not be empty")
    # Validate syntax upfront so callers get immediate 400-style errors on bad specs.
    models.parse_repo_spec(cleaned)

    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return _snapshot()

        _STATE.update(
            state="running",
            spec=cleaned,
            progress=0,
            downloaded=0,
            total=0,
            message=f"Resolving {cleaned}...",
            model=None,
            error=None,
        )

        def _worker() -> None:
            _LOG.info("Starting model pull: %s (mmproj=%s)", cleaned, mmproj)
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
                def _on_progress(done: int, total: Optional[int] = None) -> None:
                    done_i = max(0, int(done or 0))
                    total_i = max(0, int(total or 0))
                    pct = int(done_i * 100 / total_i) if total_i > 0 else 0
                    pct = min(99, max(0, pct))
                    now = time.monotonic()
                    if start_mono[0] == 0.0:
                        start_mono[0] = now
                        start_bytes[0] = done_i
                    if now - last_upd[0] < 0.15 and pct == last_upd[1] and (not total_i or done_i < total_i):
                        return
                    last_upd[0], last_upd[1] = now, pct
                    dt = max(0.25, now - start_mono[0])
                    delta_b = max(0, done_i - start_bytes[0])
                    bps = delta_b / dt if delta_b > 0 else 0.0
                    eta_s = int(round((total_i - done_i) / bps)) if (total_i > done_i and bps > 1024) else None
                    eta_str = _fmt_eta(eta_s) if eta_s is not None else ""
                    rate_str = f"{bps / (1 << 20):.1f} MB/s" if bps >= (100 << 10) else ""
                    extra = " · ".join(x for x in (rate_str, eta_str) if x)
                    if total_i > 0:
                        msg = f"Downloading {cleaned} ({_fmt_bytes(done_i)} / {_fmt_bytes(total_i)}{(' · ' + extra) if extra else ''})"
                    else:
                        msg = f"Downloading {cleaned} ({_fmt_bytes(done_i)}{(' · ' + rate_str) if rate_str else ''})"
                    with _LOCK:
                        _STATE.update(
                            progress=pct,
                            downloaded=done_i,
                            total=total_i,
                            speed_bps=int(bps),
                            eta_seconds=eta_s,
                            eta_text=eta_str,
                            message=msg,
                        )

                info = models.pull(cleaned, progress=_on_progress, mmproj=mmproj)
                if hasattr(info, "to_dict"):
                    model_dict = info.to_dict()
                elif isinstance(info, dict):
                    model_dict = dict(info)
                else:
                    model_dict = {"name": str(info)}
                model_name = model_dict.get("name") or cleaned
                _LOG.info("Finished model pull: %s -> %s", cleaned, model_name)
                with _LOCK:
                    _STATE.update(
                        state="done",
                        progress=100,
                        message=f"Downloaded {model_name}",
                        model=model_dict,
                        error=None,
                    )
            except Exception as exc:  # noqa: BLE001
                _LOG.exception("Model pull failed for %s", cleaned)
                with _LOCK:
                    _STATE.update(
                        state="error",
                        progress=0,
                        message=f"Pull failed: {exc}",
                        model=None,
                        error=str(exc),
                    )

        _THREAD = threading.Thread(target=_worker, name="minillama-model-puller", daemon=True)
        _THREAD.start()
        return _snapshot()
