"""llama-server lifecycle (original model context, automatic GPU/CPU placement) and local proxy.

Proxy endpoints (bound to 127.0.0.1, or 0.0.0.0 when LAN / phone link is on):
  /v1/*                      OpenAI-compatible passthrough (auto-loads the requested model)
  /api/tags|chat|generate|version|ps|show   Ollama-compatible subset
  /minillama/load|unload|stop|ps            control endpoints (need header X-MiniLlama: 1)
  /minillama/engine-question|engine-answer  optional-engine prompt (X-MiniLlama: 1)
  /minillama/tune-question|tune-answer     Strata speed-tune prompt, per model (X-MiniLlama: 1)
  /minillama/boot|stats|notices             boot progress, tok/s peaks, toast log
Loopback HTTP to llama-server uses http.client; nothing here touches the internet.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, quote, urlparse

from . import config, loopgpu, models, mtp, performance, procs

NO_WINDOW = 0x08000000
OLLAMA_COMPAT_VERSION = "0.12.6"
OOM_RE = re.compile(r"out[- ]of[- ]memory|cudaMalloc failed|failed to allocate|unable to allocate|"
                    r"memory allocation failed|not enough memory|ErrorOutOfDeviceMemory|"
                    r"VK_ERROR_OUT_OF_DEVICE_MEMORY|hipErrorOutOfMemory|"
                    r"CL_MEM_OBJECT_ALLOCATION_FAILURE|CUDA error: .*memory", re.I)


_ENGINE_UPDATE_LOCK = threading.Lock()
_ENGINE_UPDATE_THREAD: Optional[threading.Thread] = None
_ENGINE_UPDATE_STATUS = {
    "state": "idle", "tag": None, "progress": 0, "downloaded": 0,
    "total": 0, "error": None, "removed": [], "failed_to_remove": [],
}

_AUTOTUNE_LOCK = threading.Lock()
_AUTOTUNE_THREAD: Optional[threading.Thread] = None
_AUTOTUNE_STATUS: dict = {
    "state": "idle", "current": 0, "total": 4, "message": "Not run yet",
    "results": [], "winner": None, "error": None,
}



_ALT_INSTALL_LOCK = threading.Lock()
_ALT_INSTALL_THREAD: Optional[threading.Thread] = None
_ALT_INSTALL_STATUS = {
    "state": "idle", "engine": None, "model": None,
    "progress": 0, "downloaded": 0, "total": 0, "error": None,
}


def _alt_install_status() -> dict:
    with _ALT_INSTALL_LOCK:
        return dict(_ALT_INSTALL_STATUS)


def _engines_mod():
    """Load engines.py if present. Dev 2 may still be editing it."""
    try:
        from . import engines
        return engines
    except Exception as exc:  # noqa: BLE001
        _log().warning("engines module unavailable: %s", exc)
        return None


def _llamacpp_id(mod=None) -> str:
    if mod is None:
        mod = _engines_mod()
    return (getattr(mod, "LLAMACPP", None) or "llamacpp") if mod else "llamacpp"


def _engine_id_of(eng, default: str = "llamacpp") -> str:
    return getattr(eng, "id", None) or default


def _question_payload(info) -> Optional[dict]:
    """{engine, name, text} or None. Never installs anything."""
    if info is None:
        return None
    mod = _engines_mod()
    if mod is None or not hasattr(mod, "pending_question"):
        return None
    try:
        eng = mod.pending_question(info)
        if eng is None:
            return None
        if hasattr(mod, "question_text"):
            text = mod.question_text(eng, info)
        else:
            text = f"Use {getattr(eng, 'name', eng)} for this model?"
        eid = _engine_id_of(eng)
        return {"engine": eid, "name": getattr(eng, "name", None) or eid, "text": text}
    except Exception as exc:  # noqa: BLE001
        _log().warning("engine question failed: %s", exc)
        return None


def _engine_updates() -> dict:
    """Installed optional engines vs. the latest release in the support cache. No network."""
    mod = _engines_mod()
    if mod is None or not hasattr(mod, "check_updates"):
        return {}
    try:
        data = mod.check_updates()
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        _log().warning("engines.check_updates failed: %s", exc)
        return {}


_TUNE_LOCK = threading.Lock()
_TUNE_THREAD: Optional[threading.Thread] = None
_TUNE_STATUS: dict = {
    "state": "idle", "engine": None, "model": None, "progress": 0,
    "message": None, "error": None, "deferred": False,
}


def _tune_status() -> dict:
    with _TUNE_LOCK:
        return dict(_TUNE_STATUS)


def _set_tune(**kw) -> dict:
    with _TUNE_LOCK:
        _TUNE_STATUS.update(kw)
        return dict(_TUNE_STATUS)


def _strata_id(mod=None) -> str:
    if mod is None:
        mod = _engines_mod()
    return (getattr(mod, "STRATA", None) or "strata") if mod else "strata"


def _strata_tune_pending(info) -> bool:
    """True when the user answered yes and the next Strata start should measure."""
    if info is None:
        return False
    try:
        st = ((config.load() or {}).get("strata_tune") or {}).get(info.name) or {}
        return bool(isinstance(st, dict) and st.get("pending"))
    except Exception:  # noqa: BLE001
        return False


def _tune_question_payload(info=None) -> Optional[dict]:
    """{model, text} (plus engine/name for display) or None. Dev 2: tune_question(info)."""
    mod = _engines_mod()
    fn = getattr(mod, "tune_question", None) if mod is not None else None
    if not callable(fn):
        return None
    candidates = []
    if info is not None:
        candidates.append(info)
    try:
        for item in models.list_models():
            if info is None or item.name != getattr(info, "name", None):
                candidates.append(item)
    except Exception:  # noqa: BLE001
        pass
    for item in candidates:
        try:
            text = fn(item)
        except Exception as exc:  # noqa: BLE001
            _log().warning("tune question failed: %s", exc)
            continue
        if not text:
            continue
        eid = _strata_id(mod)
        name = "Strata"
        try:
            eng = (getattr(mod, "ENGINES", {}) or {}).get(eid)
            if eng is not None:
                name = getattr(eng, "name", None) or eid
        except Exception:  # noqa: BLE001
            pass
        return {"model": item.name, "text": text, "engine": eid, "name": name}
    return None


def _tune_busy(mgr: "Manager") -> bool:
    """A model is loaded, loading, or generating — don't start a GPU-heavy tune now."""
    if mgr is None:
        return False
    if mgr.state in ("loading", "reloading", "unloading"):
        return True
    if getattr(mgr, "busy", False) or int(getattr(mgr, "active", 0) or 0) > 0:
        return True
    return bool(mgr._alive())


def answer_tune(mgr: "Manager", model: str, yes: bool) -> dict:
    """Record the user's tune answer for a model. Yes measures on the next Strata start."""
    mod = _engines_mod()
    if mod is None:
        raise RuntimeError("engines module unavailable")
    info = models.resolve(model)
    ans = getattr(mod, "tune_answer", None)
    if not callable(ans):
        raise RuntimeError("engines.tune_answer is not available")
    ans(info, yes)
    eid = _strata_id(mod)
    if not yes:
        msg = (f"Kept the previous settings for {info.name}. "
               "MiniLlama will ask again after the next Strata update.")
        _set_tune(state="idle", engine=eid, model=info.name, progress=0,
                  message=msg, error=None, deferred=False)
        mgr._say(msg)
        return {"ok": True, "yes": False, "model": info.name, "message": msg, **mgr.ps()}

    # Yes is recorded as pending; Dev 2 measures on the next Strata start.
    # If an eng.tune() ever appears, run it in the background only when idle.
    eng = (getattr(mod, "ENGINES", {}) or {}).get(eid) or getattr(mod, "get", lambda *_: None)(eid)
    tune_fn = getattr(eng, "tune", None) if eng is not None else getattr(mod, "tune", None)
    if callable(tune_fn):
        if _tune_busy(mgr):
            msg = (f"Tuning {info.name} is deferred: a model is loaded or generating. "
                   "It will measure on the next Strata start.")
            _set_tune(state="deferred", engine=eid, model=info.name, progress=0,
                      message=msg, error=None, deferred=True)
            b = _boot()
            if b is not None and hasattr(b, "announce"):
                b.announce(msg, "info")
            else:
                mgr._say(msg)
            return {"ok": True, "yes": True, "deferred": True, "model": info.name,
                    "message": msg, **mgr.ps()}
        return _start_eng_tune(mgr, eng or mod, info, tune_fn)

    msg = (f"Saved. The next Strata start of {info.name} will tune for a few minutes "
           "at full GPU load, then later starts will reuse those settings.")
    _set_tune(state="pending", engine=eid, model=info.name, progress=0,
              message=msg, error=None, deferred=False)
    mgr._say(msg)
    return {"ok": True, "yes": True, "pending_start": True, "model": info.name,
            "message": msg, **mgr.ps()}


def _start_eng_tune(mgr: "Manager", eng, info, tune_fn) -> dict:
    """Background eng.tune() if Dev 2 ever exposes one. Never used unless present."""
    global _TUNE_THREAD
    with _TUNE_LOCK:
        if _TUNE_THREAD and _TUNE_THREAD.is_alive():
            return {"ok": False, "message": "a tune is already running",
                    "engine_tune": dict(_TUNE_STATUS), **mgr.ps()}
        _TUNE_STATUS.update(state="running", engine=getattr(eng, "id", None) or _strata_id(),
                            model=info.name, progress=1, message="Tuning…",
                            error=None, deferred=False)

        def work():
            try:
                def report(done, total=None, *rest):
                    total = total or 0
                    pct = int(done * 100 / total) if total else max(1, int(done or 0))
                    _set_tune(progress=min(99, pct), message="Tuning…")
                tune_fn(info, progress=report) if _takes_info(tune_fn) else tune_fn(progress=report)
                msg = f"Tuning finished for {info.name}."
                _set_tune(state="complete", progress=100, message=msg, error=None)
                b = _boot()
                if b is not None and hasattr(b, "announce"):
                    b.announce(msg, "ok")
                else:
                    mgr._say(msg)
            except TypeError:
                try:
                    tune_fn()
                    msg = f"Tuning finished for {info.name}."
                    _set_tune(state="complete", progress=100, message=msg, error=None)
                    mgr._say(msg)
                except Exception as exc:  # noqa: BLE001
                    _tune_failed(mgr, info, exc)
            except Exception as exc:  # noqa: BLE001
                _tune_failed(mgr, info, exc)

        _TUNE_THREAD = threading.Thread(target=work, name="engine-tune", daemon=True)
        _TUNE_THREAD.start()
        return {"ok": True, "yes": True, "running": True, "model": info.name, **mgr.ps()}


def _takes_info(fn) -> bool:
    try:
        import inspect
        return "info" in inspect.signature(fn).parameters
    except Exception:  # noqa: BLE001
        return False


def _tune_failed(mgr: "Manager", info, exc) -> None:
    msg = f"Tuning failed for {getattr(info, 'name', info)}: {exc}"
    _set_tune(state="error", error=str(exc), message=msg, progress=0)
    b = _boot()
    if b is not None and hasattr(b, "announce"):
        b.announce(msg, "warn")
    else:
        mgr._say(msg)


_SUPPORT_REFRESH_STARTED = False


def _in_tests() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in __import__("sys").modules


def _boot():
    try:
        from . import boot
        return boot
    except Exception:  # noqa: BLE001
        return None


def _set_boot(percent: int, step: str, ready: bool = False) -> None:
    b = _boot()
    if b is not None and hasattr(b, "set_boot"):
        try:
            b.set_boot(percent, step, ready=ready)
        except Exception:  # noqa: BLE001
            pass


def _boot_payload() -> dict:
    b = _boot()
    if b is None:
        return {"percent": 100, "step": "Ready", "ready": True}
    try:
        return b.snapshot()
    except Exception:  # noqa: BLE001
        return {"percent": 100, "step": "Ready", "ready": True}


def _stats_payload(model: Optional[str] = None) -> dict:
    try:
        from . import stats
        peaks = stats.peaks() if hasattr(stats, "peaks") else {}
        current = stats.peak(model) if model and hasattr(stats, "peak") else None
        return {"peaks": peaks, "current": current}
    except Exception as exc:  # noqa: BLE001
        _log().warning("stats payload failed: %s", exc)
        return {"peaks": {}, "current": None}


def _record_reply_stats(mgr: "Manager", timings: dict | None) -> None:
    """Feed one llama.cpp timings block to Dev 2's stats store. Toasts on a new peak."""
    if not timings or mgr is None or not getattr(mgr, "info", None):
        return
    try:
        from . import stats
        gen = prompt = 0.0
        if hasattr(stats, "speeds"):
            gen, prompt, _n = stats.speeds(timings)
            if gen:
                mgr.last_gen_tps = gen
            if prompt:
                mgr.last_prompt_tps = prompt
        new = stats.record(mgr.info.name, timings, engine=getattr(mgr, "engine_id", None) or "llamacpp")
        if new:
            peak = stats.peak(mgr.info.name) if hasattr(stats, "peak") else None
            tps = (peak or {}).get("gen_tps") or gen
            fmt = stats.fmt(tps) if hasattr(stats, "fmt") else f"{tps:.1f} tok/s"
            msg = f"New record for {mgr.info.name}: {fmt}"
            b = _boot()
            if b is not None and hasattr(b, "announce"):
                b.announce(msg, "ok")
            else:
                mgr._say(msg)
    except Exception as exc:  # noqa: BLE001
        _log().warning("stats.record failed: %s", exc)


def _flush_stats() -> None:
    try:
        from . import stats
        if hasattr(stats, "flush"):
            stats.flush()
    except Exception:  # noqa: BLE001
        pass


_LOAD_STAGE = [
    (re.compile(r"llama_model_loader|loading model", re.I), 15, "Reading model metadata"),
    (re.compile(r"load_tensors|loading tensors|offloading", re.I), 40, "Loading tensors"),
    (re.compile(r"offloaded\s+(\d+)/(\d+)", re.I), None, "Offloading layers"),
    (re.compile(r"llama_context|llama_init_from_model", re.I), 75, "Creating context"),
    (re.compile(r"warmup|warming up", re.I), 88, "Warming up"),
    (re.compile(r"listening|all slots are idle|server is listening", re.I), 95, "Waiting for health"),
]
_LOAD_PCT = re.compile(r"(?:progress|loading|load)[^\d%]{0,40}(\d{1,3})\s*%", re.I)


def parse_load_progress(txt: str) -> tuple[int, str]:
    """Best-effort percent + step from llama.cpp (or similar) server logs."""
    pct, step = 8, "Starting engine"
    for rx, p, s in _LOAD_STAGE:
        m = rx.search(txt or "")
        if not m:
            continue
        if p is None and m.lastindex and m.lastindex >= 2:
            a, b = int(m.group(1)), int(m.group(2))
            p = 45 + int(40 * a / b) if b else 45
            s = f"Offloaded {a}/{b} layers"
        if p is not None and p >= pct:
            pct, step = p, s
    for m in _LOAD_PCT.finditer(txt or ""):
        v = int(m.group(1))
        if 0 < v <= 100:
            pct = max(pct, min(99, v))
            step = f"Loading model ({v}%)"
    return pct, step



_RUNTIME_LOCK = threading.Lock()
_RUNTIME: Optional[dict] = None


def _runtime_path() -> Path:
    return Path(config.data_dir()) / "runtime_cache.json"


def _runtime_load() -> dict:
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    data: dict = {}
    try:
        raw = json.loads(_runtime_path().read_text("utf-8"))
        if isinstance(raw, dict):
            data = raw
    except (OSError, ValueError):
        data = {}
    _RUNTIME = data
    return _RUNTIME


def _runtime_save() -> None:
    if _RUNTIME is None:
        return
    try:
        _runtime_path().write_text(json.dumps(_RUNTIME), "utf-8")
    except OSError:
        pass


def exe_identity(exe) -> str:
    """Binary identity (name + size) for caches whose results depend on the engine build."""
    path = Path(exe)
    try:
        return f"{path.name}:{path.stat().st_size}"
    except OSError:
        return str(path)


def invalidate_runtime_cache() -> None:
    """Drop llama.cpp --help, MTP/GPU-sort plans, and autotune result cache."""
    global _RUNTIME
    with _RUNTIME_LOCK:
        _RUNTIME = {}
        _runtime_save()
        try:
            mtp._help_cache.clear()
        except Exception:  # noqa: BLE001
            pass


def notify_engine_changed() -> None:
    """Explicit invalidation after a user-triggered llama.cpp or other-engine install/update."""
    invalidate_runtime_cache()
    try:
        from . import hw
        hw.detect_gpus(fresh=True)
    except Exception as exc:  # noqa: BLE001
        _log().warning("fresh GPU detect after engine change: %s", exc)


def _seed_help_cache(exe) -> Optional[str]:
    if not exe:
        return None
    rid = exe_identity(exe)
    with _RUNTIME_LOCK:
        text = (_runtime_load().get("server_help") or {}).get(rid)
    if text is not None:
        try:
            mtp._help_cache[str(exe)] = text
        except Exception:  # noqa: BLE001
            pass
        return text
    return None


def _store_help(exe, text: str) -> None:
    rid = exe_identity(exe)
    with _RUNTIME_LOCK:
        store = _runtime_load()
        store.setdefault("server_help", {})[rid] = text
        _runtime_save()


def cached_mtp_plan(exe, info):
    """MTP/speculative plan, keyed by model identity + llama.cpp binary + mode."""
    _seed_help_cache(exe)
    try:
        mode = mtp.mode_for(info.name)
    except Exception:  # noqa: BLE001
        mode = "auto"
    mid = models.cache_key(info.path)
    key = f"{mid}|{exe_identity(exe)}|{mode}"
    with _RUNTIME_LOCK:
        hit = (_runtime_load().setdefault("mtp_plans", {})).get(key)
    if isinstance(hit, dict):
        return mtp.Plan(kind=hit.get("kind") or "none", args=list(hit.get("args") or []),
                        note=hit.get("note") or "", draft=hit.get("draft"))
    plan = mtp.plan(exe, info, None)
    try:
        help_text = mtp._help_cache.get(str(exe))
        if help_text:
            _store_help(exe, help_text)
    except Exception:  # noqa: BLE001
        pass
    with _RUNTIME_LOCK:
        store = _runtime_load()
        store.setdefault("mtp_plans", {})[key] = {
            "kind": plan.kind, "args": list(plan.args or []),
            "note": plan.note or "", "draft": plan.draft,
        }
        _runtime_save()
    return plan


def cached_loop_plan(exe, info, cfg):
    """GPU-sort / loop pin plan, keyed by model identity + llama.cpp binary."""
    mid = models.cache_key(info.path)
    key = f"{mid}|{exe_identity(exe)}"
    with _RUNTIME_LOCK:
        hit = (_runtime_load().setdefault("loop_plans", {})).get(key)
    if isinstance(hit, dict):
        return loopgpu.Plan(
            args=list(hit.get("args") or []),
            note=hit.get("note") or "",
            active=bool(hit.get("active")),
            architecture=hit.get("architecture"),
            loops=hit.get("loops"),
            recurrent_layers=hit.get("recurrent_layers"),
            recurrent_mb=hit.get("recurrent_mb"),
            device=hit.get("device"),
            free_mb=hit.get("free_mb"),
            reason=hit.get("reason") or "",
        )
    plan = loopgpu.plan(exe, info, cfg)
    with _RUNTIME_LOCK:
        store = _runtime_load()
        store.setdefault("loop_plans", {})[key] = {
            "args": list(plan.args or []),
            "note": plan.note or "",
            "active": bool(plan.active),
            "architecture": plan.architecture,
            "loops": plan.loops,
            "recurrent_layers": plan.recurrent_layers,
            "recurrent_mb": plan.recurrent_mb,
            "device": plan.device,
            "free_mb": plan.free_mb,
            "reason": plan.reason or "",
        }
        _runtime_save()
    return plan


def cache_autotune_result(info, exe, payload: dict) -> None:
    mid = models.cache_key(info.path) if info is not None else "_"
    key = f"{mid}|{exe_identity(exe) if exe else 'none'}"
    with _RUNTIME_LOCK:
        store = _runtime_load()
        store.setdefault("autotune", {})[key] = payload
        _runtime_save()


def _warm_runtime_after_ready() -> None:
    """Prefetch llama.cpp --help after Ready so the first load does not wait on it."""
    def work():
        try:
            exe = _engine_exe()
            if not exe:
                return
            if _seed_help_cache(exe):
                _log().info("llama.cpp --help restored from runtime cache")
                return
            t0 = time.perf_counter()
            text = mtp.server_help(exe)
            _store_help(exe, text or "")
            _log().info("llama.cpp --help warmed in %.3fs (after Ready)", time.perf_counter() - t0)
        except Exception as exc:  # noqa: BLE001
            _log().warning("runtime help warm skipped: %s", exc)
    threading.Thread(target=work, name="runtime-help-warm", daemon=True).start()


def _refresh_support_local() -> None:
    """No-argument refresh_support(): local cache only, no network. After Ready."""
    def work():
        try:
            mod = _engines_mod()
            if mod is None or not hasattr(mod, "refresh_support"):
                return
            report = mod.refresh_support()
            _log().info("engine support refresh (local): %s", report)
        except Exception as exc:  # noqa: BLE001
            _log().warning("engine support local refresh skipped: %s", exc)
    threading.Thread(target=work, name="engine-support-local", daemon=True).start()


def _schedule_online_engine_check(delay: float = 5.0) -> None:
    """Online update check off the Ready path, a few seconds after Ready."""
    def work():
        try:
            time.sleep(max(0.0, delay))
            b = _boot()
            if b is not None and hasattr(b, "shutting_down") and b.shutting_down():
                return
            mod = _engines_mod()
            if mod is None or not hasattr(mod, "refresh_support"):
                return
            report = mod.refresh_support(online=True)
            _log().info("engine support online check: %s", report)
            updates = _engine_updates()
            due = [k for k, v in updates.items() if isinstance(v, dict) and v.get("update_available")]
            if due:
                _log().info(
                    "engine updates available: %s — run `minillama engine update <id>` (never auto-updated)",
                    ", ".join(due),
                )
                if b is not None and hasattr(b, "announce"):
                    b.announce(
                        "Engine update available: " + ", ".join(due) + ". Run `minillama engine update <id>`.",
                        "info",
                    )
        except Exception as exc:  # noqa: BLE001
            _log().warning("engine support online check skipped: %s", exc)
    threading.Thread(target=work, name="engine-support-online", daemon=True).start()


def _schedule_support_refresh() -> None:
    """Boot path: list models from cache and mark Ready. Local/online engine checks start after Ready."""
    global _SUPPORT_REFRESH_STARTED
    if _SUPPORT_REFRESH_STARTED:
        return
    if _in_tests():
        _set_boot(100, "Ready", ready=True)
        return
    _SUPPORT_REFRESH_STARTED = True
    _set_boot(12, "Starting server")

    def work():
        t_boot = time.perf_counter()
        try:
            _set_boot(28, "Reading models")
            t0 = time.perf_counter()
            try:
                models.list_models()
            except Exception as exc:  # noqa: BLE001
                _log().warning("boot model list: %s", exc)
            dt = time.perf_counter() - t0
            _log().info("boot step 'Reading models': %.3fs", dt)
            b = _boot()
            if b is not None and hasattr(b, "record_timing"):
                try:
                    b.record_timing("Reading models", dt)
                except Exception:  # noqa: BLE001
                    pass
            # Engine support: local refresh_support() and the online update
            # check both start after Ready, so they never delay it.
            ready_dt = time.perf_counter() - t_boot
            _set_boot(100, "Ready", ready=True)
            _log().info("boot ready in %.3fs (cache only; no engine/GPU rescan)", ready_dt)
            if b is not None and hasattr(b, "record_timing"):
                try:
                    b.record_timing("Ready", ready_dt)
                except Exception:  # noqa: BLE001
                    pass
            if b is not None and hasattr(b, "append_notice"):
                b.append_notice("MiniLlama is ready")
            _warm_runtime_after_ready()
            _refresh_support_local()
            _schedule_online_engine_check(5.0)
        except Exception as exc:  # noqa: BLE001
            _log().warning("boot work skipped: %s", exc)
            _set_boot(100, "Ready", ready=True)

    threading.Thread(target=work, name="engine-support-refresh", daemon=True).start()


def _autotune_status() -> dict:
    with _AUTOTUNE_LOCK:
        return dict(_AUTOTUNE_STATUS)


def _start_autotune(manager: "Manager") -> dict:
    """Benchmark real target workloads across safe runtime configurations.

    Keeps the loaded model and exact context fixed. The manager request gate is
    held across restarts and measurements so user traffic cannot overlap.
    """
    global _AUTOTUNE_THREAD
    with _AUTOTUNE_LOCK:
        if _AUTOTUNE_STATUS.get("state") in ("starting", "running"):
            return dict(_AUTOTUNE_STATUS)
        _AUTOTUNE_STATUS.update(state="starting", current=0, total=4,
                                message="Waiting for current requests to finish",
                                results=[], winner=None, error=None)

        def work():
            original: dict = {}
            info = None
            ctx = 0
            locked = False
            try:
                manager._begin("autotuning")
                locked = True
                if not manager._alive() or not manager.info:
                    raise NoModel("load a model before running Auto-Tune")
                info, ctx = manager.info, int(manager.ctx)
                original = config.load()
                candidates = [
                    {"performance_profile": "turbo", "speculation_mode": "auto"},
                    {"performance_profile": "turbo", "speculation_mode": "off"},
                    {"performance_profile": "turbo", "speculation_mode": "ngram-cache"},
                    {"performance_profile": "balanced", "speculation_mode": "auto"},
                ]
                scores: list[dict] = []
                with _AUTOTUNE_LOCK:
                    _AUTOTUNE_STATUS.update(state="running", message="Testing runtime combinations")
                for index, settings in enumerate(candidates, 1):
                    label = f"{settings['performance_profile']} / {settings['speculation_mode']}"
                    with _AUTOTUNE_LOCK:
                        _AUTOTUNE_STATUS.update(current=index, message=f"Loading {label}")
                    config.update(**settings)
                    manager._stop_proc()
                    try:
                        manager._start(info, ctx)
                        active_profile = manager.performance_profile
                        active_spec = manager.plan.note if manager.plan else "none"
                        samples: dict[str, float | None] = {}
                        for workload in ("general", "code"):
                            sample = performance.benchmark(manager.port or internal_port(), info.name,
                                                           active_profile, 96, workload)
                            samples[workload] = sample.get("generation_tps")
                        vals = [float(v) for v in samples.values() if v is not None and float(v) > 0]
                        score = sum(vals) / len(vals) if vals else None
                        result = {**settings, "actual_profile": active_profile,
                                  "speculative": active_spec, "general_tps": samples["general"],
                                  "code_tps": samples["code"],
                                  "score_tps": round(score, 2) if score is not None else None}
                        scores.append(result)
                    except Exception as exc:  # noqa: BLE001 - a bad candidate must not abort the whole search
                        result = {**settings, "score_tps": None, "error": str(exc)[:400]}
                        scores.append(result)
                    with _AUTOTUNE_LOCK:
                        _AUTOTUNE_STATUS.update(results=list(scores), message=f"Finished {label}")

                successful = [r for r in scores if r.get("score_tps") is not None]
                if not successful:
                    raise LoadError("Auto-Tune could not measure a working configuration")
                winner = max(successful, key=lambda item: float(item["score_tps"]))
                winner_settings = {k: winner[k] for k in ("performance_profile", "speculation_mode")}
                config.update(**winner_settings)
                manager._stop_proc()
                manager._start(info, ctx)
                with _AUTOTUNE_LOCK:
                    _AUTOTUNE_STATUS.update(state="complete", current=4,
                                            message="Fastest measured configuration restored and active",
                                            winner=winner, results=list(scores), error=None)
                try:
                    cache_autotune_result(info, _engine_exe(), {
                        "winner": winner, "results": list(scores),
                    })
                except Exception:  # noqa: BLE001
                    pass
            except Exception as exc:  # noqa: BLE001
                # Restore the original settings and model when a tune run is interrupted.
                if original:
                    config.update(performance_profile=original.get("performance_profile", "turbo"),
                                  speculation_mode=original.get("speculation_mode", "auto"))
                if original and info is not None:
                    try:
                        manager._stop_proc()
                        manager._start(info, ctx)
                    except Exception as restore_exc:  # noqa: BLE001
                        _log().exception("failed to restore model after Auto-Tune")
                        exc = RuntimeError(f"{exc}; restore also failed: {restore_exc}")
                with _AUTOTUNE_LOCK:
                    _AUTOTUNE_STATUS.update(state="error", error=str(exc), message="Auto-Tune failed")
            finally:
                if locked:
                    manager._end()

        _AUTOTUNE_THREAD = threading.Thread(target=work, name="minillama-autotune", daemon=True)
        _AUTOTUNE_THREAD.start()
        return dict(_AUTOTUNE_STATUS)


def _engine_update_status() -> dict:
    with _ENGINE_UPDATE_LOCK:
        return dict(_ENGINE_UPDATE_STATUS)


def _start_engine_update() -> dict:
    """Install the latest llama.cpp build in the background and retain only two versions."""
    global _ENGINE_UPDATE_THREAD
    with _ENGINE_UPDATE_LOCK:
        if _ENGINE_UPDATE_THREAD and _ENGINE_UPDATE_THREAD.is_alive():
            return dict(_ENGINE_UPDATE_STATUS)
        _ENGINE_UPDATE_STATUS.update(state="checking", tag=None, progress=0, downloaded=0,
                                     total=0, error=None, removed=[], failed_to_remove=[])

        def work():
            from . import engine
            try:
                info = engine.check_update()
                tag = info["latest"]
                with _ENGINE_UPDATE_LOCK:
                    _ENGINE_UPDATE_STATUS.update(tag=tag, state="up_to_date" if not info["update_available"] else "downloading",
                                                 progress=100 if not info["update_available"] else 0)
                if info["update_available"]:
                    def report(done, total=None):
                        with _ENGINE_UPDATE_LOCK:
                            pct = int((done / total) * 100) if total else 0
                            _ENGINE_UPDATE_STATUS.update(downloaded=int(done), total=int(total or 0), progress=min(99, pct))
                    engine.install(tag, progress=report)
                    notify_engine_changed()
                cleanup = engine.prune_versions(keep=2)
                with _ENGINE_UPDATE_LOCK:
                    _ENGINE_UPDATE_STATUS.update(state="ready" if info["update_available"] else "up_to_date",
                                                 progress=100, removed=cleanup["removed"],
                                                 failed_to_remove=cleanup["failed"], error=None)
            except Exception as exc:  # noqa: BLE001
                _log().exception("llama.cpp update failed")
                with _ENGINE_UPDATE_LOCK:
                    _ENGINE_UPDATE_STATUS.update(state="error", error=str(exc), progress=0)

        _ENGINE_UPDATE_THREAD = threading.Thread(target=work, name="llama-engine-update", daemon=True)
        _ENGINE_UPDATE_THREAD.start()
        return dict(_ENGINE_UPDATE_STATUS)


def _log() -> logging.Logger:
    try:
        from . import logs
        return logs.get_logger("server")
    except Exception:  # noqa: BLE001
        return logging.getLogger("minillama.server")


class EngineMissing(RuntimeError):
    pass


class LoadError(RuntimeError):
    def __init__(self, msg, oom=False):
        super().__init__(msg)
        self.oom = oom


class NoModel(RuntimeError):
    pass


def _cfg() -> dict:
    return config.load()


def _cache_type(cfg: dict) -> str:
    return str(cfg.get("cache_type") or cfg.get("kv_cache_type") or "f16")


def _fa(cfg: dict):
    return cfg.get("fa", cfg.get("flash_attention", True))


def _engine_exe():
    """Path of the llama-server.exe to use (highest installed build / pin), or None."""
    from . import engine
    try:
        f = getattr(engine, "server_exe", None)
        return f() if f else engine.current()
    except FileNotFoundError:
        return None


def _onoff(v) -> str:
    return {True: "on", False: "off"}.get(v, str(v))


def internal_port(cfg=None) -> int:
    return int((cfg if cfg is not None else _cfg()).get("internal_port", 11436))


def public_port(cfg=None) -> int:
    return int((cfg if cfg is not None else _cfg()).get("port", 11434))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int, host="127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


# ------------------------------------------------------------- GPU helpers
def gpu_info() -> list[dict]:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,memory.free",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=10, creationflags=NO_WINDOW if os.name == "nt" else 0)
        out = []
        for line in p.stdout.strip().splitlines():
            i, name, used, total, free = [x.strip() for x in line.split(",")]
            out.append({"index": int(i), "name": name, "used_mb": int(used), "total_mb": int(total),
                        "free_mb": int(free)})
        return out
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


# ------------------------------------------------------ context (preserve GGUF metadata)
# The model's GGUF context length is used as-is. VRAM pressure must never silently
# change the context: llama.cpp keeps non-offloaded layers and any non-offloaded
# KV buffers in system RAM.


def _caps_path() -> Path:
    return Path(config.data_dir()) / "ctx_caps.json"


def load_cap(name: str) -> Optional[int]:
    try:
        return int(json.loads(_caps_path().read_text("utf-8")).get(name) or 0) or None
    except (OSError, ValueError, TypeError):
        return None


def save_cap(name: str, ctx: int) -> None:
    try:
        d = json.loads(_caps_path().read_text("utf-8"))
    except (OSError, ValueError):
        d = {}
    d[name] = int(ctx)
    try:
        _caps_path().parent.mkdir(parents=True, exist_ok=True)
        _caps_path().write_text(json.dumps(d, indent=1), "utf-8")
    except OSError:
        pass


def initial_ctx(info: "models.ModelInfo", cfg: Optional[dict] = None) -> int:
    """Return the model's full advertised GGUF context, without rounding or auto-shrinking.

    An explicit user override remains supported through `minillama run --ctx N` or
    `config set ctx N`. If metadata is absent, use the conservative llama.cpp default.
    """
    cfg = cfg or {}
    fixed = cfg.get("ctx")
    if fixed:
        return int(fixed)
    return int(info.max_ctx or 8192)


# ------------------------------------------------------- MoE expert placement
def looped_range(info: "models.ModelInfo", cfg: dict):
    r = cfg.get("moe_looped_layers")
    if r:
        return int(r[0]), int(r[1])
    lp = (info.extra or {}).get("loop") or {}
    if "loop.start" in lp and "loop.end" in lp:
        return int(lp["loop.start"]), int(lp["loop.end"]) - 1
    if "inkling" in info.arch.lower() or "loop" in info.arch.lower():
        return 6, 17  # Inkling loops layers 6-17 three times per token
    return None


def moe_override_args(info: "models.ModelInfo", cfg: dict, frac: float) -> list:
    """Move the experts of the last `frac` of NON-looped layers to CPU (-ot regex)."""
    if not info.is_moe or info.n_layer <= 0 or frac <= 0:
        return []
    lr = looped_range(info, cfg)
    layers = [i for i in range(info.n_layer) if not (lr and lr[0] <= i <= lr[1])]
    k = max(1, int(round(len(layers) * frac)))
    chosen = sorted(layers[-k:])
    return ["-ot", r"blk\.(" + "|".join(str(i) for i in chosen) + r")\.ffn_.*_exps.*=CPU"]


# ------------------------------------------------- GPU-only layout for looped models
def gpu_layout(info: "models.ModelInfo", cfg: dict, gpus: Optional[list] = None) -> list:
    """Compatibility shim: leave all GPU/CPU tensor placement to llama.cpp."""
    return []


# --------------------------------------------------------------- arg builder
def endpoints(port=None) -> list:
    """Where apps should point: (name, base URL, how to use it)."""
    port = port or public_port()
    b = f"http://127.0.0.1:{port}"
    return [
        ("OpenAI API", f"{b}/v1", "base URL for OpenAI-compatible apps (any API key works)"),
        ("Claude / Anthropic API", b, f"ANTHROPIC_BASE_URL for Claude Code; Messages API at {b}/v1/messages"),
        ("Ollama API", b, "for apps that speak Ollama (Open WebUI, etc.)"),
        ("MiniLlama dashboard", f"{b}/", "MiniLlama control room and local chat"),
    ]


def build_args(exe, info: "models.ModelInfo", ctx: int, cfg: dict, extra=(), layout=(),
               profile: Optional[str] = None) -> list:
    """Build llama-server args without changing the requested GGUF context.

    Turbo/Balanced let llama.cpp offload the KV cache to an accelerator. If that
    fails for memory reasons, Manager retries the exact same context with the
    RAM-safe profile (host-resident Q4 KV cache). GPU layer placement remains
    automatic and is never forced to an all-GPU layout.
    """
    selected = profile or performance.selected_profile(cfg)
    # The first launch already calls mtp.plan(), which caches this output. On old
    # builds where --help cannot be read, optional tuning/telemetry flags are omitted.
    _seed_help_cache(exe)
    help_text = mtp.server_help(exe)
    if help_text:
        _store_help(exe, help_text)
    a = [str(exe), "-m", info.path, "--host", "127.0.0.1", "--port", str(internal_port(cfg)),
         "-c", str(int(ctx)), "--split-mode", "layer", "--fit", "on",
         "-fa", _onoff(_fa(cfg)), "-np", str(cfg.get("parallel", 1)), "--alias", info.name]
    if info.mmproj:
        a += ["--mmproj", info.mmproj]
    if cfg.get("webui", True) is False:
        a.append("--no-webui")
    # Keep this known host-op workaround; it has no effect on context or GPU placement.
    if str(info.arch).lower().startswith("inkling") and not cfg.get("op_offload", False):
        a.append("--no-op-offload")
    a += performance.profile_args(cfg, help_text, selected)
    # Load-time only: use mmap and skip llama.cpp's warmup when this build supports them.
    # Context size, KV type, and GPU placement stay unchanged.
    if "--mmap" in help_text and "--mmap" not in a and "--no-mmap" not in a:
        a.append("--mmap")
    if "--no-warmup" in help_text and "--no-warmup" not in a:
        a.append("--no-warmup")
    # Internal model-aware tensor placement (not user extra_args). For Dory,
    # this pins the one shared physical recurrent block to a single GPU.
    a += [str(x) for x in (layout or [])]

    custom = [str(x) for x in (cfg.get("extra_args") or [])] + [str(x) for x in extra]
    # Memory/context/precision flags remain managed by MiniLlama so profiles and
    # automatic OOM fallback cannot be overridden accidentally by legacy args.
    protected = {
        "-c", "--ctx-size", "--context-size",
        "-ngl", "--n-gpu-layers", "--gpu-layers",
        "--fit", "--split-mode", "--tensor-split", "--main-gpu",
        "-ot", "--override-tensor", "--kv-offload", "--no-kv-offload",
        "--cache-prompt", "--no-cache-prompt",
        "--cache-type-k", "--cache-type-v", "-ctk", "-ctv",
    }
    blocked = []
    for arg in custom:
        flag = arg.split("=", 1)[0]
        if flag in protected:
            blocked.append(flag)
    if blocked:
        flags = ", ".join(sorted(set(blocked)))
        raise ValueError(f"MiniLlama reserves context and memory-placement flags ({flags}) so the GGUF context and automatic RAM/VRAM placement stay unchanged")
    a += custom
    return a


def apply_layout(a: list, layout) -> list:
    """Compatibility shim: explicit per-GPU layouts are deliberately disabled."""
    return list(a)


def _child_env() -> dict:
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    return env


# --------------------------------------------- kill-on-close job (Windows)
_job = None


def _assign_to_job(pid: int) -> None:
    """Make llama-server die with the daemon even if the daemon is killed."""
    global _job
    if os.name != "nt":
        return
    try:
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        if _job is None:
            _job = k.CreateJobObjectW(None, None)

            class BASIC(ctypes.Structure):
                _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                            ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                            ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

            class IO(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in "abcdef"]

            class EXT(ctypes.Structure):
                _fields_ = [("Basic", BASIC), ("Io", IO), ("p", ctypes.c_size_t), ("j", ctypes.c_size_t),
                            ("pm", ctypes.c_size_t), ("pk", ctypes.c_size_t)]

            e = EXT()
            e.Basic.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
            k.SetInformationJobObject(_job, 9, ctypes.byref(e), ctypes.sizeof(e))
        h = k.OpenProcess(0x0001 | 0x0100, False, pid)  # TERMINATE | SET_QUOTA
        if h:
            k.AssignProcessToJobObject(_job, h)
            k.CloseHandle(h)
    except Exception:  # noqa: BLE001 - best effort
        pass


# ---------------------------------------------------------------- LlamaProc
class LlamaProc:
    """One llama-server child process."""

    def __init__(self, args: list, port: int, log_path: Optional[Path], track: bool = False):
        self.args, self.port, self.track = args, port, track
        self.keep_log = log_path is not None
        self.log_path = Path(log_path) if log_path else Path(tempfile.mkstemp(prefix="llama-", suffix=".log")[1])
        self.proc: Optional[subprocess.Popen] = None

    def start(self):
        self._fh = open(self.log_path, "ab")
        self.proc = subprocess.Popen(self.args, stdout=self._fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     env=_child_env(), cwd=str(Path(self.args[0]).parent), creationflags=NO_WINDOW if os.name == "nt" else 0)
        _assign_to_job(self.proc.pid)
        if self.track:
            procs.write_pid("llama-server", self.proc.pid)
        return self

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def log_text(self) -> str:
        try:
            return self.log_path.read_text("utf-8", "replace")
        except OSError:
            return ""

    def health(self) -> int:
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
            c.request("GET", "/health")
            return c.getresponse().status
        except (OSError, http.client.HTTPException):
            return 0

    def wait_ready(self, timeout=1500, cancel: Optional[threading.Event] = None, on_progress=None):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not self.alive():
                txt = self.log_text()
                raise LoadError("llama-server exited (code %s): %s" % (self.proc.returncode, _tail(txt)),
                                oom=bool(OOM_RE.search(txt)))
            if self.health() == 200:
                return
            if on_progress is not None:
                try:
                    on_progress(self.log_text())
                except Exception:  # noqa: BLE001
                    pass
            if cancel is not None and cancel.is_set():
                raise LoadError("cancelled")
            time.sleep(0.5)
        raise LoadError("timed out waiting for llama-server")

    def stop(self):
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(10)
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass
        if self.proc is not None and procs.read_pid("llama-server") == self.proc.pid:
            procs.clear_pid("llama-server")
        if not self.keep_log:
            try:
                self.log_path.unlink()
            except OSError:
                pass



class AltProc:
    """A non-llama.cpp engine started through engines.py (Popen or detached)."""

    def __init__(self, eng, port: int, proc: Optional[subprocess.Popen] = None):
        self.eng, self.port, self.proc = eng, port, proc
        self._stopped = False
        self._health_ok = True
        self._health_at = 0.0
        self.log_path = None

    def alive(self) -> bool:
        if self._stopped:
            return False
        if self.proc is not None:
            return self.proc.poll() is None
        now = time.time()
        if now - self._health_at < 2:
            return self._health_ok
        self._health_ok = 200 <= self.health() < 300
        self._health_at = now
        return self._health_ok

    def health(self) -> int:
        path = getattr(self.eng, "health_path", None) or "/v1/models"
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
            c.request("GET", path)
            return c.getresponse().status
        except (OSError, http.client.HTTPException):
            return 0

    def wait_ready(self, timeout=1500, cancel: Optional[threading.Event] = None, on_progress=None):
        t0 = time.time()
        name = getattr(self.eng, "name", None) or "engine"
        while time.time() - t0 < timeout:
            if self.proc is not None and self.proc.poll() is not None:
                raise LoadError(f"{name} exited (code {self.proc.returncode})")
            if 200 <= self.health() < 300:
                self._health_ok, self._health_at = True, time.time()
                return
            if on_progress is not None:
                try:
                    on_progress(self.log_text())
                except Exception:  # noqa: BLE001
                    pass
            if cancel is not None and cancel.is_set():
                raise LoadError("cancelled")
            time.sleep(0.5)
        raise LoadError(f"timed out waiting for {name}")

    def stop(self):
        self._stopped = True
        try:
            stop = getattr(self.eng, "stop", None)
            if callable(stop):
                stop(self.port)
        except Exception as exc:  # noqa: BLE001
            _log().warning("engine stop failed: %s", exc)
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(10)
        self.proc = None

    def log_text(self) -> str:
        return ""


def _tail(txt: str, n=6) -> str:
    lines = [l for l in txt.strip().splitlines() if l.strip()]
    return " | ".join(l.strip()[:200] for l in lines[-n:])


def _parse_log(txt: str) -> dict:
    out = {"fit": []}
    m = re.search(r"n_ctx(?:_seq)?\s*=\s*(\d+)", txt)
    if m:
        out["n_ctx"] = int(m.group(1))
    m = re.search(r"offloaded (\d+)/(\d+) layers", txt)
    if m:
        out["offloaded"] = [int(m.group(1)), int(m.group(2))]
    for l in txt.splitlines():
        if re.search(r"llama_params_fit|override.*(tensor|buffer)|to CPU", l, re.I):
            out["fit"].append(l.strip()[:240])
    out["fit"] = out["fit"][-12:]
    return out


def test_load(info: "models.ModelInfo", exe=None, ctx=512) -> tuple[bool, str]:
    """Start llama-server at ctx 512, send a 1-token request, stop it. Uses a free port."""
    exe = exe or _engine_exe()
    if not exe:
        return False, "no llama.cpp installed"
    cfg = dict(_cfg())
    cfg["internal_port"] = free_port()
    lp = LlamaProc(build_args(exe, info, ctx, cfg), cfg["internal_port"], None)
    try:
        lp.start()
        lp.wait_ready()
        c = http.client.HTTPConnection("127.0.0.1", lp.port, timeout=300)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        return (r.status == 200, "ok" if r.status == 200 else data[:200].decode("utf-8", "replace"))
    except LoadError as e:
        return False, str(e)
    except OSError as e:
        return False, str(e)
    finally:
        lp.stop()


# ------------------------------------------------------------------ Manager

# ------------------------------------------------------------- model-type switch
# One central point: unload every other loaded model type before loading another.
# Dev 2 comfy.py: free() unloads models but keeps ComfyUI up (use before an LLM);
# stop() kills ComfyUI; running() says whether it is up.
_UNLOAD_HOOKS: dict = {}
_HTTP = {"server": None, "mgr": None, "port": None, "on_stop": None, "lock": threading.Lock()}


def public_bind_host() -> str:
    from . import lan
    return lan.public_bind_host()


def attach_http_server(httpd, mgr, port, on_stop) -> None:
    with _HTTP["lock"]:
        _HTTP.update(server=httpd, mgr=mgr, port=port, on_stop=on_stop)


def attach_https_server(httpd, port: int) -> None:
    with _HTTP["lock"]:
        _HTTP["https_server"] = httpd
        _HTTP["https_port"] = int(port)


def shutdown_https_server() -> None:
    with _HTTP["lock"]:
        srv = _HTTP.pop("https_server", None)
    if srv is not None:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:  # noqa: BLE001
            pass


def schedule_rebind() -> None:
    """Shutdown the public HTTP (+ companion HTTPS) servers and bind again (127.0.0.1 or 0.0.0.0).

    Runs on a background thread so the request that toggled LAN mode can finish.
    The engine process and Manager are left as they are.
    """
    def work():
        time.sleep(0.2)
        from . import lan, tls
        host = lan.public_bind_host()
        with _HTTP["lock"]:
            old, mgr, port, on_stop = _HTTP["server"], _HTTP["mgr"], _HTTP["port"], _HTTP["on_stop"]
            old_https, hport = _HTTP.get("https_server"), _HTTP.get("https_port")
            if old is None or mgr is None or port is None:
                return
            for srv in (old, old_https):
                if srv is None:
                    continue
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception as exc:  # noqa: BLE001
                    _log().warning("LAN rebind shutdown: %s", exc)
            new = None
            last = None
            for _ in range(25):
                try:
                    new = make_server(mgr, host, int(port), on_stop=on_stop)
                    break
                except OSError as exc:
                    last = exc
                    time.sleep(0.2)
            if new is None:
                _log().warning("LAN rebind failed: %s", last)
                return
            threading.Thread(target=new.serve_forever, daemon=True, name="proxy").start()
            _HTTP["server"] = new
            _log().info("MiniLlama rebound on %s:%s", host, port)

            if hport and tls.available():
                new_https = None
                try:
                    sctx = tls.ssl_context(lan.lan_ipv4(), lan.mdns_host())
                    for _ in range(25):
                        try:
                            new_https = make_server(mgr, host, int(hport), on_stop=on_stop, ssl_context=sctx)
                            break
                        except OSError:
                            time.sleep(0.2)
                    if new_https is not None:
                        threading.Thread(target=new_https.serve_forever, daemon=True, name="proxy-https").start()
                        _HTTP["https_server"] = new_https
                        _log().info("MiniLlama HTTPS rebound on %s:%s", host, hport)
                except Exception as exc:  # noqa: BLE001
                    _log().warning("HTTPS rebind failed: %s", exc)
    threading.Thread(target=work, daemon=True, name="rebind").start()


def _comfy_port_open() -> bool:
    try:
        from . import comfy
        host = getattr(comfy, "HOST", "127.0.0.1")
        port = int(getattr(comfy, "PORT", 8188))
    except Exception:  # noqa: BLE001
        return False
    try:
        with socket.create_connection((host, port), timeout=0.15):
            return True
    except OSError:
        return False


def _call_comfy_free() -> dict:
    """Unload ComfyUI models, keep the ComfyUI server up. Safe if it is not running."""
    hook = _UNLOAD_HOOKS.get("comfy_free")
    if hook is not None:
        hook()
        return {"ok": True, "hook": "comfy.free"}
    if _in_tests():
        return {"ok": True, "hook": "comfy.free", "skipped": "tests"}
    try:
        from . import comfy
    except Exception as exc:  # noqa: BLE001
        return {"ok": True, "hook": "comfy.free", "skipped": f"import:{exc}"}
    if not _comfy_port_open():
        return {"ok": True, "hook": "comfy.free", "skipped": "not_running"}
    fn = getattr(comfy, "free", None)
    if not callable(fn):
        return {"ok": False, "hook": "comfy.free", "error": "comfy.free is missing"}
    try:
        fn()
        return {"ok": True, "hook": "comfy.free"}
    except Exception as exc:  # noqa: BLE001
        _log().warning("comfy.free failed: %s", exc)
        return {"ok": False, "hook": "comfy.free", "error": str(exc)}


def _unload_llm(mgr: "Manager") -> dict:
    hook = _UNLOAD_HOOKS.get("llm_unload")
    if hook is not None:
        hook()
        return {"ok": True, "hook": "mgr.unload"}
    if mgr is None:
        return {"ok": True, "hook": "mgr.unload", "skipped": "no_manager"}
    alive = getattr(mgr, "_alive", None)
    try:
        is_alive = bool(alive()) if callable(alive) else bool(getattr(mgr, "lp", None))
    except Exception:  # noqa: BLE001
        is_alive = True
    if not is_alive:
        return {"ok": True, "hook": "mgr.unload", "skipped": "llm_not_loaded"}
    try:
        mgr.unload()
        return {"ok": True, "hook": "mgr.unload"}
    except Exception as exc:  # noqa: BLE001
        _log().warning("LLM unload failed: %s", exc)
        return {"ok": False, "hook": "mgr.unload", "error": str(exc)}


def unload_for_load(mgr=None, *, incoming: str, llm_lock_held: bool = False) -> dict:
    """Unload every other loaded model type before *incoming* is loaded.

    This is the single switch point in server.py.
    incoming: 'llm', 'comfy', 'image', or 'video'.
    Before an LLM: comfy.free() (models out, ComfyUI stays up).
    Before image/video: Manager.unload() unless the caller already holds the LLM lock.
    """
    kind = (incoming or "").strip().lower()
    if kind in ("image", "video", "music", "audio"):
        kind = "comfy"
    if kind not in ("llm", "comfy"):
        raise ValueError("incoming must be llm, comfy, image, video, or music")
    out: dict = {"incoming": kind, "llm": None, "comfy": None}
    if kind == "llm":
        out["comfy"] = _call_comfy_free()
    else:
        if not llm_lock_held:
            out["llm"] = _unload_llm(mgr)
    return out


class Manager:
    """Owns the llama-server child. Requests hold `acquire()/release()`; reloads wait for them."""

    def __init__(self):
        self.cond = threading.Condition()
        self.active = 0
        self.busy = False
        self.state = "idle"       # idle | loading | ready | reloading | unloading
        self.lp: Optional[LlamaProc] = None
        self.info: Optional[models.ModelInfo] = None
        self.ctx = 0
        self.port = 0              # llama-server's actual internal port (a free one if the configured one is busy)
        self.fixed = False
        self.cap: Optional[int] = None
        self.cap_reason = ""
        self.parsed: dict = {}
        self.plan: Optional[mtp.Plan] = None
        self.loop_plan: loopgpu.Plan = loopgpu.Plan()
        self.performance_profile = performance.selected_profile()
        self.moe_frac = 0.0
        self.last_used = time.time()
        self.last_tokens = 0
        self._names: dict[str, str] = {}
        self.notify = None       # callback(str) for tray messages
        self.last_error = ""
        self.engine_id = _llamacpp_id()
        self.served_name = None
        self.last_gen_tps = None
        self.last_prompt_tps = None
        self.load_progress = None
        self._engine_fallback = None
        self._restarting = False

    # -- state
    def _alive(self) -> bool:
        return self.lp is not None and self.lp.alive()

    def _say(self, msg: str):
        _log().info(msg)
        b = _boot()
        if b is not None and hasattr(b, "append_notice"):
            try:
                b.append_notice(msg)
            except Exception:  # noqa: BLE001
                pass
        muted = False
        if b is not None and hasattr(b, "toasts_enabled"):
            try:
                muted = not b.toasts_enabled()
            except Exception:  # noqa: BLE001
                muted = False
        if self.notify and not muted:
            try:
                self.notify(msg)
            except Exception:  # noqa: BLE001
                pass

    def ps(self) -> dict:
        loaded = self._alive()
        i = self.info if loaded else None
        d = {"running": loaded, "state": self.state, "model": i.name if i else None,
             "ctx": self.ctx if loaded else 0, "max_ctx": i.max_ctx if i else 0, "fixed_ctx": self.fixed,
             "ctx_cap": self.cap, "ctx_cap_reason": self.cap_reason,
             "arch": i.arch if i else None, "is_moe": i.is_moe if i else False,
             "size": i.size if i else 0, "mmproj": bool(i and i.mmproj),
             "pid": (self.lp.proc.pid if loaded and getattr(self.lp, "proc", None) is not None else None),
             "internal_port": (self.port if loaded and self.port else internal_port()), "port": public_port(), "daemon_pid": os.getpid(),
             "speculative": self.plan.note if (loaded and self.plan) else None,
             "loop_placement": self.loop_plan.to_dict() if loaded else None,
             "performance_profile": self.performance_profile,
             "expert_cpu_fraction": self.moe_frac if loaded else 0,
             "llama": self.parsed if loaded else {}, "last_tokens": self.last_tokens,
             "last_error": self.last_error, "gpus": gpu_info() if loaded else [],
             "engine": (getattr(self, "engine_id", None) or _llamacpp_id()) if loaded else None,
             "engine_name": self._engine_display() if loaded else None,
             "engine_question": _question_payload(i) if i is not None else None,
             "tune_question": _tune_question_payload(i),
             "engine_tune": _tune_status(),
             "engine_install": _alt_install_status(),
             "engine_updates": _engine_updates(),
             "boot": _boot_payload(),
             "load_progress": self.load_progress if self.state in ("loading", "reloading") else None,
             "notices": ( _boot().notices() if _boot() is not None else [] ),
             "last_gen_tps": self.last_gen_tps if loaded else None,
             "last_prompt_tps": self.last_prompt_tps if loaded else None,
             "stats": _stats_payload(i.name if i else None)}
        return d

    # -- model name -> info
    def _match(self, name: str) -> bool:
        if not self._alive() or not self.info:
            return False
        n = self._names.get(name)
        if n is None:
            try:
                n = models.resolve(name).name
            except KeyError:
                return False
            self._names[name] = n
        return n == self.info.name

    def _default_model(self) -> str:
        cfg = _cfg()
        if cfg.get("default_model"):
            return cfg["default_model"]
        ms = models.list_models()
        if len(ms) == 1:
            return ms[0].name
        raise NoModel("no model specified; set one with `minillama run <model>`")

    # -- request gate
    def acquire(self, model: Optional[str] = None):
        while True:
            with self.cond:
                while self.busy:
                    self.cond.wait()
                if self._alive() and (not model or self._match(model)):
                    self.active += 1
                    self.last_used = time.time()
                    return
            self.load(model or self._default_model())

    def release(self, tokens: int = 0):
        """Release a request without changing the loaded model's context or restarting it."""
        with self.cond:
            self.active = max(0, self.active - 1)
            self.last_used = time.time()
            if tokens:
                self.last_tokens = tokens
            self.cond.notify_all()

    # -- load / unload
    def _begin(self, state: str):
        with self.cond:
            while self.busy:
                self.cond.wait()
            self.busy = True
            self.state = state
            while self.active:
                self.cond.wait()

    def _end(self):
        with self.cond:
            self.busy = False
            self.state = "ready" if self._alive() else "idle"
            self.cond.notify_all()

    def load(self, name: str, ctx: Optional[int] = None) -> dict:
        info = models.resolve(name)
        with self.cond:
            while self.busy:
                self.cond.wait()
            if self._alive() and self.info.name == info.name and (ctx is None or ctx == self.ctx):
                return self.ps()
        self._begin("loading")
        try:
            unload_for_load(self, incoming="llm", llm_lock_held=True)
            self._stop_proc()
            self._start(info, ctx)
        finally:
            self._end()
        return self.ps()

    def restart(self) -> dict:
        """Restart llama-server: reload the same model (same ctx if it was fixed). Picks up a new engine build."""
        with self.cond:
            while self.busy:
                self.cond.wait()
            if not self._alive():
                return self.ps()
            name, fixed_ctx = self.info.name, (self.ctx if self.fixed else None)
        self._restarting = True
        try:
            self.unload()
            result = self.load(name, fixed_ctx)
        finally:
            self._restarting = False
        return result

    def unload(self) -> dict:
        self._begin("unloading")
        try:
            was = self.info.name if self._alive() and self.info else None
            self._stop_proc()
            if was:
                self._say(f"Unloaded {was}")
        finally:
            self._end()
        return self.ps()

    def _engine_display(self) -> str:
        eid = getattr(self, "engine_id", None) or _llamacpp_id()
        mod = _engines_mod()
        try:
            eng = (getattr(mod, "ENGINES", {}) or {}).get(eid) if mod else None
            return getattr(eng, "name", None) or eid
        except Exception:  # noqa: BLE001
            return eid

    def _stop_proc(self):
        if self.lp:
            try:
                self.lp.stop()
            except Exception as exc:  # noqa: BLE001
                _log().warning("stop failed: %s", exc)
        self.lp = None
        self.info = None
        self.ctx = 0
        self.parsed = {}
        self._names.clear()
        self.engine_id = _llamacpp_id()
        self.served_name = None


    def _start_alt(self, info, ctx: Optional[int]) -> bool:
        """Start a chosen non-llama.cpp engine. False means fall back to llama.cpp."""
        mod = _engines_mod()
        if mod is None or not hasattr(mod, "chosen"):
            return False
        try:
            eng = mod.chosen(info)
        except Exception as exc:  # noqa: BLE001
            _log().warning("engines.chosen failed: %s", exc)
            return False
        default = _llamacpp_id(mod)
        if eng is None or _engine_id_of(eng, default) == default:
            return False
        cfg = dict(_cfg())
        want = int(ctx if ctx is not None else initial_ctx(info, cfg))
        iport = internal_port(cfg) if not port_open(internal_port(cfg)) else free_port()
        cfg["internal_port"] = iport
        name = getattr(eng, "name", None) or _engine_id_of(eng, default)
        _log().info("starting %s with %s on 127.0.0.1:%s ctx=%s", info.name, name, iport, want)
        proc = None
        alt = None
        tuning = _strata_tune_pending(info) and _engine_id_of(eng, default) == _strata_id(mod)
        if tuning:
            self.load_progress = {"percent": 8, "step": "Tuning, first start takes a few minutes"}
            _set_tune(state="running", engine=_engine_id_of(eng, default), model=info.name,
                      progress=8, message="Tuning, first start takes a few minutes",
                      error=None, deferred=False)
        else:
            self.load_progress = {"percent": 8, "step": f"Starting {name}"}
        try:
            start = getattr(eng, "start", None)
            if not callable(start):
                raise RuntimeError(f"{name} has no start()")
            proc = start(info, iport, want, cfg)
            alt = AltProc(eng, iport, proc)
            try:
                alt.wait_ready(on_progress=self._on_load_log)
            except TypeError:
                alt.wait_ready()
        except Exception as exc:  # noqa: BLE001
            _log().warning("%s failed to start; falling back to llama.cpp: %s", name, exc)
            self._engine_fallback = name
            if tuning:
                _tune_failed(self, info, exc)
            b = _boot()
            if b is not None and hasattr(b, "announce"):
                b.announce(f"{name} failed to start; falling back to llama.cpp.", "warn")
            else:
                self._say(f"{name} failed to start; falling back to llama.cpp.")
            if alt is not None:
                try:
                    alt.stop()
                except Exception:  # noqa: BLE001
                    pass
            else:
                try:
                    stop = getattr(eng, "stop", None)
                    if callable(stop):
                        stop(iport)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    if proc is not None and getattr(proc, "poll", lambda: 0)() is None:
                        proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
            return False
        served = info.name
        try:
            fn = getattr(eng, "served_name", None)
            if callable(fn):
                served = fn(info) or info.name
        except Exception:  # noqa: BLE001
            served = info.name
        self.lp, self.info, self.ctx, self.fixed, self.port = alt, info, want, True, iport
        self.engine_id = _engine_id_of(eng, default)
        self.served_name = served
        self.performance_profile = performance.selected_profile(cfg)
        self.moe_frac = 0.0
        self.parsed = {}
        self.cap, self.cap_reason = None, ""
        self.last_error = ""
        self.plan = mtp.Plan(note=name)
        self.load_progress = {"percent": 100, "step": "Ready"}
        self._engine_fallback = None
        extra = " (restarted)" if self._restarting else ""
        if tuning:
            msg = f"Tuning finished for {info.name}. Later Strata starts will reuse these settings."
            _set_tune(state="complete", progress=100, message=msg, error=None)
            b = _boot()
            if b is not None and hasattr(b, "announce"):
                b.announce(msg, "ok")
        self._say(f"Loaded {info.name} with {name} (ctx {self.ctx}){extra}")
        return True

    def answer_engine(self, model: str, engine_id: str, yes: bool) -> dict:
        """Record a y/n answer. A yes starts install in the background and never blocks."""
        info = models.resolve(model)
        mod = _engines_mod()
        if mod is None or not hasattr(mod, "answer"):
            raise RuntimeError("engines module unavailable")
        if not yes:
            mod.answer(info, engine_id, False)
            return {"ok": True, "engine": engine_id, "yes": False, **self.ps()}

        def work():
            try:
                eng = None
                if hasattr(mod, "get"):
                    eng = mod.get(engine_id)
                if eng is None:
                    eng = (getattr(mod, "ENGINES", {}) or {}).get(engine_id)
                if eng is None:
                    raise RuntimeError(f"unknown engine {engine_id}")
                installed = True
                inst = getattr(eng, "installed", None)
                if callable(inst):
                    installed = bool(inst())
                if not installed:
                    def report(done, total=None, *rest):
                        total = total or 0
                        pct = int(done * 100 / total) if total else 0
                        with _ALT_INSTALL_LOCK:
                            _ALT_INSTALL_STATUS.update(
                                downloaded=int(done), total=int(total), progress=min(99, pct))
                    self._say(f"Installing {getattr(eng, 'name', engine_id)} ...")
                    eng.install(progress=report)
                    notify_engine_changed()
                mod.answer(info, engine_id, True)
                with _ALT_INSTALL_LOCK:
                    _ALT_INSTALL_STATUS.update(state="ready", progress=100, error=None)
                self._say(f"{getattr(eng, 'name', engine_id)} is ready for {info.name}")
                try:
                    if self._alive() and self.info and self.info.name == info.name:
                        self.restart()
                except Exception as exc:  # noqa: BLE001
                    _log().warning("reload after engine install failed: %s", exc)
            except Exception as exc:  # noqa: BLE001
                with _ALT_INSTALL_LOCK:
                    _ALT_INSTALL_STATUS.update(state="error", error=str(exc), progress=0)
                self._say(f"Engine install failed: {exc}")

        global _ALT_INSTALL_THREAD
        with _ALT_INSTALL_LOCK:
            if _ALT_INSTALL_THREAD and _ALT_INSTALL_THREAD.is_alive():
                st = dict(_ALT_INSTALL_STATUS)
                return {"ok": False, "message": "an engine install is already running",
                        "engine_install": st, **self.ps()}
            _ALT_INSTALL_STATUS.update(state="installing", engine=engine_id, model=info.name,
                                       progress=0, downloaded=0, total=0, error=None)
            _ALT_INSTALL_THREAD = threading.Thread(target=work, name="engine-install", daemon=True)
            _ALT_INSTALL_THREAD.start()
        return {"ok": True, "engine": engine_id, "yes": True, "installing": True, **self.ps()}

    def _start(self, info, ctx: Optional[int]):
        """Start llama-server at the exact context; retry RAM-safe KV only on OOM."""
        if self._start_alt(info, ctx):
            return
        exe = _engine_exe()
        if not exe:
            raise EngineMissing("no llama.cpp installed; run `minillama update`")
        cfg = _cfg()
        want = int(ctx if ctx is not None else initial_ctx(info, cfg))
        self.plan = mtp.Plan(note="plain")
        try:
            self.plan = cached_mtp_plan(exe, info)
        except Exception as e:  # noqa: BLE001
            _log().warning("mtp detection failed: %s", e)
        try:
            self.loop_plan = cached_loop_plan(exe, info, cfg)
        except Exception as e:  # noqa: BLE001 - do not block standard loading
            self.loop_plan = loopgpu.Plan(note="Loop-aware placement probe failed; using normal GPU placement",
                                          reason=str(e)[:300])
            _log().warning("loop-aware GPU placement probe failed: %s", e)
        cfg = dict(cfg)
        cfg["internal_port"] = iport = internal_port(cfg) if not port_open(internal_port(cfg)) else free_port()

        requested_profile = performance.selected_profile(cfg)
        # Preserve GPU KV-cache acceleration as long as possible: Turbo first
        # tries f16, then Balanced q8_0 (smaller VRAM footprint), and only then
        # RAM-safe q4_0 host KV. All retries keep the identical GGUF context.
        fallback_chain = {"turbo": ["balanced", "ram_safe"],
                          "balanced": ["ram_safe"], "ram_safe": []}
        profile_attempts = [requested_profile, *fallback_chain[requested_profile]]
        last: Optional[Exception] = None
        successful = False
        for profile in profile_attempts:
            placements = [list(self.loop_plan.args), []] if self.loop_plan.args else [[]]
            profile_oom = False
            for placement in placements:
                pinned = bool(placement)
                specs = [list(self.plan.args), []] if self.plan.args else [[]]
                placement_failed = False
                for spec in specs:
                    lp_log = None
                    if str(cfg.get("logs", "on")) != "off":
                        try:
                            Path(config.logs_dir()).mkdir(parents=True, exist_ok=True)
                            lp_log = Path(config.logs_dir()) / f"llama-server-{time.strftime('%Y%m%d-%H%M%S')}.log"
                        except Exception:  # noqa: BLE001
                            lp_log = None
                    # -c is always explicit and unchanged for every fallback.
                    args = build_args(exe, info, want, cfg, spec, layout=placement, profile=profile)
                    lp = LlamaProc(args, iport, lp_log, track=True)
                    _log().info("starting %s ctx=%s profile=%s spec=%s loop_pin=%s",
                                info.name, want, profile, bool(spec), pinned)
                    try:
                        self.load_progress = {"percent": 8, "step": "Starting llama.cpp"}
                        lp.start()
                        try:
                            lp.wait_ready(on_progress=self._on_load_log)
                        except TypeError:
                            lp.wait_ready()
                    except LoadError as e:
                        lp.stop()
                        last = e
                        if spec:
                            _log().warning("speculative decoding failed; retrying plain at unchanged ctx=%s: %s", want, e)
                            self.plan = mtp.Plan(note="plain (speculative decoding failed)")
                            continue
                        if pinned:
                            _log().warning("loop-pinned placement did not start; retrying standard multi-GPU split at unchanged ctx=%s: %s", want, e)
                            self.loop_plan = loopgpu.Plan(
                                note="Dory pin attempt failed; standard multi-GPU placement was retried",
                                architecture=self.loop_plan.architecture, loops=self.loop_plan.loops,
                                recurrent_layers=self.loop_plan.recurrent_layers,
                                recurrent_mb=self.loop_plan.recurrent_mb,
                                reason=f"Pinned launch failed ({str(e)[:180]}). The fallback does not force the recurrent block onto one GPU.")
                            placement_failed = True
                            break
                        if e.oom and profile != "ram_safe":
                            next_profile = profile_attempts[profile_attempts.index(profile) + 1]
                            _log().warning("%s KV profile did not fit; retrying %s at unchanged ctx=%s",
                                           profile, next_profile, want)
                            profile_oom = True
                            break
                        self.last_error = str(e)
                        raise

                    # Only a successful start reaches this point. Keep status updates
                    # inside the success branch so a failed pinned attempt cannot be
                    # mistaken for a running process.
                    self.lp, self.info, self.ctx, self.fixed, self.port = lp, info, want, True, iport
                    self.engine_id = _llamacpp_id()
                    self.served_name = info.name
                    self.performance_profile = profile
                    self.moe_frac = 0.0
                    self.parsed = _parse_log(lp.log_text())
                    if self.parsed.get("n_ctx"):
                        self.ctx = int(self.parsed["n_ctx"])
                    self.cap, self.cap_reason = None, ""
                    self.last_error = ""
                    suffix = (f" (fallback: {performance.PROFILES[profile]['label']})"
                              if profile != requested_profile else "")
                    if self._engine_fallback:
                        suffix += f" — fell back to llama.cpp after {self._engine_fallback} failed"
                        self._engine_fallback = None
                    if self._restarting:
                        suffix += " (restarted)"
                    if want and self.ctx and int(self.ctx) != int(want):
                        suffix += f" — context stepped to {self.ctx} (requested {want})"
                    self.load_progress = {"percent": 100, "step": "Ready"}
                    self._say(f"Loaded {info.name} (ctx {self.ctx}; {performance.PROFILES[profile]['label']} profile){suffix}")
                    successful = True
                    break
                if successful or profile_oom:
                    break
                if placement_failed:
                    continue
            if successful:
                break
        if not successful:
            message = str(last or "failed to start llama-server")
            if (str(getattr(info, "arch", "")).lower() == "dory"
                    and re.search(r"unknown.{0,30}arch|unsupported.{0,30}arch|architecture.{0,30}not supported", message, re.I)):
                message += (". This GGUF uses the Dory architecture; use a Dory-enabled llama.cpp build. "
                            "Stock llama.cpp releases may not include Dory support yet.")
                last = LoadError(message, oom=bool(getattr(last, "oom", False)))
            self.last_error = message
            raise last or LoadError(message)

    # -- idle unload
    def reap_if_dead(self) -> bool:
        """If the engine process died while we thought it was ready, clear state and toast."""
        if self.state == "ready" and self.lp is not None and not self.lp.alive():
            self._stop_proc()
            self.state = "idle"
            self.last_error = "engine process exited"
            b = _boot()
            if b is not None and hasattr(b, "announce"):
                b.announce("Server crashed; the model is no longer loaded.", "error")
            else:
                self._say("Server crashed; the model is no longer loaded.")
            return True
        return False

    def idle_check(self):
        self.reap_if_dead()
        mins = float(_cfg().get("idle_unload_minutes", 0) or 0)
        if mins > 0 and self._alive() and not self.busy and self.active == 0 \
                and time.time() - self.last_used > mins * 60:
            self.unload()

    def _on_load_log(self, txt: str) -> None:
        pct, step = parse_load_progress(txt or "")
        self.load_progress = {"percent": pct, "step": step}


# ------------------------------------------------------- upstream call helper
class Call:
    """acquire -> send to llama-server -> yield response -> release(tokens)."""

    def __init__(self, mgr: Manager, model: Optional[str], path: str, payload: dict, method="POST"):
        self.mgr, self.model, self.path, self.payload, self.method = mgr, model, path, payload, method
        self.tokens = 0
        self.conn = None
        self.resp = None
        self.held = False

    def __enter__(self):
        self.mgr.acquire(self.model)
        self.held = True
        try:
            self.conn = http.client.HTTPConnection("127.0.0.1", self.mgr.port or internal_port(), timeout=3600)
            payload = self.payload
            if self.method == "POST" and isinstance(payload, dict):
                served = getattr(self.mgr, "served_name", None)
                if served and payload.get("model") and payload.get("model") != served:
                    payload = dict(payload)
                    payload["model"] = served
            body = json.dumps(payload).encode() if self.method == "POST" else None
            self.conn.request(self.method, self.path, body, {"Content-Type": "application/json"})
            self.resp = self.conn.getresponse()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        if self.conn:
            self.conn.close()
        if self.held:
            self.held = False
            self.mgr.release(self.tokens)
        return False

    def note_usage(self, obj: dict):
        u = obj.get("usage") or {}
        if u.get("total_tokens"):
            self.tokens = u["total_tokens"]
        elif u.get("prompt_tokens") is not None:
            self.tokens = u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
        else:
            t = obj.get("timings") or {}
            if t.get("prompt_n") is not None:
                self.tokens = t.get("prompt_n", 0) + t.get("predicted_n", 0) + t.get("cache_n", 0)
        timings = obj.get("timings") or {}
        if timings and not getattr(self, "_stats_recorded", False):
            if timings.get("predicted_n") or timings.get("predicted_per_second"):
                _record_reply_stats(self.mgr, timings)
                self._stats_recorded = True

    def sse(self):
        """Yield parsed JSON chunks from an SSE response; sets usage."""
        buf = b""
        while True:
            chunk = self.resp.read1(8192)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                self.note_usage(obj)
                yield obj


# ------------------------------------------------------- Ollama translation
_OPT_MAP = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p", "seed": "seed",
            "repeat_penalty": "repeat_penalty", "presence_penalty": "presence_penalty",
            "frequency_penalty": "frequency_penalty", "stop": "stop", "num_predict": "max_tokens"}


def _ollama_common(body: dict) -> dict:
    p: dict = {}
    for k, v in (body.get("options") or {}).items():
        if k in _OPT_MAP and v is not None and not (k == "num_predict" and v < 0):
            p[_OPT_MAP[k]] = v
    fmt = body.get("format")
    if fmt == "json":
        p["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        p["response_format"] = {"type": "json_object", "schema": fmt}
    if body.get("think") is False:
        p["chat_template_kwargs"] = {"enable_thinking": False}
    return p


def _to_openai_msg(m: dict) -> dict:
    out = {"role": m.get("role", "user")}
    content = m.get("content") or ""
    imgs = m.get("images") or []
    if imgs:
        parts = [{"type": "text", "text": content}] if content else []
        for b in imgs:
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}})
        out["content"] = parts
    else:
        out["content"] = content
    if m.get("tool_calls"):
        out["tool_calls"] = [{"id": f"call_{i}", "type": "function", "function": {
            "name": t["function"]["name"],
            "arguments": json.dumps(t["function"].get("arguments", {}))}} for i, t in enumerate(m["tool_calls"])]
    if m.get("tool_name"):
        out["name"] = m["tool_name"]
    if out["role"] == "tool" and "tool_call_id" not in out:
        out["tool_call_id"] = "call_0"
    return out


def _tool_calls_to_ollama(tcs: list) -> list:
    res = []
    for t in tcs:
        f = t.get("function", {})
        args = f.get("arguments", "{}")
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            args = {"_raw": args}
        res.append({"function": {"name": f.get("name", ""), "arguments": args}})
    return res


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())


def _durations(t0: float, final: dict, timings: dict, usage: dict) -> dict:
    total = int((time.time() - t0) * 1e9)
    d = {"total_duration": total, "load_duration": 0,
         "prompt_eval_count": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
         "prompt_eval_duration": int(timings.get("prompt_ms", 0) * 1e6),
         "eval_count": usage.get("completion_tokens", timings.get("predicted_n", 0)),
         "eval_duration": int(timings.get("predicted_ms", 0) * 1e6)}
    final.update(d)
    return final


def ollama_model_entry(m: "models.ModelInfo") -> dict:
    return {"name": m.name, "model": m.name,
            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(Path(m.path).stat().st_mtime)),
            "size": m.size, "digest": "",
            "details": {"parent_model": "", "format": "gguf", "family": m.arch, "families": [m.arch],
                        "parameter_size": "", "quantization_level": m.name.rsplit("-", 1)[-1]}}


def _pc_transfer_catalog() -> dict:
    """List PC-local GGUF LLMs (single-file) and SD 1.5/Illustrious/SDXL checkpoints safe for Android phone transfer."""
    items: list[dict] = []
    skipped_split = 0
    for m in models.list_models():
        p = Path(m.path)
        if not p.is_file():
            continue
        if models._SPLIT_RE.match(p.stem):
            skipped_split += 1
            continue
        mm = Path(m.mmproj) if m.mmproj and Path(m.mmproj).is_file() else None
        items.append({
            "id": f"pc_llm:{m.name}",
            "name": m.name,
            "kind": "llm",
            "family": "gguf_vlm" if mm else "gguf_llm",
            "vision": bool(mm),
            "arch": m.arch,
            "size_bytes": p.stat().st_size,
            "mmproj_size_bytes": mm.stat().st_size if mm else 0,
            "filename": p.name,
            "mmproj_filename": mm.name if mm else "",
            "download_url": f"/api/android/pc-models/download?kind=llm&name={quote(m.name)}",
            "mmproj_url": f"/api/android/pc-models/download?kind=mmproj&name={quote(m.name)}" if mm else "",
        })

    try:
        from . import comfy, sd_convert
        comfy_models = list(comfy.list_models() or [])
    except Exception:  # noqa: BLE001
        comfy_models = []
        sd_convert = None
    for cm in comfy_models:
        if cm.get("kind") != "image":
            continue
        raw_fam = str(cm.get("family") or "").lower()
        if raw_fam not in ("sd10", "sd15", "sdxl", "illustrious"):
            continue
        cp = Path(str(cm.get("path") or ""))
        if not cp.is_file() or cp.suffix.lower() not in (".safetensors", ".ckpt", ".gguf"):
            continue
        blob = f"{cm.get('name', '')} {cm.get('file', '')}".lower()
        fam = "illustrious" if "illustrious" in blob else raw_fam
        rel_file = str(cm.get("file") or cp.name)
        sz = cp.stat().st_size
        convertible = cp.suffix.lower() == ".safetensors"
        items.append({
            "id": f"pc_sd:{rel_file}",
            "name": str(cm.get("name") or cp.stem),
            "kind": "sd",
            "family": fam,
            "vision": False,
            "arch": fam.upper(),
            "size_bytes": sz,
            "mmproj_size_bytes": 0,
            "filename": cp.name,
            "mmproj_filename": "",
            "convertible": convertible,
            "fp8_est_bytes": sd_convert.estimate_converted_bytes(sz, "fp8") if (convertible and sd_convert) else sz,
            "q8_est_bytes": sd_convert.estimate_converted_bytes(sz, "q8_0") if (convertible and sd_convert) else sz,
            "fp4_est_bytes": sd_convert.estimate_converted_bytes(sz, "fp4") if (convertible and sd_convert) else sz,
            "download_url": f"/api/android/pc-models/download?kind=sd&file={quote(rel_file)}",
            "mmproj_url": "",
        })
    return {
        "models": items,
        "skipped_split_gguf": skipped_split,
        "supported_note": "Lists phone-compatible single-file GGUF LLMs (+ vision mmproj) and Stable Diffusion (SD 1.5, Illustrious, SDXL) checkpoints stored on this PC.",
    }


def _resolve_pc_transfer_file(qs: dict[str, list[str]]) -> tuple[Path, str]:
    """Resolve a whitelisted PC model file for LAN transfer to Android (prevents arbitrary path reads)."""
    kind = (qs.get("kind") or [""])[0].strip().lower()
    if kind in ("llm", "mmproj"):
        name = (qs.get("name") or [""])[0]
        if not name:
            raise FileNotFoundError("Missing model name")
        for m in models.list_models():
            if m.name != name:
                continue
            p = Path(m.path)
            if models._SPLIT_RE.match(p.stem):
                raise FileNotFoundError("Multi-part split GGUF models are not supported on phone")
            target = p if kind == "llm" else (Path(m.mmproj) if m.mmproj else None)
            if target is not None and target.is_file():
                return target, target.name
            raise FileNotFoundError("Requested PC model file not found")
        raise FileNotFoundError(f"PC LLM '{name}' not found")
    if kind == "sd":
        rel = (qs.get("file") or [""])[0]
        if not rel:
            raise FileNotFoundError("Missing Stable Diffusion model file")
        req_fmt = (qs.get("format") or ["orig"])[0]
        try:
            from . import comfy, sd_convert
            comfy_models = list(comfy.list_models() or [])
        except Exception:  # noqa: BLE001
            comfy_models = []
            sd_convert = None
        for cm in comfy_models:
            if cm.get("kind") != "image":
                continue
            if str(cm.get("family") or "").lower() not in ("sd10", "sd15", "sdxl", "illustrious"):
                continue
            if str(cm.get("file") or "") == rel or Path(str(cm.get("path") or "")).name == rel:
                cp = Path(str(cm.get("path") or ""))
                if cp.is_file() and cp.suffix.lower() in (".safetensors", ".ckpt", ".gguf"):
                    if sd_convert is not None:
                        norm_fmt = sd_convert.normalize_format(req_fmt)
                        if norm_fmt != "orig" and cp.suffix.lower() == ".safetensors":
                            return sd_convert.convert_sd_for_phone(cp, norm_fmt)
                    return cp, cp.name
        raise FileNotFoundError(f"PC Stable Diffusion checkpoint '{rel}' not found")
    raise FileNotFoundError(f"Unsupported model kind: {kind}")


def _resolve_pc_upload_dest(qs: dict[str, list[str]]) -> tuple[Path, str]:
    """Validate and resolve the target directory + sanitized filename for a Phone->PC model upload."""
    kind = (qs.get("kind") or [""])[0].strip().lower()
    raw_name = (qs.get("filename") or [""])[0].strip()
    safe_name = re.sub(r'[^A-Za-z0-9._-]+', "_", Path(raw_name.replace("\\", "/")).name).strip("._")
    if not safe_name or safe_name in (".", ".."):
        raise ValueError("Invalid filename")

    lower = safe_name.lower()
    unsupported = ("wan", "ltx", "yue2", "acestep", "ace_step", "ace-step", "flux", "sd3", "lora", "controlnet", "upscal", "seedvr2")
    if kind == "llm":
        if not lower.endswith(".gguf") or "mmproj" in lower or any(tok in lower for tok in unsupported):
            raise ValueError("Phone LLM upload must be a non-mmproj .gguf file")
        dest_dir = models.models_dir()
        dest_dir.mkdir(parents=True, exist_ok=True)
        return dest_dir / safe_name, kind
    if kind == "mmproj":
        if not lower.endswith(".gguf"):
            raise ValueError("Vision mmproj upload must be a .gguf file")
        main_raw = (qs.get("main_filename") or [""])[0].strip()
        if main_raw:
            safe_main = re.sub(r'[^A-Za-z0-9._-]+', "_", Path(main_raw.replace("\\", "/")).name).strip("._")
            stem = Path(safe_main).stem
            target_name = f"{stem}.mmproj.gguf"
        else:
            target_name = safe_name if lower.endswith(".mmproj.gguf") else f"{Path(safe_name).stem}.mmproj.gguf"
        dest_dir = models.models_dir()
        dest_dir.mkdir(parents=True, exist_ok=True)
        return dest_dir / target_name, kind
    if kind == "sd":
        if not (lower.endswith(".safetensors") or lower.endswith(".ckpt") or lower.endswith(".gguf")):
            raise ValueError("Stable Diffusion upload must be .safetensors, .ckpt, or .gguf")
        if any(tok in lower for tok in ("wan", "ltx", "yue2", "acestep", "ace_step", "ace-step", "flux", "sd3", "lora", "controlnet", "seedvr2")):
            raise ValueError("Unsupported model family for Phone->PC SD checkpoint transfer")
        from . import comfy
        dest_dir = comfy.models_dir() / "checkpoints"
        dest_dir.mkdir(parents=True, exist_ok=True)
        return dest_dir / safe_name, kind
    raise ValueError(f"Unsupported upload kind: {kind} (expected llm, mmproj, or sd)")


def _format_android_crash_text(entry: dict) -> str:
    """Format one Android crash/diagnostic report into readable plain text for logs & UI."""
    ts = entry.get("received_iso") or ""
    lines = [
        f"=== Android Phone Report ({ts}) ===",
        f"Trigger: {entry.get('trigger') or 'unknown'} | Device: {entry.get('device') or '?'} "
        f"| Android {entry.get('release') or '?'} (API {entry.get('sdk_int') or '?'}) | ABI: {entry.get('abi') or '?'}",
        f"RAM: {entry.get('avail_ram_mb', '?')} MB free / {entry.get('total_ram_mb', '?')} MB total",
    ]
    if entry.get("error"):
        lines.append(f"Error: {entry['error']}")
    pc = entry.get("pending_crash")
    if isinstance(pc, dict):
        lines.append("")
        lines.append(f"--- Uncaught Exception (thread={pc.get('thread')}) ---")
        lines.append(f"{pc.get('exception')}: {pc.get('message')}")
        if pc.get("stacktrace"):
            lines.append(str(pc["stacktrace"]).rstrip())
    exits = entry.get("exit_reasons") or []
    if exits:
        lines.append("")
        lines.append("--- Historical Process Exits (Android OS) ---")
        for ex in exits[:6]:
            if not isinstance(ex, dict):
                continue
            lines.append(
                f"ts={ex.get('timestamp')} reason={ex.get('reason_name')} status={ex.get('status')} "
                f"pss={ex.get('pss_kb')}KB rss={ex.get('rss_kb')}KB desc={ex.get('description') or ''}"
            )
            if ex.get("trace"):
                lines.append(str(ex["trace"]).rstrip())
    if entry.get("diag_log"):
        lines.append("")
        lines.append("--- App Inference Breadcrumbs ---")
        lines.append(str(entry["diag_log"]).rstrip())
    if entry.get("app_logcat"):
        lines.append("")
        lines.append("--- App Logcat Tail ---")
        lines.append(str(entry["app_logcat"]).rstrip())
    return "\n".join(lines) + "\n"


def _save_android_crash_report(body: dict) -> dict:
    """Persist an incoming phone crash/diagnostic report on the PC under logs/."""
    logs_dir = config.logs_dir()
    logs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = logs_dir / "android-crashes.jsonl"
    last_txt_path = logs_dir / "android-last-crash.txt"

    now_ts = time.time()
    entry = {
        "received_at": now_ts,
        "received_iso": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now_ts)),
        "trigger": str(body.get("trigger") or "unknown")[:64],
        "device": str(body.get("device") or "")[:128],
        "sdk_int": body.get("sdk_int"),
        "release": str(body.get("release") or "")[:32],
        "abi": str(body.get("abi") or "")[:32],
        "total_ram_mb": body.get("total_ram_mb"),
        "avail_ram_mb": body.get("avail_ram_mb"),
        "error": str(body.get("error") or "")[:4096],
        "pending_crash": body.get("pending_crash") if isinstance(body.get("pending_crash"), dict) else None,
        "exit_reasons": body.get("exit_reasons") if isinstance(body.get("exit_reasons"), list) else [],
        "diag_log": str(body.get("diag_log") or "")[-65536:],
        "app_logcat": str(body.get("app_logcat") or "")[-65536:],
        "models_manifest": str(body.get("models_manifest") or "")[:16384],
    }

    existing_lines: list[str] = []
    if jsonl_path.is_file():
        try:
            existing_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        except OSError:
            existing_lines = []
    existing_lines.append(json.dumps(entry, ensure_ascii=False))
    existing_lines = existing_lines[-50:]
    jsonl_path.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")

    formatted = _format_android_crash_text(entry)
    last_txt_path.write_text(formatted, encoding="utf-8")
    _log().warning("Received Android phone report (%s) from %s — saved to %s", entry["trigger"], entry["device"], last_txt_path)
    return {
        "ok": True,
        "received_iso": entry["received_iso"],
        "last_crash_path": str(last_txt_path),
        "jsonl_path": str(jsonl_path),
    }


def _list_android_crash_reports(limit: int = 15) -> dict:
    """Return recent Android phone crash/diagnostic reports and latest plain-text summary."""
    logs_dir = config.logs_dir()
    jsonl_path = logs_dir / "android-crashes.jsonl"
    last_txt_path = logs_dir / "android-last-crash.txt"
    items: list[dict] = []
    if jsonl_path.is_file():
        try:
            for ln in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    items.append(json.loads(ln))
                except ValueError:
                    continue
        except OSError:
            pass
    items = list(reversed(items[-max(1, limit):]))
    last_text = ""
    if last_txt_path.is_file():
        try:
            last_text = last_txt_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            last_text = ""
    return {
        "count": len(items),
        "reports": items,
        "last_crash_text": last_text,
        "last_crash_path": str(last_txt_path),
    }


# ---------------------------------------------------------------- HTTP layer
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"      # close-delimited bodies keep streaming simple
    server_version = "MiniLlama"

    mgr: Manager
    on_stop = None

    def log_message(self, fmt, *args):   # never log request content
        _log().debug("%s %s", self.command, self.path.split("?")[0])

    # -- low level
    def _send(self, code, obj=None, ctype="application/json", raw: Optional[bytes] = None,
              headers: Optional[dict] = None):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        cookie = getattr(self, "_set_cookie", None)
        if cookie:
            self.send_header("Set-Cookie", cookie)
            self._set_cookie = None
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_file(self, path: Path, ctype: str, headers: Optional[dict] = None):
        total = path.stat().st_size
        rng = (self.headers.get("Range") or "").strip()
        start = 0
        end = max(0, total - 1)
        status = 200
        resp_headers = {"Accept-Ranges": "bytes"}
        if headers:
            resp_headers.update(headers)
        if rng.startswith("bytes=") and total > 0:
            spec = rng[6:].split(",", 1)[0].strip()
            lo_s, _, hi_s = spec.partition("-")
            try:
                if lo_s == "":
                    length = int(hi_s)
                    start = max(0, total - length)
                    end = total - 1
                else:
                    start = int(lo_s)
                    end = min(total - 1, int(hi_s)) if hi_s else total - 1
                if 0 <= start <= end < total:
                    status = 206
                    resp_headers["Content-Range"] = f"bytes {start}-{end}/{total}"
                else:
                    self._send(416, raw=b"", ctype=ctype, headers={"Content-Range": f"bytes */{total}"})
                    return
            except ValueError:
                start, end, status = 0, total - 1, 200
        length = (end - start + 1) if total > 0 else 0
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        cookie = getattr(self, "_set_cookie", None)
        if cookie:
            self.send_header("Set-Cookie", cookie)
            self._set_cookie = None
        for key, value in resp_headers.items():
            self.send_header(key, value)
        self.end_headers()
        if self.command == "HEAD" or length <= 0:
            return
        chunk_size = 1024 * 1024
        try:
            with path.open("rb") as fh:
                if start:
                    fh.seek(start)
                remaining = length
                while remaining > 0:
                    buf = fh.read(min(chunk_size, remaining))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    remaining -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _err(self, code, msg):
        self._send(code, {"error": {"message": msg, "type": "minillama_error"}, "message": msg})

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except ValueError:
            raise ValueError("invalid JSON body")

    def _read_limited(self, limit: int) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            mb = max(1, limit // (1024 * 1024))
            raise ValueError(f"upload too large (max {mb} MB)")
        return self.rfile.read(n) if n else b""

    def _multipart(self, limit: Optional[int] = None) -> dict:
        """Parse a multipart/form-data body. Returns {fields, files:[{name,filename,data}]}.

        Used for phone camera/gallery and audio uploads. No extra packages.
        """
        import email
        from email.policy import HTTP
        from . import media
        ctype = self.headers.get("Content-Type") or ""
        if "multipart/form-data" not in ctype.lower():
            raise ValueError("expected multipart/form-data")
        max_bytes = limit if limit is not None else (media.MAX_UPLOAD + 1024 * 1024)
        raw = self._read_limited(max_bytes)
        header = b"Content-Type: " + ctype.encode("utf-8", "replace") + b"\r\n\r\n"
        msg = email.message_from_bytes(header + raw, policy=HTTP)
        fields: dict = {}
        files: list = []
        parts = msg.get_payload() if msg.is_multipart() else [msg]
        for part in parts:
            if part is msg and not msg.is_multipart():
                continue
            disposition = part.get("Content-Disposition") or ""
            name = part.get_param("name", header="Content-Disposition") or ""
            filename = part.get_filename()
            payload = part.get_payload(decode=True)
            if payload is None:
                payload = b""
            if filename:
                files.append({"name": name or "image", "filename": filename, "data": payload})
            else:
                try:
                    fields[name] = payload.decode("utf-8")
                except UnicodeDecodeError:
                    fields[name] = payload
        return {"fields": fields, "files": files}

    def _stream_start(self, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _write(self, b: bytes):
        self.wfile.write(b)
        self.wfile.flush()

    def _client_ip(self) -> str:
        addr = getattr(self, "client_address", None)
        if not addr:
            return ""
        try:
            return addr[0] or ""
        except (TypeError, IndexError):
            return ""

    def _host_is_loopback(self) -> bool:
        authority = self.headers.get("Host") or ""
        try:
            host = (urlparse("//" + authority).hostname or "").lower()
        except ValueError:
            host = ""
        from . import lan
        return lan.is_loopback_ip(host)

    def _authorize(self) -> bool:
        """Localhost stays open. Any other client needs the phone-link token when LAN is on."""
        from . import lan
        ip = self._client_ip()
        provided = lan.token_from_request(self)
        expected = lan.token()
        if lan.is_loopback_ip(ip):
            if expected and lan.token_in_query(self) and lan.tokens_match(provided, expected):
                self._set_cookie = lan.cookie_header(expected)
            return True
        if not lan.is_enabled():
            self._err(403, "LAN access is off")
            return False
        p = urlparse(getattr(self, "path", "/") or "/").path.rstrip("/") or "/"
        cmd = (getattr(self, "command", "GET") or "GET").upper()
        if cmd in ("GET", "HEAD") and p in (
            "/manifest.json",
            "/sw.js",
            "/favicon.ico",
            "/apple-touch-icon.png",
            "/assets/manifest.json",
            "/assets/sw.js",
            "/assets/minillama.png",
            "/assets/icon-192.png",
            "/assets/icon-512.png",
            "/assets/icon-maskable-512.png",
            "/assets/apple-touch-icon.png",
            "/minillama/lan/ca.crt",
            "/api/app/ui-version",
            "/healthz",
        ):
            return True
        if cmd == "POST" and p == "/minillama/lan/pair":
            return True
        if not expected or not lan.tokens_match(provided, expected):
            self._err(401, "LAN access requires the phone link token")
            return False
        if lan.token_in_query(self):
            self._set_cookie = lan.cookie_header(expected)
        return True

    def _guard_control(self) -> bool:
        # Local requests (or tests that only set Host) keep the original rule:
        # X-MiniLlama: 1 and a loopback Host header. LAN clients already passed
        # token auth; they send Host: <LAN-IP> plus X-MiniLlama from the dashboard.
        from . import lan
        ip = self._client_ip()
        if not ip or lan.is_loopback_ip(ip):
            if (not self._host_is_loopback()) or self.headers.get("X-MiniLlama") != "1":
                self._err(403, "control endpoints need header X-MiniLlama: 1 from localhost")
                return False
            return True
        if self.headers.get("X-MiniLlama") != "1":
            self._err(403, "control endpoints need header X-MiniLlama: 1")
            return False
        return True

    @staticmethod
    def _media_ctype(path: Path, *, audio_webm: bool = False) -> str:
        suf = path.suffix.lower()
        if suf == ".webm":
            return "audio/webm" if audio_webm else "video/webm"
        return {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".gif": "image/gif",
            ".mp4": "video/mp4", ".mkv": "video/x-matroska",
            ".mp3": "audio/mpeg", ".flac": "audio/flac", ".wav": "audio/wav",
            ".ogg": "audio/ogg", ".opus": "audio/opus", ".m4a": "audio/mp4",
        }.get(suf, "application/octet-stream")

    @staticmethod
    def _query_flag(query: str, key: str) -> bool:
        val = (parse_qs(query).get(key) or [""])[0].strip().lower()
        return val in ("1", "true", "yes", "y")

    # -- verbs
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed_url = urlparse(self.path)
        p = parsed_url.path.rstrip("/") or "/"
        try:
            if not self._authorize():
                return
            if p == "/healthz":
                self._send(200, {"service": "minillama", "status": "ok",
                                 "port": int(self.server.server_port)})
            elif p == "/api/app/ui-version":
                from . import modules
                assets_dir = Path(__file__).with_name("assets")
                html_bytes = (assets_dir / "dashboard.html").read_bytes()
                digest = hashlib.sha256(html_bytes).hexdigest()
                assets = [{"path": "/", "file": "index.html", "bytes": len(html_bytes)}]
                for rel_url, fname in (("/manifest.json", "manifest.json"), ("/assets/icon-192.png", "icon-192.png")):
                    fp = assets_dir / fname
                    if fp.is_file():
                        assets.append({"path": rel_url, "file": fname, "bytes": fp.stat().st_size})
                self._send(
                    200,
                    {
                        "version": digest,
                        "html_bytes": len(html_bytes),
                        "assets": assets,
                        "apk": modules.apk_version_info(),
                    },
                    headers={"Cache-Control": "no-store"},
                )
            elif p == "/":
                page = Path(__file__).with_name("assets") / "dashboard.html"
                self._send(200, raw=page.read_bytes(), ctype="text/html; charset=utf-8")
            elif p in ("/manifest.json", "/assets/manifest.json"):
                manifest = Path(__file__).with_name("assets") / "manifest.json"
                self._send(200, raw=manifest.read_bytes(),
                           ctype="application/manifest+json",
                           headers={"Cache-Control": "no-cache"})
            elif p in ("/sw.js", "/assets/sw.js"):
                sw = Path(__file__).with_name("assets") / "sw.js"
                self._send(200, raw=sw.read_bytes(),
                           ctype="application/javascript",
                           headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"})
            elif p == "/favicon.ico":
                ico = Path(__file__).with_name("assets") / "minillama.ico"
                self._send(200, raw=ico.read_bytes(), ctype="image/x-icon",
                           headers={"Cache-Control": "public, max-age=86400"})
            elif p == "/apple-touch-icon.png":
                icon = Path(__file__).with_name("assets") / "apple-touch-icon.png"
                self._send(200, raw=icon.read_bytes(), ctype="image/png",
                           headers={"Cache-Control": "public, max-age=86400"})
            elif p in (
                "/assets/minillama.png",
                "/assets/icon-192.png",
                "/assets/icon-512.png",
                "/assets/icon-maskable-512.png",
                "/assets/apple-touch-icon.png",
            ):
                logo = Path(__file__).with_name("assets") / p.rsplit("/", 1)[-1]
                self._send(200, raw=logo.read_bytes(), ctype="image/png",
                           headers={"Cache-Control": "public, max-age=86400"})
            elif p == "/minillama/lan":
                from . import lan
                self._send(200, lan.status_payload(include_secrets=True))
            elif p == "/minillama/lan/code":
                if self._guard_control():
                    from . import lan
                    self._send(200, lan.pairing_code(refresh=self._query_flag(parsed_url.query, "refresh")))
            elif p == "/minillama/lan/ca.crt":
                from . import tls
                if not tls.available():
                    self._err(404, "TLS certificate support is unavailable")
                else:
                    self._send(
                        200,
                        raw=tls.ca_cert_bytes(),
                        ctype="application/x-x509-ca-cert",
                        headers={"Content-Disposition": 'attachment; filename="MiniLlama-Local-CA.crt"'},
                    )
            elif p == "/minillama/lan/qr":
                from . import lan
                if not lan.is_enabled():
                    self._err(404, "LAN mode is off")
                else:
                    use_https = self._query_flag(parsed_url.query, "https")
                    url = lan.https_phone_url(include_token=True) if use_https else lan.phone_url(include_token=True)
                    if not url:
                        self._err(500, "no LAN IPv4 address was found")
                    else:
                        self._send(200, raw=lan.qr_png(url), ctype="image/png")
            elif p.startswith("/api/media/uploads/"):
                from . import media
                uid = p.rsplit("/", 1)[-1]
                path = media.get_upload(uid)
                self._send_file(path, self._media_ctype(path, audio_webm=True))
            elif p == "/api/media/gallery":
                from . import media
                qs = parse_qs(parsed_url.query)
                kind = (qs.get("kind") or qs.get("type") or [None])[0]
                raw_limit = (qs.get("limit") or ["60"])[0]
                try:
                    limit = int(raw_limit)
                except (TypeError, ValueError):
                    limit = 60
                self._send(200, {"items": media.list_gallery(kind=kind, limit=limit)})
            elif p.startswith("/api/media/gallery/"):
                from . import media
                uid = p.rsplit("/", 1)[-1]
                path = media.gallery_file(uid)
                self._send_file(path, self._media_ctype(path))
            elif p == "/api/media/prompts":
                from . import prompts
                qs = parse_qs(parsed_url.query)
                kind = (qs.get("kind") or qs.get("type") or [None])[0]
                self._send(200, prompts.list_prompts(kind))
            elif p == "/api/media/models":
                from . import media
                qs = parse_qs(parsed_url.query)
                kind = (qs.get("type") or qs.get("kind") or [None])[0]
                self._send(200, media.models_payload(kind))
            elif p == "/api/media/jobs":
                from . import media
                self._send(200, {"jobs": [media._public_job(j) for j in media.list_jobs()]})
            elif p.startswith("/api/media/jobs/"):
                from . import media
                parts = p.split("/")
                # /api/media/jobs/<id> or /api/media/jobs/<id>/files/<n>
                if len(parts) >= 5:
                    job = media.get_job(parts[4])
                    if not job:
                        self._err(404, "unknown job")
                    elif len(parts) >= 7 and parts[5] == "files":
                        path = media.job_file(parts[4], int(parts[6]))
                        self._send_file(path, self._media_ctype(path))
                    else:
                        self._send(200, media._public_job(job))
                else:
                    self._err(404, "not found")
            elif p.startswith("/api/media/batches/"):
                from . import media
                parts = p.split("/")
                # /api/media/batches/<id> or /api/media/batches/<id>/items/<i>/files/<f>
                if len(parts) >= 5:
                    batch = media.get_batch(parts[4])
                    if not batch:
                        self._err(404, "unknown batch")
                    elif len(parts) >= 9 and parts[5] == "items" and parts[7] == "files":
                        path = media.batch_file(parts[4], int(parts[6]), int(parts[8]))
                        self._send_file(path, self._media_ctype(path))
                    else:
                        self._send(200, media._public_batch(batch))
                else:
                    self._err(404, "not found")
            elif p == "/api/modules":
                if self._guard_control():
                    from . import modules
                    self._send(200, {"modules": modules.list_modules(), "install": modules.install_status()})
            elif p == "/api/modules/install-status":
                if self._guard_control():
                    from . import modules
                    self._send(200, modules.install_status())
            elif p == "/api/android/build-status":
                if self._guard_control():
                    from . import modules
                    self._send(200, modules.apk_build_status())
            elif p == "/api/android/apk-version":
                from . import modules
                self._send(200, modules.apk_version_info(), headers={"Cache-Control": "no-store"})
            elif p == "/api/android/crash-logs":
                if self._guard_control():
                    qs = parse_qs(parsed_url.query)
                    try:
                        lim = int((qs.get("limit") or ["15"])[0] or 15)
                    except ValueError:
                        lim = 15
                    self._send(200, _list_android_crash_reports(limit=lim))
            elif p == "/api/android/pc-models":
                self._send(200, _pc_transfer_catalog())
            elif p == "/api/android/pc-models/download":
                try:
                    target, fname = _resolve_pc_transfer_file(parse_qs(parsed_url.query))
                except FileNotFoundError as exc:
                    self._err(404, str(exc))
                except Exception as exc:  # noqa: BLE001
                    self._err(500, f"PC model conversion failed: {exc}")
                else:
                    safe_fn = fname.replace('"', "")
                    self._send_file(
                        target,
                        "application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{safe_fn}"'},
                    )
            elif p == "/api/android/minillama.apk":
                from . import modules
                apk = modules.android_apk_path()
                if apk.is_file():
                    self._send_file(
                        apk,
                        "application/vnd.android.package-archive",
                        headers={"Content-Disposition": 'attachment; filename="MiniLlama.apk"'},
                    )
                else:
                    self._err(404, "MiniLlama.apk has not been built yet")
            elif p == "/api/media/pull-status":
                if self._guard_control():
                    from . import media_puller
                    self._send(200, media_puller.media_pull_status())
            elif p == "/api/media/civitai/search":
                if self._guard_control():
                    from . import media_puller
                    qs = parse_qs(parsed_url.query)
                    q = (qs.get("q") or qs.get("query") or [""])[0]
                    mt = (qs.get("type") or [None])[0]
                    cat = (qs.get("category") or [None])[0]
                    bm = (qs.get("base_model") or [None])[0]
                    lim = int((qs.get("limit") or ["12"])[0] or 12)
                    self._send(200, {"items": media_puller.search_civitai(q, model_type=mt, category=cat, base_model=bm, limit=lim)})
            elif p == "/api/media/hf/search":
                if self._guard_control():
                    from . import media_puller
                    qs = parse_qs(parsed_url.query)
                    q = (qs.get("q") or qs.get("query") or [""])[0]
                    mt = (qs.get("type") or [None])[0]
                    cat = (qs.get("category") or [None])[0]
                    lim = int((qs.get("limit") or ["12"])[0] or 12)
                    self._send(200, {"items": media_puller.search_huggingface(q, category=cat, model_type=mt, limit=lim)})
            elif p == "/api/media/hf/files":
                if self._guard_control():
                    from . import media_puller
                    qs = parse_qs(parsed_url.query)
                    repo = (qs.get("repo") or qs.get("id") or [""])[0]
                    mt = (qs.get("type") or [None])[0]
                    cat = (qs.get("category") or [None])[0]
                    self._send(200, {"repo": repo, "files": media_puller.list_huggingface_files(repo, category=cat, model_type=mt)})
            elif p == "/api/media/presets":
                if self._guard_control():
                    from . import media_puller
                    qs = parse_qs(parsed_url.query)
                    cat = (qs.get("category") or [None])[0]
                    self._send(200, {"presets": media_puller.get_presets(category=cat)})
            elif p == "/api/recommendations":
                from . import recommendations
                qs = parse_qs(parsed_url.query)
                raw_vram = (qs.get("vram_gb") or [None])[0]
                vram_override = None
                if raw_vram is not None:
                    try:
                        vram_override = float(raw_vram)
                    except ValueError:
                        vram_override = None
                refresh = self._query_flag(parsed_url.query, "refresh")
                self._send(200, recommendations.get_recommendations(vram_gb=vram_override, refresh=refresh))
            elif p == "/api/providers":
                if self._guard_control():
                    from . import providers
                    self._send(200, {
                        "providers": providers.list_providers(include_secrets=False),
                        "models": providers.all_selectable_models(),
                    })
            elif p == "/api/mcp/servers":
                if self._guard_control():
                    from . import mcp_client
                    self._send(200, {"servers": mcp_client.list_servers()})
            elif p == "/api/extensions":
                if self._guard_control():
                    from . import extensions
                    qs = parse_qs(parsed_url.query)
                    ws = (qs.get("workspace") or [None])[0]
                    self._send(200, extensions.extensions_summary(workspace=ws))
            elif p == "/api/version":
                self._send(200, {"version": _cfg().get("ollama_compat_version", OLLAMA_COMPAT_VERSION)})
            elif p == "/api/tags":
                self._send(200, {"models": [ollama_model_entry(m) for m in models.list_models()]})
            elif p == "/api/ps":
                self._send(200, self._ollama_ps())
            elif p in ("/v1/models", "/models"):
                self._send(200, {"object": "list", "data": [
                    {"id": m.name, "object": "model", "created": int(Path(m.path).stat().st_mtime),
                     "owned_by": "minillama"} for m in models.list_models()]})
            elif p == "/minillama/ps":
                if self._guard_control():
                    self._send(200, self.mgr.ps())
            elif p == "/minillama/models":
                if self._guard_control():
                    self._send(200, {"models": [
                        {"name": m.name, "arch": m.arch, "max_ctx": m.max_ctx, "size": m.size,
                         "is_moe": m.is_moe, "mmproj": bool(m.mmproj),
                         "loop": (m.extra or {}).get("loop")} for m in models.list_models()
                    ]})
            elif p == "/minillama/models/pull-status":
                if self._guard_control():
                    from . import puller
                    self._send(200, puller.pull_status())
            elif p == "/minillama/engines":
                if self._guard_control():
                    from . import engine
                    self._send(200, {"current": engine.current(), "installed": engine.installed_versions(), "keep": 2})
            elif p == "/minillama/engines/all":
                if self._guard_control():
                    from . import engines
                    online = self._query_flag(parsed_url.query, "online")
                    self._send(200, {
                        "engines": engines.all_status(online=online),
                        "auto_update": engines.auto_update_mode(),
                        "update": engines.update_state(),
                    })
            elif p == "/minillama/engines/update-status":
                if self._guard_control():
                    from . import engines
                    self._send(200, engines.update_state())
            elif p == "/minillama/boot":
                if self._guard_control():
                    self._send(200, _boot_payload())
            elif p == "/minillama/stats":
                if self._guard_control():
                    model = (parse_qs(urlparse(self.path).query).get("model") or [None])[0]
                    if not model:
                        model = self.mgr.info.name if self.mgr.info else None
                    self._send(200, _stats_payload(model))
            elif p == "/minillama/notices":
                if self._guard_control():
                    b = _boot()
                    self._send(200, {"notices": b.notices() if b is not None else []})
            elif p == "/minillama/engine-question":
                if self._guard_control():
                    qs = parse_qs(urlparse(self.path).query)
                    name = (qs.get("model") or [None])[0]
                    if not name:
                        name = self.mgr.info.name if self.mgr.info else None
                    if not name:
                        self._send(200, None)
                    else:
                        self._send(200, _question_payload(models.resolve(name)))
            elif p == "/minillama/tune-question":
                if self._guard_control():
                    qs = parse_qs(urlparse(self.path).query)
                    name = (qs.get("model") or [None])[0]
                    info = None
                    if name:
                        info = models.resolve(name)
                    elif self.mgr.info:
                        info = self.mgr.info
                    self._send(200, _tune_question_payload(info))
            elif p == "/minillama/update-status":
                if self._guard_control():
                    self._send(200, _engine_update_status())
            elif p == "/minillama/performance":
                if self._guard_control():
                    profile = performance.selected_profile()
                    port = self.mgr.port if self.mgr._alive() else None
                    self._send(200, {**performance.telemetry(port), "profile": profile,
                                     "history": performance.read_history(),
                                 "autotune": _autotune_status(),
                                     "running": self.mgr._alive(),
                                     "speculative": (self.mgr.plan.note or "No speculative model detected")
                                         if self.mgr._alive() and self.mgr.plan else None,
                                     "speculative_active": bool(self.mgr._alive() and self.mgr.plan and self.mgr.plan.args),
                                     "actual_profile": self.mgr.performance_profile if self.mgr._alive() else None,
                                     "loop_placement": self.mgr.loop_plan.to_dict() if self.mgr._alive() else None,
                                     "tuning": {"threads": _cfg().get("threads"),
                                                "threads_batch": _cfg().get("threads_batch"),
                                                "batch_size": _cfg().get("batch_size"),
                                                "ubatch_size": _cfg().get("ubatch_size"),
                                                "cache_reuse": _cfg().get("cache_reuse", 0),
                                                "speculation_mode": _cfg().get("speculation_mode", "auto"),
                                                "backend_sampling": _cfg().get("backend_sampling", False),
                                                "process_priority": _cfg().get("process_priority", "normal"),
                                                "numa_mode": _cfg().get("numa_mode", "auto"),
                                                "loop_gpu_placement": _cfg().get("loop_gpu_placement", "auto")}})
            elif p.startswith("/v1/"):
                self._proxy_v1(p, None)
            else:
                self._err(404, "not found")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ssl.SSLEOFError):
            pass
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def do_POST(self):
        p = urlparse(self.path).path.rstrip("/")
        try:
            if not self._authorize():
                return
            ctype = (self.headers.get("Content-Type") or "").lower()
            if p == "/api/media/upload":
                from . import media
                parsed = self._multipart()
                item = next((f for f in parsed["files"] if f.get("data")), None)
                if not item:
                    raise ValueError("multipart body needs an image file")
                self._send(201, media.save_upload_bytes(item["data"], item.get("filename") or "upload.png"))
                return
            if p == "/api/media/upload-audio":
                from . import media
                parsed = self._multipart(limit=media.MAX_AUDIO_UPLOAD + 1024 * 1024)
                item = next((f for f in parsed["files"] if f.get("data")), None)
                if not item:
                    raise ValueError("multipart body needs an audio file")
                self._send(201, media.save_audio_upload_bytes(item["data"], item.get("filename") or "upload.mp3"))
                return
            if p == "/api/media/extract-prompt" and "multipart/form-data" in ctype:
                from . import media, prompts
                parsed = self._multipart()
                item = next((f for f in parsed["files"] if f.get("data")), None)
                if not item:
                    raise ValueError("multipart body needs an image file")
                if not media.sniff_image_type(item["data"]):
                    raise media.UnsupportedImage("only PNG, JPEG, and WebP images are accepted")
                self._send(200, prompts.extract_image_prompt(item["data"]))
                return
            if p == "/api/media/generate" and "multipart/form-data" in ctype:
                from . import media
                parsed = self._multipart()
                body = dict(parsed["fields"])
                if "params" in body and isinstance(body["params"], str):
                    try:
                        body["params"] = json.loads(body["params"])
                    except ValueError:
                        pass
                if parsed["files"]:
                    item = parsed["files"][0]
                    uploaded = media.save_upload_bytes(item["data"], item.get("filename") or "upload.png")
                    body["image_id"] = uploaded["id"]
                self._send(202, media.start_job(self.mgr, body))
                return
            if p == "/api/android/pc-models/upload":
                if not self._guard_control():
                    return
                try:
                    dest_path, kind = _resolve_pc_upload_dest(parse_qs(urlparse(self.path).query))
                except ValueError as exc:
                    self._err(400, str(exc))
                    return
                raw_len = self.headers.get("Content-Length")
                try:
                    content_len = int(raw_len) if raw_len is not None else -1
                except ValueError:
                    content_len = -1
                if content_len <= 0:
                    self._err(400, "Content-Length > 0 required for model upload")
                    return
                free_bytes = shutil.disk_usage(dest_path.parent).free
                if free_bytes < content_len + (32 << 20):
                    self._err(507, f"Insufficient free disk space on PC in {dest_path.parent}")
                    return
                part_path = dest_path.with_name(dest_path.name + ".part")
                written = 0
                try:
                    with part_path.open("wb") as fh:
                        remaining = content_len
                        while remaining > 0:
                            buf = self.rfile.read(min(1048576, remaining))
                            if not buf:
                                raise EOFError("Client disconnected before upload completed")
                            fh.write(buf)
                            written += len(buf)
                            remaining -= len(buf)
                    os.replace(part_path, dest_path)
                except Exception:
                    try:
                        if part_path.exists():
                            part_path.unlink()
                    except OSError:
                        pass
                    raise
                self._send(201, {
                    "ok": True,
                    "kind": kind,
                    "filename": dest_path.name,
                    "path": str(dest_path),
                    "size_bytes": written,
                })
                return
            body = self._body()
            if p == "/minillama/lan/pair":
                from . import lan
                tok = lan.verify_pairing_code(str(body.get("code") or ""))
                if not tok:
                    self._err(401, "Invalid or expired pairing code")
                    return
                self._set_cookie = lan.cookie_header(tok)
                self._send(200, {
                    "ok": True,
                    "expires_at": lan.token_expires_at(),
                    "rotation": lan.rotation_mode(),
                })
                return
            if p == "/api/media/generate":
                from . import media
                self._send(202, media.start_job(self.mgr, body))
            elif p == "/api/media/batch":
                if self._guard_control():
                    from . import media
                    self._send(202, media.start_batch(self.mgr, body))
            elif p == "/api/media/prompts":
                if self._guard_control():
                    from . import prompts
                    self._send(201, prompts.save_prompt(body))
            elif p == "/api/media/extract-prompt":
                from . import media, prompts
                if body.get("gallery_id"):
                    path = media.gallery_file(str(body["gallery_id"]))
                elif body.get("upload_id") or body.get("image_id"):
                    path = media.get_upload(str(body.get("upload_id") or body.get("image_id")))
                elif body.get("job_id") is not None:
                    path = media.job_file(str(body["job_id"]), int(body.get("index") or 0))
                else:
                    raise ValueError("extract-prompt requires an image upload, gallery_id, upload_id, or job_id")
                self._send(200, prompts.extract_image_prompt(path))
            elif p == "/api/modules/install":
                if self._guard_control():
                    from . import modules
                    self._send(202, modules.start_install(
                        str(body.get("module") or ""),
                        consent=bool(body.get("consent")),
                        force=bool(body.get("force")),
                    ))
            elif p == "/api/android/build-apk":
                if self._guard_control():
                    from . import modules
                    self._send(202, modules.start_apk_build(clean=bool(body.get("clean"))))
            elif p == "/api/android/crash-logs":
                if self._guard_control():
                    self._send(201, _save_android_crash_report(body))
            elif p == "/api/media/pull":
                if self._guard_control():
                    from . import media_puller
                    self._send(202, media_puller.start_media_pull(
                        str(body.get("source") or body.get("url") or ""),
                        target_type=body.get("target_type") or body.get("type"),
                        filename=body.get("filename"),
                        api_key=body.get("api_key"),
                        category=body.get("category"),
                        hf_token=body.get("hf_token"),
                    ))
            elif p == "/api/providers":
                if self._guard_control():
                    from . import providers
                    self._send(200, providers.upsert_provider(body))
            elif p == "/api/mcp/servers":
                if self._guard_control():
                    from . import mcp_client
                    self._send(201, mcp_client.upsert_server(body))
            elif p.startswith("/api/mcp/servers/") and p.endswith("/refresh"):
                if self._guard_control():
                    from . import mcp_client
                    sid = p.split("/")[4]
                    self._send(200, mcp_client.refresh_server(sid))
            elif p == "/api/extensions/import":
                if self._guard_control():
                    from . import extensions
                    self._send(200, extensions.import_from_harnesses(workspace=body.get("workspace")))
            elif p.startswith("/minillama/"):
                if self._guard_control():
                    self._control(p, body)
            elif p == "/api/chat":
                self._ollama_chat(body)
            elif p == "/api/generate":
                self._ollama_generate(body)
            elif p == "/api/show":
                self._ollama_show(body)
            elif p == "/v1/images/generations":
                self._openai_image_generation(body)
            elif p.startswith("/v1/"):
                self._proxy_v1(p, body)
            else:
                self._err(404, "not found")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ssl.SSLEOFError):
            pass
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def do_DELETE(self):
        p = urlparse(self.path).path.rstrip("/")
        try:
            if not self._authorize():
                return
            if p.startswith("/api/media/gallery/"):
                if not self._guard_control():
                    return
                from . import media
                uid = p.rsplit("/", 1)[-1]
                self._send(200, media.delete_gallery_file(uid))
                return
            if p.startswith("/api/media/prompts/"):
                if not self._guard_control():
                    return
                from . import prompts
                pid = p.rsplit("/", 1)[-1]
                self._send(200, prompts.delete_prompt(pid))
                return
            if p.startswith("/api/providers/"):
                if not self._guard_control():
                    return
                from . import providers
                pid = p.rsplit("/", 1)[-1]
                self._send(200, providers.delete_provider(pid))
                return
            if p.startswith("/api/mcp/servers/"):
                if not self._guard_control():
                    return
                from . import mcp_client
                sid = p.rsplit("/", 1)[-1]
                self._send(200, mcp_client.delete_server(sid))
                return
            self._err(405, "method not allowed")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ssl.SSLEOFError):
            pass
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    do_PUT = lambda self: self._err(405, "method not allowed")

    def _fail(self, e: Exception):
        code = 404 if isinstance(e, KeyError) else 400 if isinstance(e, (ValueError, NoModel)) else 500
        code = getattr(e, "http_status", None) or code
        msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
        _log().warning("request failed: %s", msg)
        try:
            self._err(code, msg)
        except OSError:
            pass

    # -- control
    def _control(self, p, body):
        m = self.mgr
        if p == "/minillama/lan":
            from . import lan
            rotation = body.get("rotation")
            if "enabled" in body or "on" in body or "lan_mode" in body:
                raw = body.get("enabled", body.get("on", body.get("lan_mode")))
                if isinstance(raw, str):
                    raw = raw.strip().lower() in ("1", "true", "yes", "y", "on")
                rotate = body.get("rotate_token") or body.get("rotate")
                if isinstance(rotate, str):
                    rotate = rotate.strip().lower() in ("1", "true", "yes", "y")
                result = lan.set_enabled(bool(raw), rotate_token=bool(rotate), rotation=rotation)
                schedule_rebind()
                self._send(200, result)
            elif rotation is not None:
                lan.set_rotation(rotation)
                self._send(200, lan.status_payload(include_secrets=True))
            else:
                self._send(200, lan.status_payload(include_secrets=True))
        elif p == "/minillama/engines/update":
            from . import engines
            engine_id = str(body.get("engine") or "all")
            self._send(202, engines.start_update(engine_id))
        elif p == "/minillama/engines/auto-update":
            from . import engines
            mode = engines.set_auto_update(body.get("mode"))
            self._send(200, {"mode": mode})
        elif p == "/minillama/models/pull":
            from . import puller
            spec = str(body.get("spec") or "")
            mmproj = bool(body.get("mmproj", True))
            self._send(202, puller.start_pull(spec, mmproj=mmproj))
        elif p == "/minillama/web-search":
            from . import websearch
            query = str(body.get("query") or "").strip()
            if not query:
                raise ValueError("query is required")
            max_results = int(body.get("max_results") or 5)
            self._send(200, {"query": query, "results": websearch.search(query, max_results=max_results)})
        elif p == "/minillama/load":
            self._send(200, m.load(body.get("model", ""), body.get("ctx") or None))
        elif p == "/minillama/unload":
            self._send(200, m.unload())
        elif p == "/minillama/restart":
            self._send(200, m.restart())
        elif p == "/minillama/engine-answer":
            model = body.get("model") or (m.info.name if m.info else "")
            engine_id = body.get("engine") or body.get("engine_id") or ""
            yes = body.get("yes")
            if isinstance(yes, str):
                yes = yes.strip().lower() in ("1", "true", "yes", "y")
            if not model or not engine_id or yes is None:
                raise ValueError("engine-answer needs model, engine and yes")
            result = m.answer_engine(str(model), str(engine_id), bool(yes))
            self._send(202 if yes else 200, result)
        elif p == "/minillama/tune-answer":
            model = body.get("model") or ""
            if not model:
                q = _tune_question_payload(m.info if m.info else None)
                model = (q or {}).get("model") or (m.info.name if m.info else "")
            yes = body.get("yes")
            if isinstance(yes, str):
                yes = yes.strip().lower() in ("1", "true", "yes", "y")
            if not model or yes is None:
                raise ValueError("tune-answer needs model and yes")
            result = answer_tune(m, str(model), bool(yes))
            self._send(200, result)
        elif p == "/minillama/notify":
            m._say(str(body.get("text", ""))[:300])
            self._send(200, {"ok": True})
        elif p == "/minillama/update":
            self._send(202, _start_engine_update())
        elif p == "/minillama/performance":
            if _autotune_status().get("state") in ("starting", "running"):
                raise ValueError("Auto-Tune is running; wait for it to finish before changing performance settings")
            profile = str(body.get("profile") or "").lower()
            if profile not in performance.PROFILES:
                raise ValueError("profile must be turbo, balanced or ram_safe")
            changes = {"performance_profile": profile}
            if "speculation_mode" in body:
                mode = str(body["speculation_mode"] or "auto").lower()
                allowed = {"auto", "off", "ngram-mod", "ngram-cache", "ngram-simple"}
                if mode not in allowed:
                    raise ValueError(f"speculation_mode must be one of {', '.join(sorted(allowed))}")
                changes["speculation_mode"] = mode
            if "backend_sampling" in body:
                if not isinstance(body["backend_sampling"], bool):
                    raise ValueError("backend_sampling must be true or false")
                changes["backend_sampling"] = body["backend_sampling"]
            if "process_priority" in body:
                priority = str(body["process_priority"] or "normal").lower()
                if priority not in ("normal", "high"):
                    raise ValueError("process_priority must be normal or high")
                changes["process_priority"] = priority
            if "numa_mode" in body:
                numa = str(body["numa_mode"] or "auto").lower()
                if numa not in ("auto", "distribute", "isolate"):
                    raise ValueError("numa_mode must be auto, distribute or isolate")
                changes["numa_mode"] = numa
            if "loop_gpu_placement" in body:
                loop_gpu = str(body["loop_gpu_placement"] or "auto").lower()
                if loop_gpu not in ("auto", "off"):
                    raise ValueError("loop_gpu_placement must be auto or off")
                changes["loop_gpu_placement"] = loop_gpu
            ranges = {"threads": (1, 256), "threads_batch": (1, 256),
                      "batch_size": (32, 32768), "ubatch_size": (16, 8192),
                      "cache_reuse": (32, 4096)}
            for key, (low, high) in ranges.items():
                if key not in body:
                    continue
                value = body[key]
                if value in (None, "", 0, "0"):
                    changes[key] = 0 if key == "cache_reuse" else None
                    continue
                try:
                    number = int(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{key} must be a whole number") from None
                if not low <= number <= high:
                    raise ValueError(f"{key} must be between {low} and {high}")
                changes[key] = number
            config.update(**changes)
            m.performance_profile = profile
            result = m.restart() if m._alive() else m.ps()
            self._send(200, {**result, "configured_profile": profile,
                             "restarted": bool(result.get("running"))})
        elif p == "/minillama/benchmark":
            if not m._alive() or not m.info:
                raise NoModel("load a model before running a benchmark")
            # Acquire the manager's exclusive gate so the benchmark does not
            # compete with an in-flight user request or another benchmark.
            m._begin("benchmarking")
            try:
                result = performance.benchmark(m.port or internal_port(), m.info.name,
                                               m.performance_profile, body.get("tokens", 128),
                                               body.get("workload", "general"))
            finally:
                m._end()
            self._send(200, result)
        elif p == "/minillama/autotune":
            if not m._alive() or not m.info:
                raise NoModel("load a model before running Auto-Tune")
            self._send(202, _start_autotune(m))
        elif p == "/minillama/stop":
            r = m.unload()
            self._send(200, {"stopped": True, **{k: r[k] for k in ("state",)}})
            if self.on_stop:
                threading.Thread(target=self.on_stop, daemon=True).start()
        else:
            self._err(404, "unknown control endpoint")

    def _openai_image_generation(self, body: dict):
        """Handle OpenAI-compatible POST /v1/images/generations via media.start_job."""
        if not isinstance(body, dict):
            raise ValueError("JSON object body is required")
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        response_format = str(body.get("response_format") or "b64_json").strip().lower()
        if response_format not in ("b64_json", "url"):
            raise ValueError("response_format must be b64_json or url")
        try:
            count = int(body.get("n") or 1)
        except (TypeError, ValueError) as exc:
            raise ValueError("n must be an integer") from exc
        if count < 1 or count > 4:
            raise ValueError("n must be between 1 and 4")

        params: dict = {}
        size = str(body.get("size") or "").strip().lower()
        if size and "x" in size:
            w_s, _, h_s = size.partition("x")
            try:
                w, h = int(w_s), int(h_s)
            except ValueError as exc:
                raise ValueError("size must be WIDTHxHEIGHT") from exc
            if w <= 0 or h <= 0:
                raise ValueError("size dimensions must be positive")
            params["width"] = w
            params["height"] = h
        for key in ("steps", "cfg", "seed"):
            if body.get(key) is not None:
                params[key] = body[key]

        job_body: dict = {"type": "image", "prompt": prompt}
        if body.get("model"):
            job_body["model"] = body["model"]
        if body.get("negative"):
            job_body["negative"] = body["negative"]
        if body.get("loras") is not None:
            job_body["loras"] = body["loras"]
        if params:
            job_body["params"] = params

        from . import media

        data: list[dict] = []
        deadline = time.time() + 300.0
        while len(data) < count:
            job = media.start_job(self.mgr, dict(job_body))
            job_id = job["id"]
            started = time.time()
            cur = job
            while time.time() < deadline:
                cur = media.get_job(job_id) or cur
                status = cur.get("status")
                if status == "done":
                    break
                if status == "error":
                    raise RuntimeError(cur.get("error") or "image generation failed")
                time.sleep(0.05 if (time.time() - started) < 2.0 else 0.2)
            if cur.get("status") != "done":
                raise RuntimeError("image generation timed out")
            files = cur.get("files") or []
            if not files:
                raise RuntimeError("image generation produced no files")
            for idx, fpath in enumerate(files):
                if response_format == "url":
                    data.append({"url": f"/api/media/jobs/{job_id}/files/{idx}"})
                else:
                    b64 = base64.b64encode(Path(fpath).read_bytes()).decode("ascii")
                    data.append({"b64_json": b64})
                if len(data) >= count:
                    break

        self._send(200, {"created": int(time.time()), "data": data})

    # -- /v1 passthrough
    def _proxy_v1(self, path, body):
        model = (body or {}).get("model") if isinstance(body, dict) else None
        stream = bool((body or {}).get("stream")) if isinstance(body, dict) else False
        if path == "/v1/chat/completions" and isinstance(body, dict) and model:
            from . import providers
            prov_id, _mname = providers.parse_model_ref(str(model))
            if prov_id != "local":
                msgs = list(body.get("messages") or [])
                temp = float(body.get("temperature", 0.7))
                max_tok = int(body.get("max_tokens") or 0)
                tools = body.get("tools") or None
                if stream:
                    self._stream_start("text/event-stream; charset=utf-8")
                    for ev in providers.stream_chat(str(model), msgs, mgr=self.mgr, tools=tools, temperature=temp, max_tokens=max_tok):
                        delta: dict = {}
                        if ev.get("type") == "text":
                            delta["content"] = ev["text"]
                        elif ev.get("type") == "reasoning":
                            delta["reasoning_content"] = ev["text"]
                        elif ev.get("type") == "tool_call":
                            delta["tool_calls"] = [{"index": 0, "id": ev["id"], "type": "function", "function": {"name": ev["name"], "arguments": json.dumps(ev.get("arguments") or {})}}]
                        if delta:
                            chunk = {"id": "chatcmpl-cloud", "object": "chat.completion.chunk", "model": str(model), "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                            self._write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self._write(b"data: [DONE]\n\n")
                    return
                text_parts: list[str] = []
                for ev in providers.stream_chat(str(model), msgs, mgr=self.mgr, tools=tools, temperature=temp, max_tokens=max_tok):
                    if ev.get("type") == "text":
                        text_parts.append(ev["text"])
                self._send(200, {
                    "id": "chatcmpl-cloud",
                    "object": "chat.completion",
                    "model": str(model),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text_parts)}, "finish_reason": "stop"}],
                })
                return
        with Call(self.mgr, model, self.path, body or {}, "POST" if body is not None else "GET") as c:
            r = c.resp
            ctype = r.getheader("Content-Type", "application/json")
            if stream and r.status == 200:
                self._stream_start(ctype)
                buf = b""
                while True:
                    chunk = r.read1(8192)
                    if not chunk:
                        break
                    self._write(chunk)
                    buf += chunk
                    *lines, buf = buf.split(b"\n")
                    for line in lines:
                        if line.startswith(b"data:") and (b'"usage"' in line or b'"timings"' in line):
                            try:
                                c.note_usage(json.loads(line[5:]))
                            except ValueError:
                                pass
            else:
                data = r.read()
                if r.status == 200:
                    try:
                        c.note_usage(json.loads(data))
                    except ValueError:
                        pass
                self.send_response(r.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
        self._after_keep_alive(body)

    def _after_keep_alive(self, body):
        if isinstance(body, dict) and body.get("keep_alive") in (0, "0", "0s", "0m"):
            threading.Thread(target=self.mgr.unload, daemon=True).start()

    # -- Ollama API
    def _ollama_ps(self):
        ps = self.mgr.ps()
        if not ps["running"]:
            return {"models": []}
        gp = sum(g["used_mb"] for g in ps["gpus"]) * 1024 * 1024
        return {"models": [{"name": ps["model"], "model": ps["model"], "size": ps["size"], "digest": "",
                            "details": {"format": "gguf", "family": ps["arch"]},
                            "expires_at": "2100-01-01T00:00:00Z", "size_vram": gp,
                            "context_length": ps["ctx"]}]}

    def _ollama_show(self, body):
        m = models.resolve(body.get("model") or body.get("name") or "")
        caps = ["completion"] + (["vision"] if m.mmproj else []) + ["tools"]
        self._send(200, {"modelfile": "", "parameters": "", "template": "", "details": ollama_model_entry(m)["details"],
                         "model_info": {"general.architecture": m.arch, f"{m.arch}.context_length": m.max_ctx,
                                        f"{m.arch}.block_count": m.n_layer},
                         "capabilities": caps})

    def _keepalive_only(self, body, kind) -> bool:
        """Empty request = load (or unload with keep_alive 0). Returns True if handled."""
        model = body.get("model") or ""
        if kind == "chat" and body.get("messages"):
            return False
        if kind == "generate" and body.get("prompt"):
            return False
        if body.get("keep_alive") in (0, "0", "0s", "0m"):
            if self.mgr._alive() and model and self.mgr._match(model):
                self.mgr.unload()
            reason = "unload"
        else:
            self.mgr.load(model or self.mgr._default_model())
            reason = "load"
        out = {"model": model, "created_at": _now(), "done": True, "done_reason": reason}
        if kind == "chat":
            out["message"] = {"role": "assistant", "content": ""}
        else:
            out["response"] = ""
        self._send(200, out)
        return True

    def _ollama_chat(self, body):
        if self._keepalive_only(body, "chat"):
            return
        payload = {"model": body.get("model"), "messages": [_to_openai_msg(m) for m in body["messages"]],
                   "stream": body.get("stream", True), **_ollama_common(body)}
        if body.get("tools"):
            payload["tools"] = body["tools"]
        self._ollama_run("/v1/chat/completions", payload, body, "chat")

    def _ollama_generate(self, body):
        if self._keepalive_only(body, "generate"):
            return
        stream = body.get("stream", True)
        common = _ollama_common(body)
        if body.get("raw"):
            payload = {"model": body.get("model"), "prompt": body.get("prompt", ""), "stream": stream, **common}
            self._ollama_run("/v1/completions", payload, body, "generate")
            return
        msgs = []
        if body.get("system"):
            msgs.append({"role": "system", "content": body["system"]})
        msgs.append(_to_openai_msg({"role": "user", "content": body.get("prompt", ""),
                                    "images": body.get("images")}))
        self._ollama_run("/v1/chat/completions",
                         {"model": body.get("model"), "messages": msgs, "stream": stream, **common}, body, "generate")

    def _ollama_run(self, path, payload, body, kind):
        stream = bool(payload.get("stream"))
        model = body.get("model")
        t0 = time.time()
        if stream:
            payload["stream_options"] = {"include_usage": True}
        with Call(self.mgr, model, path, payload) as c:
            r = c.resp
            if r.status != 200:
                data = r.read()
                self._err(r.status, data[:500].decode("utf-8", "replace"))
                return

            def piece(content="", thinking="", tcs=None, done=False, reason=None, extra=None):
                o = {"model": model, "created_at": _now()}
                if kind == "chat":
                    msg = {"role": "assistant", "content": content}
                    if thinking:
                        msg["thinking"] = thinking
                    if tcs:
                        msg["tool_calls"] = tcs
                    o["message"] = msg
                else:
                    o["response"] = content
                    if thinking:
                        o["thinking"] = thinking
                o["done"] = done
                if done:
                    o["done_reason"] = reason or "stop"
                    o.update(extra or {})
                return (json.dumps(o) + "\n").encode()

            if not stream:
                obj = json.loads(r.read())
                c.note_usage(obj)
                ch = (obj.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                text = msg.get("content") if "message" in ch else ch.get("text", "")
                final = json.loads(piece(text or "", msg.get("reasoning_content") or "",
                                         _tool_calls_to_ollama(msg.get("tool_calls") or []) or None,
                                         True, ch.get("finish_reason")))
                _durations(t0, final, obj.get("timings") or {}, obj.get("usage") or {})
                self._send(200, final)
            else:
                self._stream_start("application/x-ndjson")
                tcs: dict[int, dict] = {}
                reason, timings, usage = None, {}, {}
                for obj in c.sse():
                    if obj.get("usage"):
                        usage = obj["usage"]
                    if obj.get("timings"):
                        timings = obj["timings"]
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        txt = d.get("content") if "delta" in ch else ch.get("text")
                        think = d.get("reasoning_content") or ""
                        for t in d.get("tool_calls") or []:
                            slot = tcs.setdefault(t.get("index", 0), {"function": {"name": "", "arguments": ""}})
                            f = t.get("function") or {}
                            slot["function"]["name"] += f.get("name") or ""
                            slot["function"]["arguments"] += f.get("arguments") or ""
                        if txt or think:
                            self._write(piece(txt or "", think))
                        if ch.get("finish_reason"):
                            reason = ch["finish_reason"]
                final = json.loads(piece("", "", _tool_calls_to_ollama([tcs[k] for k in sorted(tcs)]) or None,
                                         True, "length" if reason == "length" else "stop"))
                self._write((json.dumps(_durations(t0, final, timings, usage)) + "\n").encode())
        self._after_keep_alive(body)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False   # fail loudly if the port is taken (never steal Ollama's port)


def make_server(mgr: Manager, host: str = "127.0.0.1", port: Optional[int] = None,
                on_stop=None, ssl_context=None) -> Server:
    from . import lan
    loopback = host in ("127.0.0.1", "localhost")
    lan_ok = host in ("0.0.0.0", "::") and lan.is_enabled()
    if not loopback and not lan_ok:
        raise ValueError("MiniLlama binds to 127.0.0.1 only")
    bind_host = "0.0.0.0" if lan_ok else "127.0.0.1"
    def _on_stop():
        try:
            from . import boot as boot_mod
            boot_mod.request_stop()
        except Exception:  # noqa: BLE001
            pass
        _flush_stats()
        if on_stop:
            on_stop()
    h = type("BoundHandler", (Handler,), {"mgr": mgr, "on_stop": staticmethod(_on_stop)})
    try:
        import atexit
        atexit.register(_flush_stats)
    except Exception:  # noqa: BLE001
        pass
    _schedule_support_refresh()
    srv = Server((bind_host, port if port is not None else public_port()), h)
    if ssl_context is not None:
        srv.socket = ssl_context.wrap_socket(srv.socket, server_side=True)
    return srv