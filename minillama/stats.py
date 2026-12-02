"""Per-model speed stats (Dev 2): peak and last generation / prompt tokens per second.

Saved in <data>/stats.json so peaks survive restarts. Feed it the llama.cpp
`timings` block (also what ik_llama.cpp and KoboldCpp's OpenAI API return) after
each reply; read it from the tray and dashboard.

    record(model, timings, engine="llamacpp") -> bool   True if this set a new peak
    peak(model)  -> {"gen_tps", "prompt_tps", "engine", "at", "last_tps", "runs"} | None
    peaks()      -> {model: same dict}
    fmt(tps)     -> "58.3 tok/s"
    reset(model=None)
Short replies (< MIN_TOKENS generated) don't count, so a 3-token answer can't
fake a peak.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from . import config

MIN_TOKENS = 16
_lock = threading.Lock()
_data: Optional[dict] = None
_dirty = 0
_last_save = 0.0


def _path() -> Path:
    return config.data_dir() / "stats.json"


def _load() -> dict:
    global _data
    if _data is None:
        try:
            d = json.loads(_path().read_text(encoding="utf-8"))
            _data = d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            _data = {}
    return _data


def _save(force: bool = False) -> None:
    global _dirty, _last_save
    if not force and _dirty < 10 and time.time() - _last_save < 30:
        return
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(_data or {}, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)
    _dirty, _last_save = 0, time.time()


def _num(v: Any) -> float:
    try:
        f = float(v)
        return f if f > 0 and f == f and f != float("inf") else 0.0
    except (TypeError, ValueError):
        return 0.0


def speeds(timings: dict | None) -> tuple[float, float, int]:
    """(generation tok/s, prompt tok/s, generated tokens) from a timings block."""
    t = timings or {}
    n = int(_num(t.get("predicted_n")))
    gen = _num(t.get("predicted_per_second"))
    if not gen and n and _num(t.get("predicted_ms")):
        gen = n / (_num(t["predicted_ms"]) / 1000.0)
    pn = int(_num(t.get("prompt_n")))
    prompt = _num(t.get("prompt_per_second"))
    if not prompt and pn and _num(t.get("prompt_ms")):
        prompt = pn / (_num(t["prompt_ms"]) / 1000.0)
    return gen, prompt, n


def record(model: str, timings: dict | None = None, *, engine: str = "llamacpp",
           tokens: int | None = None, seconds: float | None = None) -> bool:
    """Log one reply. Pass `timings`, or `tokens` + `seconds` when there is none."""
    global _dirty
    if timings:
        gen, prompt, n = speeds(timings)
    else:
        n = int(tokens or 0)
        gen, prompt = (n / seconds if n and seconds and seconds > 0 else 0.0), 0.0
    if not model or n < MIN_TOKENS or not gen:
        return False
    with _lock:
        d = _load().setdefault(model, {"gen_tps": 0.0, "prompt_tps": 0.0, "runs": 0})
        d["runs"] = int(d.get("runs", 0)) + 1
        d["last_tps"] = round(gen, 2)
        d["last_at"] = int(time.time())
        new = gen > float(d.get("gen_tps") or 0)
        if new:
            d.update(gen_tps=round(gen, 2), engine=engine, at=int(time.time()))
        if prompt > float(d.get("prompt_tps") or 0):
            d["prompt_tps"] = round(prompt, 2)
            new_prompt = True
        else:
            new_prompt = False
        _dirty += 1
        _save(force=new or new_prompt)
    return new


def peak(model: str) -> Optional[dict]:
    with _lock:
        d = _load().get(model)
        return dict(d) if d else None


def peaks() -> dict[str, dict]:
    with _lock:
        return {k: dict(v) for k, v in _load().items()}


def fmt(tps: float | None) -> str:
    return f"{tps:.1f} tok/s" if tps else "–"


def reset(model: str | None = None) -> None:
    global _data
    with _lock:
        _load()
        if model is None:
            _data = {}
        else:
            _data.pop(model, None)
        _save(force=True)


def flush() -> None:
    with _lock:
        if _data is not None:
            _save(force=True)
