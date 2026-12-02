"""Boot progress, splash window, and a short notification log.

The daemon boot path lives in daemon.py; server.make_server() drives this
state so a splash/tray title can show progress without editing daemon.py.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional

_LOCK = threading.Lock()
_BOOT: dict[str, Any] = {"percent": 0, "step": "Starting…", "ready": False, "timings": []}
_BOOT_STARTED_AT: float = 0.0
_NOTICES: list[dict[str, Any]] = []
_NOTIFIER: Optional[Callable[[str], None]] = None
_MAX_NOTICES = 40
_STOP = threading.Event()


def _in_tests() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in __import__("sys").modules


def _cfg() -> dict:
    try:
        from . import config
        return config.load() or {}
    except Exception:  # noqa: BLE001
        return {}


def toasts_enabled() -> bool:
    return _cfg().get("toasts", True) is not False


def splash_enabled() -> bool:
    return (not _in_tests()) and _cfg().get("boot_splash", True) is not False


def _fmt_eta(sec: float) -> str:
    s = max(1, int(round(sec)))
    if s < 60:
        return f"~{s}s"
    m, r = divmod(s, 60)
    return f"~{m}m {r:02d}s"


def snapshot() -> dict[str, Any]:
    with _LOCK:
        out = dict(_BOOT)
        started = _BOOT_STARTED_AT
    pct = int(out.get("percent") or 0)
    if not out.get("ready") and started and 5 <= pct < 100:
        elapsed = max(0.0, time.time() - float(started))
        if elapsed >= 0.8:
            rem = elapsed * (100.0 - pct) / float(pct)
            out["eta_seconds"] = int(round(rem))
            out["eta_text"] = _fmt_eta(rem)
    return out


def notices(limit: int = 20) -> list[dict[str, Any]]:
    with _LOCK:
        return list(_NOTICES[-limit:])


def is_ready() -> bool:
    return bool(snapshot().get("ready"))


def request_stop() -> None:
    """Abort the splash and let tray.run return so /minillama/stop can exit."""
    _STOP.set()


def shutting_down() -> bool:
    return _STOP.is_set()


def record_timing(step: str, seconds: float) -> None:
    item = {"step": step, "seconds": round(float(seconds), 3)}
    with _LOCK:
        _BOOT.setdefault("timings", []).append(item)


def set_notifier(fn: Optional[Callable[[str], None]]) -> None:
    global _NOTIFIER
    _NOTIFIER = fn


def set_boot(percent: int, step: str, ready: bool = False) -> None:
    global _BOOT_STARTED_AT
    percent = max(0, min(100, int(percent)))
    with _LOCK:
        if not ready and (percent <= 10 or _BOOT.get("ready") or _BOOT_STARTED_AT <= 0.0):
            _BOOT_STARTED_AT = time.time()
        _BOOT["percent"] = percent
        _BOOT["step"] = step
        _BOOT["ready"] = bool(ready) or percent >= 100
        if _BOOT["ready"]:
            _BOOT["percent"] = 100
            _BOOT_STARTED_AT = 0.0


def mark_ready(step: str = "Ready") -> None:
    set_boot(100, step, ready=True)


def append_notice(msg: str, level: str = "info") -> None:
    """Append to the in-app notification log only (no tray toast)."""
    text = (msg or "").strip()
    if not text:
        return
    item = {"t": time.time(), "text": text[:400], "level": level}
    with _LOCK:
        _NOTICES.append(item)
        del _NOTICES[:-_MAX_NOTICES]


def announce(msg: str, level: str = "info") -> None:
    """Append to the in-app log; show a tray toast unless toasts are muted."""
    text = (msg or "").strip()
    if not text:
        return
    append_notice(text, level)
    if toasts_enabled() and _NOTIFIER is not None:
        try:
            _NOTIFIER(text[:250])
        except Exception:  # noqa: BLE001
            pass


def bar(percent: int, width: int = 10) -> str:
    """Emoji-style progress bar for the tray title."""
    percent = max(0, min(100, int(percent)))
    filled = int(round(percent / 100 * width))
    return "🟩" * filled + "⬜" * (width - filled)


def progress_text(percent: int, step: str) -> str:
    return f"{bar(percent)} {int(percent)}% {step}"


def show_splash_until_ready(timeout: float = 180) -> None:
    """Always-on-top tkinter splash. Must run on the main thread. No-op in tests or if disabled."""
    if not splash_enabled() or is_ready() or shutting_down():
        return
    try:
        import tkinter as tk
        from tkinter import ttk
    except Exception:  # noqa: BLE001
        return
    try:
        root = tk.Tk()
    except Exception:  # noqa: BLE001
        return
    try:
        root.title("MiniLlama")
        root.resizable(False, False)
        try:
            root.attributes("-topmost", True)
        except Exception:  # noqa: BLE001
            pass
        root.configure(bg="#0b1018")
        w, h = 420, 148
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 3}")
        frm = tk.Frame(root, bg="#0b1018", padx=22, pady=18)
        frm.pack(fill="both", expand=True)
        tk.Label(frm, text="MiniLlama", fg="#edf4f8", bg="#0b1018",
                 font=("Segoe UI", 14, "bold")).pack(anchor="w")
        step_var = tk.StringVar(value=snapshot().get("step") or "Starting…")
        tk.Label(frm, textvariable=step_var, fg="#8b9bad", bg="#0b1018",
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 12))
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except Exception:  # noqa: BLE001
            pass
        style.configure("ML.Horizontal.TProgressbar", troughcolor="#152131",
                        background="#1e9e73", bordercolor="#0b1018", lightcolor="#63e6ad",
                        darkcolor="#1e9e73")
        pbar = ttk.Progressbar(frm, length=376, mode="determinate", maximum=100,
                               style="ML.Horizontal.TProgressbar")
        pbar.pack(fill="x")
        pct_var = tk.StringVar(value="0%")
        tk.Label(frm, textvariable=pct_var, fg="#63e6ad", bg="#0b1018",
                 font=("Segoe UI", 9)).pack(anchor="e", pady=(8, 0))
        t0 = time.time()

        def tick():
            st = snapshot()
            try:
                pbar["value"] = st.get("percent") or 0
                step_var.set(st.get("step") or "")
                pct_var.set(f"{int(st.get('percent') or 0)}%")
            except Exception:  # noqa: BLE001
                pass
            if st.get("ready") or shutting_down() or (time.time() - t0) > timeout:
                try:
                    root.destroy()
                except Exception:  # noqa: BLE001
                    pass
                return
            try:
                root.after(120, tick)
            except Exception:  # noqa: BLE001
                pass

        root.after(80, tick)
        root.mainloop()
    except Exception:  # noqa: BLE001
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass
