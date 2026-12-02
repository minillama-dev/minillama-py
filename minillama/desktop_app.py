"""Native Desktop App launcher for MiniLlama (no web browser required).

Uses pywebview (Edge WebView2 on Windows, WebKit on macOS/Linux) when installed,
and falls back cleanly to chromeless Edge/Chrome --app mode or default browser.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
import webbrowser
from pathlib import Path
from typing import Optional

import requests

from . import config

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_DETACHED = 0x00000008 if os.name == "nt" else 0


def _log_error(msg: str) -> None:
    try:
        log_file = config.logs_dir() / "desktop-app.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except OSError:
        pass
    logging.getLogger("minillama.desktop_app").error(msg)


def _wait_ready(url: str, timeout: float = 15.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            if requests.get(f"{url}/healthz", timeout=1.5).status_code == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.25)
    return False


def _daemon_python() -> str:
    py = Path(sys.executable)
    if os.name == "nt" and py.name.lower() == "python.exe":
        pw = py.with_name("pythonw.exe")
        if pw.is_file():
            return str(pw)
    return str(py)


def _spawn_detached(cmd: list[str]) -> None:
    """Launch a command in a detached, windowless background process."""
    kw: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kw["creationflags"] = _NO_WINDOW | _DETACHED
    else:
        kw["start_new_session"] = True
    subprocess.Popen(cmd, **kw)


def _ensure_daemon_running(port: int) -> bool:
    base = f"http://127.0.0.1:{port}"
    if _wait_ready(base, timeout=1.0):
        return True
    try:
        _spawn_detached([_daemon_python(), "-m", "minillama", "daemon"])
    except Exception:  # noqa: BLE001
        _log_error("Failed to spawn MiniLlama daemon:\n" + traceback.format_exc())
        return False
    return _wait_ready(base, timeout=15.0)


def spawn_app(*, port: Optional[int] = None, view: Optional[str] = None) -> None:
    """Spawn the native Desktop App window in a detached process so callers never block."""
    use_port = int(port or config.load().get("port") or 11434)
    cmd = [_daemon_python(), "-m", "minillama", "app", "--port", str(use_port)]
    if view:
        cmd.extend(["--view", view])
    _spawn_detached(cmd)


def _launch_chromeless_fallback(url: str) -> bool:
    """Launch in chromeless standalone app window via Edge/Chrome/Chromium if pywebview fails."""
    candidates = [
        "msedge",
        "chrome",
        "chromium",
        "chromium-browser",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for cand in candidates:
        exe = cand if os.path.isfile(cand) else shutil.which(cand)
        if exe:
            subprocess.Popen([exe, f"--app={url}", "--window-size=1360,880"])
            return True
    webbrowser.open(url)
    return False


def launch_app(*, port: Optional[int] = None, view: Optional[str] = None) -> int:
    """Ensure MiniLlama daemon is up and open the native Desktop App window."""
    use_port = int(port or config.load().get("port") or 11434)
    ready = _ensure_daemon_running(use_port)
    if not ready:
        _log_error(f"MiniLlama daemon did not respond on 127.0.0.1:{use_port} within 15s")
    url = f"http://127.0.0.1:{use_port}/" + (f"?view={view}" if view else "")
    try:
        import webview  # type: ignore[import-not-found]
        webview.create_window(
            "MiniLlama",
            url,
            width=1360,
            height=880,
            min_size=(860, 580),
            text_select=True,
        )
        webview.start(private_mode=False)
        return 0
    except Exception:  # noqa: BLE001
        _log_error("pywebview launch failed, falling back to chromeless app window:\n" + traceback.format_exc())
        _launch_chromeless_fallback(url)
        return 0
