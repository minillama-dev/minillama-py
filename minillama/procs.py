"""Tracked PIDs (daemon, llama-server) and the `kill` last resort. Only ever touches our own PIDs."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from . import config

NAMES = ("daemon", "llama-server")


def pid_file(name: str) -> Path:
    return Path(config.data_dir()) / f"{name}.pid"


def write_pid(name: str, pid: Optional[int] = None) -> None:
    try:
        p = pid_file(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(pid or os.getpid()))
    except OSError:
        pass


def read_pid(name: str) -> Optional[int]:
    try:
        return int(pid_file(name).read_text().strip())
    except (OSError, ValueError):
        return None


def clear_pid(name: str) -> None:
    try:
        pid_file(name).unlink()
    except OSError:
        pass


def _is_ours(name: str, proc) -> bool:
    """Guard against PID reuse: the process must look like MiniLlama's own."""
    try:
        cmd = " ".join(proc.cmdline()).lower()
        if name == "daemon":
            return "minillama" in cmd and "daemon" in cmd or "minillama" in cmd and "serve" in cmd
        exe = Path(proc.exe()).resolve()
        return exe.name.lower() in ("llama-server", "llama-server.exe") and Path(config.engine_dir()).resolve() in exe.parents
    except Exception:  # noqa: BLE001
        return False


def kill_tracked(timeout: float = 5.0) -> list[dict]:
    """Terminate (then kill) only the PIDs in our pid files that still look like ours."""
    import psutil
    results = []
    for name in NAMES:
        pid = read_pid(name)
        if pid is None:
            continue
        entry = {"name": name, "pid": pid, "result": ""}
        try:
            proc = psutil.Process(pid)
        except psutil.NoSuchProcess:
            entry["result"] = "not running (stale pid file removed)"
            clear_pid(name)
            results.append(entry)
            continue
        if not _is_ours(name, proc):
            entry["result"] = "pid belongs to a different program; left alone"
            clear_pid(name)
            results.append(entry)
            continue
        try:
            # A venv python.exe is a launcher that runs the real interpreter as a child:
            # take the whole tree down so nothing is left behind.
            try:
                kids = proc.children(recursive=True)
            except psutil.Error:
                kids = []
            proc.terminate()
            try:
                proc.wait(timeout)
                entry["result"] = "terminated"
            except psutil.TimeoutExpired:
                proc.kill()
                entry["result"] = "killed"
            for k in kids:
                try:
                    k.kill()
                except psutil.Error:
                    pass
        except psutil.Error as e:
            entry["result"] = f"failed: {e}"
        clear_pid(name)
        results.append(entry)
    return results