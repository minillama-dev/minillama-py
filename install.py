#!/usr/bin/env python3
"""Cross-platform MiniLlama installer (Windows, Linux, and macOS).

Creates a self-contained `.venv`, installs MiniLlama + dependencies, downloads
the latest compatible llama.cpp build for this OS/GPU, and optionally sets a
custom port, adds `minillama` to PATH, enables login autostart, or launches now.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _os_name() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def venv_python(root: Path = ROOT) -> Path:
    if os.name == "nt":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def _run(cmd: list[str], *, check: bool = True) -> int:
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.returncode


def _ensure_posix_exec_bits(root: Path = ROOT) -> None:
    if os.name == "nt":
        return
    for name in ("install.sh", "start_minillama.sh", "minillama.sh"):
        p = root / name
        if p.exists():
            try:
                os.chmod(p, p.stat().st_mode | 0o755)
            except OSError:
                pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="install.py",
        description="Install MiniLlama into a local .venv on Windows, Linux, or macOS.",
    )
    p.add_argument("--port", type=int, help="configure a custom public HTTP port (default: 11434)")
    p.add_argument("--internal-port", type=int, help="configure a custom internal llama-server port")
    p.add_argument("--autostart", action="store_true", help="enable starting the MiniLlama daemon at login")
    p.add_argument("--add-path", action="store_true", help="add `minillama` to your user PATH (~/.local/bin on POSIX)")
    p.add_argument("--lan", action="store_true", help="enable Phone Link (LAN mode) with daily token rotation")
    p.add_argument("--modules", help="comma-separated modules to install (core,llm,comfyui,desktop_app,android_apk)")
    p.add_argument("--interactive", action="store_true", help="interactively choose which modules to install with disk space estimates")
    p.add_argument("--no-engine", action="store_true", help="skip downloading llama.cpp during setup")
    p.add_argument("--no-comfyui", action="store_true", help="skip installing ComfyUI Media Studio during setup")
    p.add_argument("--no-desktop-app", action="store_true", help="skip installing the native Desktop App wrapper during setup")
    p.add_argument("--start", action="store_true", help="start MiniLlama immediately after installation")
    p.add_argument("--no-pause", action="store_true", help="unused flag for Windows batch wrapper compatibility")
    return p


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 10):
        print(f"Python 3.10+ is required (found {platform.python_version()}).", file=sys.stderr)
        return 1

    args = build_parser().parse_args(argv)
    if args.port is not None and not (1 <= args.port <= 65535):
        print("--port must be between 1 and 65535", file=sys.stderr)
        return 2
    if args.internal_port is not None and not (1 <= args.internal_port <= 65535):
        print("--internal-port must be between 1 and 65535", file=sys.stderr)
        return 2

    osn = _os_name()
    py = venv_python(ROOT)
    print(f"MiniLlama setup ({osn} / {platform.machine()})")

    if not py.exists():
        print("[1/4] Creating private virtual environment (.venv)...")
        _run([sys.executable, "-m", "venv", str(ROOT / ".venv")])
    else:
        print("[1/4] Using existing virtual environment (.venv)...")

    print("[2/4] Updating pip and installing MiniLlama...")
    _run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    _run([str(py), "-m", "pip", "install", "-e", str(ROOT)])

    check = subprocess.run(
        [str(py), "-c", "import requests, PIL, psutil, gguf, numpy"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    if check.returncode != 0:
        print("Dependency verification failed:\n" + (check.stderr or check.stdout), file=sys.stderr)
        return 1

    tray_ok = subprocess.run(
        [str(py), "-c", "import pystray"],
        cwd=str(ROOT), capture_output=True,
    ).returncode == 0
    _ensure_posix_exec_bits(ROOT)

    print("[3/4] Configuring platform settings...")
    if args.port is not None:
        _run([str(py), "-m", "minillama", "config", "set", "port", str(args.port)])
    if args.internal_port is not None:
        _run([str(py), "-m", "minillama", "config", "set", "internal_port", str(args.internal_port)])
    if args.add_path:
        _run([str(py), "-m", "minillama", "path", "add"])
    if args.autostart:
        _run([str(py), "-m", "minillama", "autostart", "on"])
    if args.lan:
        _run([str(py), "-m", "minillama", "lan", "on", "--daily"])

    selected = {"core", "llm", "desktop_app", "comfyui"}
    if args.modules:
        selected = {"core"} | {m.strip().lower() for m in args.modules.split(",") if m.strip()}
    elif args.interactive and sys.stdin.isatty():
        print("\nChoose MiniLlama modules to install (Core ~45 MB is always included):")
        choices = [
            ("llm", "Local LLM Inference (llama.cpp)", "~180 MB", True),
            ("desktop_app", "Native Desktop App (pywebview, no browser)", "~25 MB", True),
            ("comfyui", "Media Studio (ComfyUI Image/Video/Music)", "~4.5 GB", True),
            ("android_apk", "Android APK Builder (Portable Gradle 8.10.2 + JDK 17)", "~340 MB", False),
        ]
        selected = {"core"}
        for mid, label, sz, default_on in choices:
            hint = "Y/n" if default_on else "y/N"
            ans = input(f"  Install {label} ({sz})? [{hint}]: ").strip().lower()
            if (ans in ("y", "yes")) or (ans == "" and default_on):
                selected.add(mid)
    if args.no_engine:
        selected.discard("llm")
    if args.no_comfyui:
        selected.discard("comfyui")
    if args.no_desktop_app:
        selected.discard("desktop_app")

    print(f"[4/4] Installing selected modules: {', '.join(sorted(selected))}...")
    _run([str(py), "-m", "minillama", "config", "set", "installed_modules", ",".join(sorted(selected))])
    for mid in ("llm", "desktop_app", "comfyui", "android_apk"):
        if mid in selected:
            cmd = [str(py), "-m", "minillama", "modules", "install", mid]
            if mid == "android_apk":
                cmd.append("--consent")
            _run(cmd)

    print("\nMiniLlama installation complete!")
    if not tray_ok and osn != "windows":
        print("Note: system tray backend (pystray) is unavailable; MiniLlama will run in headless dashboard mode.")
    if osn == "windows":
        print("Start Desktop App: start_minillama_app.bat")
        print("Start MiniLlama:   start_minillama.bat")
        print("CLI usage:         minillama.cmd --help")
    else:
        print("Start Desktop App: ./start_minillama_app.sh")
        print("Start MiniLlama:   ./start_minillama.sh")
        print("CLI usage:         ./minillama.sh --help")

    if args.start:
        if osn == "windows" and (ROOT / "start_minillama.bat").exists():
            subprocess.Popen(["cmd", "/c", "start_minillama.bat"], cwd=str(ROOT))
        elif osn != "windows" and (ROOT / "start_minillama.sh").exists() and shutil.which("bash"):
            _run(["bash", str(ROOT / "start_minillama.sh")])
        else:
            subprocess.Popen([str(py), "-m", "minillama", "serve", "--no-tray"], cwd=str(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
