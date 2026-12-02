"""Cross-platform login autostart (Windows .lnk, macOS LaunchAgent, Linux XDG .desktop)."""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import config

NO_WINDOW = 0x08000000
MAC_LABEL = "com.minillama.daemon"


def _platform() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def startup_dir() -> Path:
    plat = _platform()
    if plat == "windows":
        return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    if plat == "macos":
        return Path.home() / "Library" / "LaunchAgents"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "autostart"


def lnk_path() -> Path:
    plat = _platform()
    if plat == "windows":
        return startup_dir() / "MiniLlama.lnk"
    if plat == "macos":
        return startup_dir() / f"{MAC_LABEL}.plist"
    return startup_dir() / "minillama.desktop"


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def pythonw() -> Path:
    if _platform() == "windows":
        p = Path(sys.executable).with_name("pythonw.exe")
        if p.exists():
            return p
    return Path(sys.executable)


def is_on() -> bool:
    return lnk_path().exists()


def enable() -> Path:
    plat = _platform()
    target = lnk_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    py = str(pythonw())
    root = str(project_root())

    if plat == "windows":
        env = dict(os.environ, ML_LNK=str(target), ML_TARGET=py, ML_ARGS="-m minillama daemon",
                   ML_DIR=root,
                   ML_ICON=str(project_root() / "minillama" / "assets" / "minillama.ico"))
        ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:ML_LNK);"
              "$s.TargetPath=$env:ML_TARGET;$s.Arguments=$env:ML_ARGS;$s.WorkingDirectory=$env:ML_DIR;"
              "$s.WindowStyle=7;if(Test-Path $env:ML_ICON){$s.IconLocation=$env:ML_ICON+',0'};"
              "$s.Description='MiniLlama daemon (loads no model)';$s.Save()")
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], env=env, check=True,
                       capture_output=True, creationflags=NO_WINDOW if os.name == "nt" else 0)
        return target

    if plat == "macos":
        plist = {
            "Label": MAC_LABEL,
            "ProgramArguments": [py, "-m", "minillama", "daemon"],
            "WorkingDirectory": root,
            "RunAtLoad": True,
            "KeepAlive": False,
        }
        with open(target, "wb") as fh:
            plistlib.dump(plist, fh)
        try:
            subprocess.run(["launchctl", "load", "-w", str(target)], capture_output=True, check=False)
        except OSError:
            pass
        return target

    icon = project_root() / "minillama" / "assets" / "minillama.png"
    desktop = "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Name=MiniLlama",
        "Comment=Local AI daemon (loads no model at startup)",
        f'Exec="{py}" -m minillama daemon',
        f"Path={root}",
        f"Icon={icon}",
        "Terminal=false",
        "X-GNOME-Autostart-enabled=true",
        "",
    ])
    target.write_text(desktop, encoding="utf-8")
    return target


def disable() -> bool:
    """Move the autostart entry to _trash (nothing is deleted)."""
    p = lnk_path()
    if not p.exists():
        return False
    if _platform() == "macos":
        try:
            subprocess.run(["launchctl", "unload", "-w", str(p)], capture_output=True, check=False)
        except OSError:
            pass
    t = Path(config.data_dir()) / "_trash"
    t.mkdir(parents=True, exist_ok=True)
    shutil.move(str(p), str(t / f"{time.strftime('%Y%m%d-%H%M%S')}-{p.name}"))
    return True
