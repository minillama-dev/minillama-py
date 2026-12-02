"""Add/remove MiniLlama on the user's PATH across Windows, Linux, and macOS."""
from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path

try:  # Windows-only registry API; importing this module remains safe on other OSes.
    import winreg  # type: ignore
except ImportError:  # pragma: no cover - exercised on non-Windows hosts
    winreg = None

_MARKER_START = "# >>> MiniLlama PATH >>>"
_MARKER_END = "# <<< MiniLlama PATH <<<"


def _platform() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def project_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _norm(p: str) -> str:
    # Windows PATH entries are case-insensitive even when this helper is tested on Linux.
    return os.path.normcase(os.path.normpath(os.path.expandvars(p.strip().strip('"')))).rstrip("\\").casefold()


def _require_windows() -> None:
    if winreg is None:
        raise OSError("PATH registry editing is available on Windows only")


def get() -> tuple[str, int]:
    _require_windows()
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ) as k:
        try:
            v, t = winreg.QueryValueEx(k, "Path")
            return v, t
        except FileNotFoundError:
            return "", winreg.REG_EXPAND_SZ


def _set(value: str, typ: int) -> None:
    _require_windows()
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "Path", 0, typ, value)
    try:  # tell running apps (Explorer, new shells) the environment changed
        r = ctypes.c_ulong()
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x2, 5000, ctypes.byref(r))
    except Exception:  # noqa: BLE001
        pass


def backup(old: str) -> Path:
    from . import config
    d = Path(config.data_dir()) / "backups"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "path_before.txt"
    if f.exists():
        f = d / f"path_before_{time.strftime('%Y%m%d-%H%M%S')}.txt"
    f.write_text(old, "utf-8")
    return f


def _posix_bin_dir() -> Path:
    return Path.home() / ".local" / "bin"


def _posix_shim() -> Path:
    return _posix_bin_dir() / "minillama"


def _posix_profile() -> Path:
    if _platform() == "macos":
        return Path.home() / ".zshrc"
    bashrc = Path.home() / ".bashrc"
    return bashrc if bashrc.exists() else (Path.home() / ".profile")


def _posix_python(folder: Path) -> Path:
    vp = folder / ".venv" / "bin" / "python"
    return vp if vp.exists() else Path(sys.executable)


def _strip_profile_block(text: str) -> str:
    lines = text.splitlines()
    out, inside = [], False
    for line in lines:
        if line.strip() == _MARKER_START:
            inside = True
            continue
        if line.strip() == _MARKER_END:
            inside = False
            continue
        if not inside:
            out.append(line)
    res = "\n".join(out).rstrip()
    return (res + "\n") if res else ""


def contains(folder: Path | None = None) -> bool:
    if _platform() != "windows":
        return _posix_shim().exists()
    want = _norm(str(folder or project_dir()))
    return any(_norm(p) == want for p in get()[0].split(";") if p.strip())


def add(folder: Path | None = None) -> tuple[bool, Path | None]:
    folder = folder or project_dir()
    if _platform() != "windows":
        shim = _posix_shim()
        shim.parent.mkdir(parents=True, exist_ok=True)
        py = _posix_python(folder)
        script = f'#!/bin/sh\nexec "{py}" -m minillama "$@"\n'
        already = shim.exists()
        shim.write_text(script, encoding="utf-8")
        try:
            os.chmod(shim, 0o755)
        except OSError:
            pass
        prof = _posix_profile()
        existing = prof.read_text("utf-8", errors="replace") if prof.exists() else ""
        if _MARKER_START not in existing and ".local/bin" not in existing:
            block = f'\n{_MARKER_START}\nexport PATH="$HOME/.local/bin:$PATH"\n{_MARKER_END}\n'
            prof.parent.mkdir(parents=True, exist_ok=True)
            prof.write_text((existing.rstrip() + block).lstrip("\n"), encoding="utf-8")
        return (not already), prof

    old, typ = get()
    if contains(folder):
        return False, None
    bk = backup(old)
    new = (old.rstrip(";") + ";" if old else "") + str(folder)
    _set(new, typ)
    return True, bk


def remove(folder: Path | None = None) -> tuple[bool, Path | None]:
    folder = folder or project_dir()
    if _platform() != "windows":
        removed = False
        shim = _posix_shim()
        if shim.exists():
            shim.unlink()
            removed = True
        for prof in (Path.home() / ".zshrc", Path.home() / ".bashrc", Path.home() / ".profile"):
            if prof.exists():
                txt = prof.read_text("utf-8", errors="replace")
                if _MARKER_START in txt:
                    prof.write_text(_strip_profile_block(txt), encoding="utf-8")
                    removed = True
        return removed, None

    old, typ = get()
    if not contains(folder):
        return False, None
    want = _norm(str(folder))
    bk = backup(old)
    _set(";".join(p for p in old.split(";") if p.strip() and _norm(p) != want), typ)
    return True, bk
