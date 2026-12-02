"""Cross-platform parity tests for autostart, userpath, comfy, procs, lan firewall, and installers."""
from __future__ import annotations

import plistlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml_helpers import iso  # noqa: F401 - shared isolated config fixture
from minillama import autostart, comfy, config, lan, procs, userpath


def test_autostart_linux_and_macos(iso, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))

    # Linux XDG .desktop
    monkeypatch.setattr(autostart, "_platform", lambda: "linux")
    assert not autostart.is_on()
    desktop = autostart.enable()
    assert desktop == tmp_path / ".config" / "autostart" / "minillama.desktop"
    assert desktop.exists()
    txt = desktop.read_text("utf-8")
    assert "Type=Application" in txt and "-m minillama daemon" in txt
    assert autostart.is_on()
    assert autostart.disable() is True
    assert not autostart.is_on()
    assert list((Path(config.data_dir()) / "_trash").glob("*-minillama.desktop"))

    # macOS LaunchAgent .plist
    monkeypatch.setattr(autostart, "_platform", lambda: "macos")
    monkeypatch.setattr(autostart.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    plist_file = autostart.enable()
    assert plist_file == tmp_path / "Library" / "LaunchAgents" / f"{autostart.MAC_LABEL}.plist"
    parsed = plistlib.loads(plist_file.read_bytes())
    assert parsed["Label"] == autostart.MAC_LABEL
    assert parsed["RunAtLoad"] is True
    assert parsed["ProgramArguments"][-2:] == ["minillama", "daemon"]
    assert autostart.is_on()
    assert autostart.disable() is True
    assert not autostart.is_on()


def test_userpath_posix_shim_and_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    proj = tmp_path / "repo"
    (proj / ".venv" / "bin").mkdir(parents=True)
    py = proj / ".venv" / "bin" / "python"
    py.write_text("", encoding="utf-8")

    for plat, prof_name in (("macos", ".zshrc"), ("linux", ".profile")):
        monkeypatch.setattr(userpath, "_platform", lambda p=plat: p)
        assert not userpath.contains(proj)
        added, prof = userpath.add(proj)
        assert added is True
        assert prof == tmp_path / prof_name
        shim = tmp_path / ".local" / "bin" / "minillama"
        assert shim.exists()
        assert str(py) in shim.read_text("utf-8")
        assert userpath._MARKER_START in prof.read_text("utf-8")
        assert userpath.contains(proj)

        removed, _ = userpath.remove(proj)
        assert removed is True
        assert not shim.exists()
        assert userpath._MARKER_START not in prof.read_text("utf-8")


def test_procs_is_ours_matches_posix_and_windows(iso):
    eng = Path(config.engine_dir()).resolve()
    eng.mkdir(parents=True, exist_ok=True)
    for exe_name in ("llama-server", "llama-server.exe"):
        fake_exe = eng / exe_name
        fake_exe.write_bytes(b"")
        proc = SimpleNamespace(cmdline=lambda: [str(fake_exe)], exe=lambda p=fake_exe: str(p))
        assert procs._is_ours("llama-server", proc) is True


def test_comfy_home_and_python_per_platform(iso, monkeypatch):
    monkeypatch.setattr(comfy, "_is_windows", lambda: False)
    eng = Path(config.data_dir()) / "engines" / "ComfyUI"
    (eng / "venv" / "bin").mkdir(parents=True)
    (eng / "venv" / "bin" / "python").write_text("", encoding="utf-8")
    (eng / "main.py").write_text("", encoding="utf-8")
    assert comfy.home() == eng
    assert comfy._python() == eng / "venv" / "bin" / "python"
    assert comfy.installed() is True


def test_lan_firewall_commands_on_linux_and_macos(monkeypatch):
    monkeypatch.setattr(lan.sys, "platform", "darwin")
    cmds = lan.firewall_commands(11500)
    assert "socketfilterfw" in cmds["add"]
    res = lan.firewall_apply(11500)
    assert res["ok"] is True

    monkeypatch.setattr(lan.sys, "platform", "linux")
    monkeypatch.setattr(lan, "_posix_firewall_tool", lambda: "ufw")
    cmds_lin = lan.firewall_commands(11500)
    assert "ufw allow" in cmds_lin["add"]
    assert "11500" in cmds_lin["add"]


def test_install_py_and_shell_scripts_lf_endings(monkeypatch, tmp_path):
    root = Path(__file__).parents[1]
    for name in ("install.sh", "start_minillama.sh", "minillama.sh"):
        raw = (root / name).read_bytes()
        assert b"\r\n" not in raw, f"{name} must use LF line endings for Linux/macOS"
        assert raw.startswith(b"#!/usr/bin/env bash\n")

    sys.path.insert(0, str(root))
    import install as inst

    ran = []
    monkeypatch.setattr(inst, "ROOT", tmp_path)
    (tmp_path / ".venv" / ("Scripts" if inst.os.name == "nt" else "bin")).mkdir(parents=True)
    inst.venv_python(tmp_path).write_text("", encoding="utf-8")
    monkeypatch.setattr(inst, "_run", lambda cmd, check=True: ran.append(cmd) or 0)
    monkeypatch.setattr(inst.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))

    rc = inst.main(["--port", "11555", "--add-path", "--autostart", "--no-engine"])
    assert rc == 0
    flat = [" ".join(c) for c in ran]
    assert any("config set port 11555" in s for s in flat)
    assert any("path add" in s for s in flat)
    assert any("autostart on" in s for s in flat)
    assert not any(s.endswith("install") for s in flat)
