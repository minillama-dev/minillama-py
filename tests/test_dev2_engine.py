"""Tests for minillama.engine (Dev 2). All network I/O is mocked."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minillama import config, engine, net


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    app = tmp_path / "Roaming"
    local = tmp_path / "Local"
    app.mkdir()
    local.mkdir()
    monkeypatch.setenv("APPDATA", str(app))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.delenv("MINILLAMA_HOME", raising=False)
    # Keep Linux XDG paths private too; Windows APPDATA variables are ignored there.
    xdg = tmp_path / "xdg"
    (xdg / "config").mkdir(parents=True)
    (xdg / "data").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg / "data"))
    # Pin the target so these tests do not depend on the machine's GPUs/driver.
    monkeypatch.setattr(engine, "target", lambda: ("windows", "x64", "cuda"))
    monkeypatch.setattr(engine, "_cuda_limit", lambda: (13, 5))
    monkeypatch.setattr(engine.hw, "os_name", lambda: "windows")
    # The test archives are Windows assets; allow their .exe payloads to be
    # discovered when these tests execute on a POSIX CI worker.
    original_server_exe = engine._server_exe
    def find_test_server(build_dir):
        candidate = Path(build_dir) / "llama-server.exe"
        return candidate if candidate.is_file() else original_server_exe(build_dir)
    monkeypatch.setattr(engine, "_server_exe", find_test_server)
    config.load()
    return tmp_path


def _fake_exe(directory: Path, tag: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / "llama-server.exe"
    exe.write_bytes(b"fake-llama-server")
    return exe


def _zip_bytes(*names: str, root: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in names:
            arc = f"{root}/{name}" if root else name
            zf.writestr(arc, b"fake-" + name.encode())
    return buf.getvalue()


def _release(tag: str, cuda_versions: list[str], include_cudart: bool = True) -> dict:
    assets = []
    for ver in cuda_versions:
        name = f"llama-{tag}-bin-win-cuda-{ver}-x64.zip"
        assets.append(
            {
                "name": name,
                "browser_download_url": f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}",
            }
        )
        if include_cudart:
            crt = f"cudart-llama-bin-win-cuda-{ver}-x64.zip"
            assets.append(
                {
                    "name": crt,
                    "browser_download_url": f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{crt}",
                }
            )
    assets.append(
        {
            "name": f"llama-{tag}-bin-win-cpu-x64.zip",
            "browser_download_url": f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/cpu.zip",
        }
    )
    return {"tag_name": tag, "draft": False, "prerelease": True, "assets": assets}


class FakeResponse:
    def __init__(self, data, status=200):
        self._data = data
        self.status_code = status
        self.headers = {}
        self.content = json.dumps(data).encode() if not isinstance(data, bytes) else data
        self.text = json.dumps(data) if not isinstance(data, bytes) else ""
        self.url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}", response=self)


def test_installed_versions_and_current_picks_newest(isolated):
    root = config.engine_dir()
    _fake_exe(root / "b12600")
    expected = _fake_exe(root / "b12633")
    (root / "notes.txt").write_text("ignore", encoding="utf-8")
    (root / "b999").mkdir()
    assert engine.installed_versions() == ["b12633", "b12600"]
    assert engine.current() == "b12633"
    assert engine.server_exe() == expected


def test_current_none_and_server_exe_raises_when_empty(isolated):
    assert engine.current() is None
    with pytest.raises(FileNotFoundError):
        engine.server_exe()


def test_check_update_ignores_v1_and_picks_highest_cuda(isolated, monkeypatch):
    _fake_exe(config.engine_dir() / "b12633")
    releases = [
        {"tag_name": "v1.0.0", "draft": False, "assets": []},
        _release("b12640", ["12.4", "13.5"]),
        _release("b12633", ["13.5"]),
    ]

    def fake_get(url, **kwargs):
        assert "releases/latest" not in url
        return FakeResponse(releases)

    monkeypatch.setattr(net, "get", fake_get)
    info = engine.check_update()
    assert info["current"] == "b12633"
    assert info["latest"] == "b12640"
    assert info["tag"] == "b12640"
    assert info["available"] is True
    assert info["update_available"] is True
    assert info["cuda_version"] == "13.5"
    assert "cuda-13.5" in info["asset_name"]
    assert engine.latest_build() == "b12640"


def test_install_skips_download_when_already_present(isolated, monkeypatch):
    exe = _fake_exe(config.engine_dir() / "b12633")
    calls = []

    def fail_get(*args, **kwargs):
        calls.append("get")
        raise AssertionError("should not hit the network")

    def fail_download(*args, **kwargs):
        calls.append("download")
        raise AssertionError("should not hit the network")

    monkeypatch.setattr(net, "get", fail_get)
    monkeypatch.setattr(net, "download", fail_download)
    assert engine.install("b12633") == exe
    assert calls == []


def test_install_downloads_extracts_and_keeps_only_newest_two_builds(isolated, monkeypatch):
    old = _fake_exe(config.engine_dir() / "b12633")
    obsolete = _fake_exe(config.engine_dir() / "b12600")
    releases = [
        {"tag_name": "v1.0.0", "draft": False, "assets": []},
        _release("b12640", ["13.5"]),
    ]
    downloaded = []

    def fake_get(url, **kwargs):
        return FakeResponse(releases)

    def fake_download(url, dest, **kwargs):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        downloaded.append(url)
        if "cudart" in url:
            dest.write_bytes(_zip_bytes("cudart64_13.dll"))
        else:
            dest.write_bytes(_zip_bytes("llama-server.exe", "llama.dll", root="llama-b12640"))
        return dest

    monkeypatch.setattr(net, "get", fake_get)
    monkeypatch.setattr(net, "download", fake_download)
    monkeypatch.setattr(engine, "_verify_server", lambda exe: None)

    installed = engine.install(None)
    assert installed.is_file()
    assert installed == config.engine_dir() / "b12640" / "llama-server.exe"
    assert (config.engine_dir() / "b12640" / "cudart64_13.dll").is_file()
    # Nested zip root was flattened.
    assert not (config.engine_dir() / "b12640" / "llama-b12640").exists()
    # Only newest and immediately previous verified builds remain.
    assert old.is_file()
    assert not obsolete.exists()
    assert engine.installed_versions() == ["b12640", "b12633"]
    assert engine.current() == "b12640"
    assert engine.server_exe() == installed
    assert any("cuda-13.5" in u and "cudart" not in u for u in downloaded)
    assert any("cudart-llama-bin-win-cuda-13.5" in u for u in downloaded)


def test_install_failed_verify_does_not_replace_current(isolated, monkeypatch):
    old = _fake_exe(config.engine_dir() / "b12633")
    releases = [_release("b12640", ["13.5"])]

    def fake_get(url, **kwargs):
        return FakeResponse(releases)

    def fake_download(url, dest, **kwargs):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_zip_bytes("llama-server.exe"))
        return dest

    def fail_verify(exe):
        raise engine.EngineError("version check failed")

    monkeypatch.setattr(net, "get", fake_get)
    monkeypatch.setattr(net, "download", fake_download)
    monkeypatch.setattr(engine, "_verify_server", fail_verify)

    with pytest.raises(engine.EngineError):
        engine.install("b12640")
    assert engine.current() == "b12633"
    assert engine.server_exe() == old
    assert not (config.engine_dir() / "b12640").exists()
    assert not (config.engine_dir() / "b12640.staging").exists()


def test_prune_versions_only_deletes_old_build_folders(isolated):
    newest = _fake_exe(config.engine_dir() / "b12640")
    previous = _fake_exe(config.engine_dir() / "b12633")
    old = _fake_exe(config.engine_dir() / "b12600")
    unrelated = config.engine_dir() / "custom-folder"
    unrelated.mkdir()
    result = engine.prune_versions(keep=2)
    assert result["kept"] == ["b12640", "b12633"]
    assert result["removed"] == ["b12600"]
    assert newest.is_file() and previous.is_file() and not old.exists()
    assert unrelated.is_dir()


def test_prune_versions_handles_missing_engine_directory(isolated):
    result = engine.prune_versions(keep=2)
    assert result == {"kept": [], "removed": [], "failed": []}
