"""Dev 3: model metadata cache is keyed by file name + size only.

A changed mtime or a code/schema change must not re-read a cached GGUF.
A newly added or resized file is scanned on its own. `minillama cache rebuild`
forces a full re-read. Updating llama.cpp or another engine clears runtime
and GPU caches but does not re-read models.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from helpers import assert_not_real_minillama
from ml_helpers import iso, make_gguf  # noqa: F401
from minillama import cli, hw, models, server


@pytest.fixture(autouse=True)
def _reset_module_caches(monkeypatch):
    monkeypatch.setattr(models, "_META_CACHE", None)
    monkeypatch.setattr(server, "_RUNTIME", None)
    monkeypatch.setattr(hw, "_gpu_cache", None)
    yield
    monkeypatch.setattr(models, "_META_CACHE", None)
    monkeypatch.setattr(server, "_RUNTIME", None)
    monkeypatch.setattr(hw, "_gpu_cache", None)


@pytest.fixture
def scan_log(monkeypatch):
    calls: list[str] = []
    real = models._scan_meta

    def wrapped(path):
        calls.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(models, "_scan_meta", wrapped)
    return calls


def _isolated_paths():
    assert_not_real_minillama(models.cache_path())
    assert_not_real_minillama(server._runtime_path())


def test_cache_key_is_name_and_size_only(iso):
    _isolated_paths()
    p = make_gguf(models.models_dir() / "ink.gguf")
    key = models.cache_key(p)
    assert key == f"{p.name}:{p.stat().st_size}"
    assert not key.startswith("v") and "|" not in key
    os.utime(p, (1_700_000_000, 1_700_000_000))
    assert models.cache_key(p) == key


def test_mtime_touch_same_size_reuses_cache(iso, scan_log):
    _isolated_paths()
    p = make_gguf(models.models_dir() / "stable.gguf", ctx=8192, layers=6)
    first = models.read_meta(p)
    assert first["max_ctx"] == 8192 and first["n_layer"] == 6
    assert scan_log == ["stable.gguf"]
    os.utime(p, (time.time() + 50_000, time.time() + 50_000))
    second = models.read_meta(p)
    assert second == first
    assert scan_log == ["stable.gguf"]


def test_size_change_rereads_only_that_file(iso, scan_log):
    _isolated_paths()
    d = models.models_dir()
    changed = make_gguf(d / "changed.gguf", layers=4)
    kept = make_gguf(d / "kept.gguf", layers=5)
    assert models.read_meta(changed)["n_layer"] == 4
    assert models.read_meta(kept)["n_layer"] == 5
    assert sorted(scan_log) == ["changed.gguf", "kept.gguf"]
    scan_log.clear()
    before = changed.stat().st_size
    make_gguf(changed, layers=12, ctx=16384)
    # Header-only rewrites of these tiny fixtures keep the same byte size,
    # so pad the file: the cache key is name+size, and a same-size overwrite
    # is intentionally treated as the same identity.
    if changed.stat().st_size == before:
        with open(changed, "ab") as fh:
            fh.write(b"\x00" * 256)
    assert changed.stat().st_size != before
    got = models.read_meta(changed)
    still = models.read_meta(kept)
    assert got["n_layer"] == 12 and got["max_ctx"] == 16384
    assert still["n_layer"] == 5
    assert scan_log == ["changed.gguf"]


def test_new_file_rereads_only_that_file(iso, scan_log):
    _isolated_paths()
    d = models.models_dir()
    make_gguf(d / "old.gguf")
    names = [m.name for m in models.list_models()]
    assert names == ["old"]
    assert scan_log == ["old.gguf"]
    scan_log.clear()
    make_gguf(d / "fresh.gguf", layers=8)
    names = sorted(m.name for m in models.list_models())
    assert names == ["fresh", "old"]
    assert scan_log == ["fresh.gguf"]


def test_legacy_schema_key_migrates_without_reread(iso, scan_log):
    """Old v5/mtime keys (and a code/schema bump) must still hit without scanning."""
    _isolated_paths()
    p = make_gguf(models.models_dir() / "legacy.gguf")
    stale = {
        "arch": "llama",
        "max_ctx": 4242,
        "n_layer": 3,
        "is_moe": False,
        "expert_count": 0,
        "expert_used": 0,
        "n_head_kv": 2,
        "head_dim": 8,
        "has_mtp": False,
        "extra": {"from": "legacy"},
    }
    models._META_CACHE = {models._legacy_keys(p)[0]: stale}
    models._save_meta_cache()
    got = models.read_meta(p)
    assert got["max_ctx"] == 4242 and got["extra"]["from"] == "legacy"
    assert scan_log == []
    assert models.cache_key(p) in models._load_meta_cache()


def test_cache_rebuild_command_forces_reread(iso, monkeypatch, capsys, scan_log):
    if not hasattr(models, "rebuild_cache") or not hasattr(cli, "cmd_cache"):
        pytest.skip("cache rebuild API is missing")
    _isolated_paths()
    d = models.models_dir()
    make_gguf(d / "alpha.gguf")
    make_gguf(d / "beta.gguf", layers=8)
    models.list_models()
    assert sorted(scan_log) == ["alpha.gguf", "beta.gguf"]
    scan_log.clear()

    refresh = []

    def fake_refresh(force=False, online=False):
        refresh.append({"force": force, "online": online})
        return {"strata": "updated"}

    monkeypatch.setattr("minillama.engines.refresh_support", fake_refresh)
    gpu = []
    monkeypatch.setattr(hw, "detect_gpus", lambda fresh=False: gpu.append(fresh) or [])

    try:
        rc = cli.main(["cache", "rebuild"])
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else 1
    assert rc == 0
    assert sorted(scan_log) == ["alpha.gguf", "beta.gguf"]
    assert refresh == [{"force": True, "online": False}]
    assert gpu == [True]
    out = capsys.readouterr().out
    assert "Scanned 2 model" in out


def test_notify_engine_changed_clears_runtime_not_meta(iso, monkeypatch, scan_log):
    if not hasattr(server, "notify_engine_changed"):
        pytest.skip("server.notify_engine_changed is missing")
    _isolated_paths()
    p = make_gguf(models.models_dir() / "stay.gguf", ctx=4096)
    assert models.read_meta(p)["max_ctx"] == 4096
    scan_log.clear()
    server._RUNTIME = {"mtp_plans": {"k": 1}, "server_help": {"e": "help"}}
    gpu = []
    monkeypatch.setattr(hw, "detect_gpus", lambda fresh=False: gpu.append(fresh) or [])
    server.notify_engine_changed()
    assert server._RUNTIME == {}
    assert gpu == [True]
    assert models.read_meta(p)["max_ctx"] == 4096
    assert scan_log == []


def test_detect_gpus_cached_until_fresh(monkeypatch):
    calls = []
    csv = "0, FakeGPU, 16384, 8000, 8384, 12.0, 580.00, 4, 16\n"

    def fake_run(cmd, timeout=10):
        calls.append(list(cmd))
        if cmd and cmd[0] == "nvidia-smi" and any(str(part).startswith("--query-gpu") for part in cmd):
            return csv
        return ""

    monkeypatch.setattr(hw, "_run", fake_run)
    monkeypatch.setattr(hw, "_windows_video", lambda: [])
    monkeypatch.setattr(hw, "_amd_rocm", lambda: [])
    monkeypatch.setattr(hw, "_linux_lspci", lambda: [])
    monkeypatch.setattr(hw, "_apple", lambda: [])
    monkeypatch.setattr(hw, "os_name", lambda: "windows")
    monkeypatch.setattr(hw, "_gpu_cache", None)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    first = hw.detect_gpus()
    assert first and first[0]["name"] == "FakeGPU"
    n = sum(1 for c in calls if c and c[0] == "nvidia-smi")
    assert n >= 1
    first[0]["name"] = "mutated"
    second = hw.detect_gpus()
    assert second[0]["name"] == "FakeGPU"
    assert sum(1 for c in calls if c and c[0] == "nvidia-smi") == n
    hw.detect_gpus(fresh=True)
    assert sum(1 for c in calls if c and c[0] == "nvidia-smi") == n + 1
