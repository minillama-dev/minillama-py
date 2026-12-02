"""Tests for minillama.config (Dev 2). Fixtures live in this file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minillama import config


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    app = tmp_path / "Roaming"
    local = tmp_path / "Local"
    app.mkdir()
    local.mkdir()
    monkeypatch.setenv("APPDATA", str(app))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    # These path assertions describe the Windows layout; exercise it explicitly
    # when the suite runs on a Linux CI host.
    monkeypatch.setattr(config.sys, "platform", "win32")
    return tmp_path


def test_load_creates_defaults(isolated):
    cfg = config.load()
    path = config.config_path()
    assert path.is_file()
    assert path.parent == isolated / "Roaming" / "MiniLlama"
    assert cfg["whitelist"] == config.DEFAULT_WHITELIST
    assert cfg["outbound_whitelist"] == config.DEFAULT_WHITELIST
    assert "*.huggingface.co" in cfg["whitelist"]
    assert "*.hf.co" in cfg["whitelist"]
    assert "*.github.com" in cfg["whitelist"]
    assert "*.githubusercontent.com" in cfg["whitelist"]
    assert cfg["denied_hosts"] == []
    assert cfg["webui"] is True
    assert cfg["host"] == "127.0.0.1"
    assert cfg["port"] == 11434
    assert cfg["internal_port"] == 11436
    assert cfg["fa"] is True
    assert cfg["cache_type"] == "f16"
    assert cfg["keep_alive"] is True
    assert cfg["idle_unload_minutes"] == 0
    assert cfg["max_loaded_models"] == 1
    assert cfg["split_mode"] == "layer"


def test_data_dir_paths_under_localappdata(isolated):
    cfg = config.load()
    local = isolated / "Local" / "MiniLlama"
    assert Path(cfg["engine_dir"]) == local / "engine"
    assert Path(cfg["models_dir"]) == local / "models"
    assert Path(cfg["logs_dir"]) == local / "logs"
    assert config.engine_dir() == local / "engine"
    assert config.models_dir() == local / "models"
    assert config.logs_dir() == local / "logs"
    assert config.data_dir() == local
    assert (local / "engine").is_dir()
    assert (local / "models").is_dir()
    assert (local / "logs").is_dir()


def test_save_roundtrip_and_atomic(isolated):
    cfg = config.load()
    cfg["webui"] = False
    cfg["port"] = 11434
    config.save(cfg)
    leftovers = list((config.app_dir()).glob(".config.*.tmp"))
    assert leftovers == []
    loaded = config.load()
    assert loaded["webui"] is False
    assert loaded["port"] == 11434
    raw = json.loads(config.config_path().read_text(encoding="utf-8"))
    assert raw["webui"] is False


def test_update_and_get(isolated):
    config.load()
    config.update(webui=False, port=11434)
    assert config.get("webui") is False
    assert config.get("port") == 11434
    assert config.get("missing", "x") == "x"


def test_missing_keys_filled_from_defaults(isolated):
    config.load()
    config.save({"port": 9999})
    loaded = config.load()
    assert loaded["port"] == 9999
    assert loaded["fa"] is True
    assert loaded["cache_type"] == "f16"
    assert loaded["whitelist"] == config.DEFAULT_WHITELIST


def test_load_does_not_mutate_defaults(isolated):
    cfg = config.load()
    cfg["whitelist"].append("evil.example")
    again = config.load()
    assert "evil.example" not in again["whitelist"]


def test_outbound_whitelist_alias_on_load(isolated):
    config.load()
    config.save({"outbound_whitelist": ["api.github.com"], "port": 11434})
    loaded = config.load()
    assert "api.github.com" in loaded["whitelist"]
    assert "api.github.com" in loaded["outbound_whitelist"]
    # Missing default wildcards are merged in; the exact entry is kept.
    for host in config.DEFAULT_WHITELIST:
        assert host in loaded["whitelist"]
    assert loaded["port"] == 11434


def test_load_merges_missing_default_hosts(isolated):
    config.load()
    config.save({
        "whitelist": ["api.github.com", "my-mirror.example"],
        "denied_hosts": [],
    })
    loaded = config.load()
    assert "api.github.com" in loaded["whitelist"]
    assert "my-mirror.example" in loaded["whitelist"]
    for host in config.DEFAULT_WHITELIST:
        assert host in loaded["whitelist"]


def test_load_does_not_merge_denied_default_hosts(isolated):
    config.load()
    config.save({
        "whitelist": ["api.github.com"],
        "denied_hosts": ["*.hf.co", "*.github.com"],
    })
    loaded = config.load()
    assert "*.hf.co" not in loaded["whitelist"]
    assert "*.github.com" not in loaded["whitelist"]
    assert "*.huggingface.co" in loaded["whitelist"]
    assert "*.githubusercontent.com" in loaded["whitelist"]
    assert loaded["denied_hosts"] == ["*.hf.co", "*.github.com"]
    assert "api.github.com" in loaded["whitelist"]


def test_legacy_mtp_off_migrates_into_speculation_mode(tmp_path, monkeypatch):
    from minillama import config
    p = tmp_path / "config.json"
    monkeypatch.setattr(config, "config_path", lambda: p)
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path / "data")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('{"mtp": "off"}', encoding="utf-8")
    cfg = config.load()
    assert cfg["speculation_mode"] == "off"
