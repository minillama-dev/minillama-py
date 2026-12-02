"""Tests for minillama.logs (Dev 2)."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minillama import config, logs


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    app = tmp_path / "Roaming"
    local = tmp_path / "Local"
    app.mkdir()
    local.mkdir()
    monkeypatch.setenv("APPDATA", str(app))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    # Isolate XDG paths on POSIX, where APPDATA/LOCALAPPDATA are not consulted.
    xdg = tmp_path / "xdg"
    (xdg / "config").mkdir(parents=True)
    (xdg / "data").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg / "data"))
    yield tmp_path
    logger = logging.getLogger(logs.LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    logger.filters.clear()
    logger.disabled = False


def test_setup_writes_to_logs_dir(isolated):
    logger = logs.setup()
    logger.info("hello from minillama")
    for handler in logger.handlers:
        handler.flush()
    path = logs.log_path()
    assert path.is_file()
    assert path.parent == config.logs_dir()
    text = path.read_text(encoding="utf-8")
    assert "hello from minillama" in text


def test_never_logs_prompt_text(isolated):
    logger = logs.setup()
    logger.info("prompt: super-secret-user-text")
    logger.info('{"prompt": "another-secret-phrase", "n": 1}')
    for handler in logger.handlers:
        handler.flush()
    text = logs.log_path().read_text(encoding="utf-8")
    assert "super-secret-user-text" not in text
    assert "another-secret-phrase" not in text
    assert "[redacted]" in text


def test_cleanup_deletes_logs_older_than_24h(isolated):
    logger = logs.setup()
    directory = config.logs_dir()
    old = directory / "minillama-old.log"
    new = directory / "minillama-new.log"
    old.write_text("old", encoding="utf-8")
    new.write_text("new", encoding="utf-8")
    old_mtime = time.time() - (25 * 3600)
    new_mtime = time.time() - (1 * 3600)
    # Release our handler file lock on Windows before utime/unlink of other files.
    for handler in list(logger.handlers):
        handler.flush()
    os_utime_ok = True
    import os

    os.utime(old, (old_mtime, old_mtime))
    os.utime(new, (new_mtime, new_mtime))
    deleted = logs.cleanup(max_age_hours=24)
    assert old in deleted
    assert not old.exists()
    assert new.exists()
    assert os_utime_ok


def test_logs_off_writes_nothing(isolated):
    config.update(logs="off")
    logger = logs.setup()
    logger.info("should not appear")
    assert logger.disabled is True
    directory = config.logs_dir()
    if directory.exists():
        assert list(directory.glob("*.log")) == []
