"""Dev 2: log handler follows the current log path."""
import logging


def test_handler_follows_home(tmp_path, monkeypatch):
    from minillama import logs
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "a"))
    log = logs.setup("minillama.t_live")
    log.info("one")
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "b"))
    log.info("two")
    for h in log.handlers:
        h.flush()
    assert "one" in "".join(p.read_text() for p in (tmp_path / "a").rglob("*.log"))
    assert "two" in "".join(p.read_text() for p in (tmp_path / "b").rglob("*.log"))


def test_no_real_log_under_pytest(tmp_path, monkeypatch):
    from pathlib import Path
    from minillama import logs
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "c"))
    log = logs.setup("minillama.t_guard")
    real = Path.home() / "minillama-dev2-should-not-exist.log"
    monkeypatch.setattr(logs, "log_path", lambda: real)
    log.info("leak")
    assert not real.exists()
