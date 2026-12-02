"""Local logging for MiniLlama.

Logs go under the configured logs directory, never include prompt or response
text, and files older than 24 hours are deleted on setup (call cleanup() hourly
from the daemon as well). config "logs": "off" disables logging entirely.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

from minillama import config

LOGGER_NAME = "minillama"
DEFAULT_MAX_AGE_HOURS = 24

# Redact prompt/response text if a caller accidentally logs it.
_REDACT_PATTERNS = (
    re.compile(
        r'(?is)("(?:user_)?(?:prompt|response|completion|messages|content)"\s*:\s*)"(?:\\.|[^"\\])*"'
    ),
    re.compile(
        r"(?im)\b((?:user[-_ ]|system[-_ ]|assistant[-_ ])?(?:prompt|response|completion)\s*[:=]\s*)(.+)$"
    ),
)


class PrivacyFilter(logging.Filter):
    """Drop or redact records that look like they contain prompt or response text."""

    def filter(self, record: logging.LogRecord) -> bool:
        if any(hasattr(record, key) for key in ("prompt", "response", "messages")):
            for key in ("prompt", "response", "messages"):
                if hasattr(record, key):
                    setattr(record, key, "[redacted]")
        try:
            text = record.getMessage()
        except Exception:
            return True
        redacted = _redact(text)
        if redacted != text:
            record.msg = redacted
            record.args = ()
        return True


def _redact(text: str) -> str:
    out = text
    out = _REDACT_PATTERNS[0].sub(r'\1"[redacted]"', out)
    out = _REDACT_PATTERNS[1].sub(r"\1[redacted]", out)
    return out


def log_path() -> Path:
    """Path of today's log file (may not exist yet)."""
    from datetime import datetime

    return config.logs_dir() / f"minillama-{datetime.now().strftime('%Y-%m-%d')}.log"


def cleanup(max_age_hours: float = DEFAULT_MAX_AGE_HOURS) -> list[Path]:
    """Delete *.log files in the logs directory older than *max_age_hours*.

    Returns the list of paths that were removed.
    """
    deleted: list[Path] = []
    try:
        directory = config.logs_dir()
    except Exception:
        return deleted
    if not directory.is_dir():
        return deleted
    cutoff = time.time() - (max_age_hours * 3600)
    for path in directory.glob("*.log"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                deleted.append(path)
        except OSError:
            continue
    return deleted


def _logs_disabled() -> bool:
    value = config.get("logs", "on")
    if isinstance(value, str):
        return value.strip().lower() in {"off", "none", "disabled", "false", "0"}
    return value in (False, 0, None)



def clear() -> int:
    """Delete *.log files in the logs directory. Returns how many were removed."""
    directory = config.logs_dir()
    if not directory.is_dir():
        return 0
    removed = 0
    for path in directory.glob("*.log"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


class _LiveFileHandler(logging.FileHandler):
    """File handler that follows log_path(): starts a new file after midnight
    (a daemon left running kept writing yesterday's file) and after the data
    folder changes. Under pytest it only writes inside a test MINILLAMA_HOME, so
    test runs never land in the real log."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            want = os.path.abspath(str(log_path()))
        except Exception:  # noqa: BLE001
            want = self.baseFilename
        if os.environ.get("PYTEST_CURRENT_TEST"):
            import tempfile
            tmp = os.path.normcase(str(Path(tempfile.gettempdir()).resolve()))
            want_resolved = os.path.normcase(str(Path(want).resolve()))
            if not want_resolved.startswith(tmp):
                return  # a test that didn't isolate its folders: keep the real log clean
        if want != self.baseFilename:
            self.acquire()
            try:
                if self.stream:
                    self.stream.close()
                    self.stream = None  # type: ignore[assignment]
                os.makedirs(os.path.dirname(want), exist_ok=True)
                self.baseFilename = want
            finally:
                self.release()
        super().emit(record)


def setup(name: str = LOGGER_NAME) -> logging.Logger:
    """Configure the MiniLlama logger, clean old logs, and return it."""
    cleanup()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # Drop handlers we added earlier so repeated setup() (and tests) stay clean.
    for handler in list(logger.handlers):
        if getattr(handler, "_minillama", False):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
    if _logs_disabled():
        logger.disabled = True
        return logger
    logger.disabled = False
    if not any(isinstance(f, PrivacyFilter) for f in logger.filters):
        logger.addFilter(PrivacyFilter())
    directory = config.logs_dir()
    directory.mkdir(parents=True, exist_ok=True)
    handler = _LiveFileHandler(log_path(), encoding="utf-8", delay=True)
    handler._minillama = True  # type: ignore[attr-defined]
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    handler.addFilter(PrivacyFilter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """Return the MiniLlama logger, calling setup() if it has no handlers yet."""
    logger = logging.getLogger(name)
    if logger.disabled:
        return logger
    if not any(getattr(h, "_minillama", False) for h in logger.handlers):
        return setup(name)
    return logger
