"""Load and save MiniLlama's config.json.

Folders per OS (override both with the MINILLAMA_HOME environment variable):
    Windows: config %APPDATA%\\MiniLlama, data %LOCALAPPDATA%\\MiniLlama
    macOS:   ~/Library/Application Support/MiniLlama (config and data)
    Linux:   $XDG_CONFIG_HOME/minillama (~/.config), data $XDG_DATA_HOME/minillama (~/.local/share)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# Wildcards match the bare domain and any subdomain (dot-boundary).
# Exact host entries already in a user's list are left in place.
DEFAULT_WHITELIST: list[str] = [
    "*.huggingface.co",
    "*.hf.co",
    "*.github.com",
    "*.githubusercontent.com",
]

DEFAULT_PORT = 11434
DEFAULT_INTERNAL_PORT = 11436

# Canonical key first, older/alias key second. load() accepts either.
_ALIASES = (
    ("whitelist", "outbound_whitelist"),
    ("fa", "flash_attention"),
    ("cache_type", "kv_cache_type"),
    ("internal_port", "llama_port"),
)


def _appdata() -> Path:
    raw = os.environ.get("APPDATA")
    if raw:
        return Path(raw)
    return Path.home() / "AppData" / "Roaming"


def _localappdata() -> Path:
    raw = os.environ.get("LOCALAPPDATA")
    if raw:
        return Path(raw)
    return Path.home() / "AppData" / "Local"


def _platform() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def _xdg(var: str, fallback: str) -> Path:
    raw = os.environ.get(var)
    if raw and os.path.isabs(raw):
        return Path(raw)
    return Path.home() / fallback


def _home_override() -> Path | None:
    raw = os.environ.get("MINILLAMA_HOME")
    return Path(raw).expanduser() if raw else None


def app_dir() -> Path:
    """Directory for config.json (Windows: %APPDATA%\\MiniLlama)."""
    override = _home_override()
    if override:
        return override
    plat = _platform()
    if plat == "windows":
        return _appdata() / "MiniLlama"
    if plat == "macos":
        return Path.home() / "Library" / "Application Support" / "MiniLlama"
    return _xdg("XDG_CONFIG_HOME", ".config") / "minillama"


def data_dir() -> Path:
    """Root data directory for engine, models and logs (Windows: %LOCALAPPDATA%\\MiniLlama)."""
    override = _home_override()
    if override:
        return override
    plat = _platform()
    if plat == "windows":
        return _localappdata() / "MiniLlama"
    if plat == "macos":
        return Path.home() / "Library" / "Application Support" / "MiniLlama"
    return _xdg("XDG_DATA_HOME", ".local/share") / "minillama"


def config_path() -> Path:
    """Full path to config.json."""
    return app_dir() / "config.json"


def _norm_host_list(hosts: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in hosts or []:
        host = str(item).strip().lower()
        if not host or host in seen:
            continue
        seen.add(host)
        out.append(host)
    return out


def default_config() -> dict[str, Any]:
    """Return a new dict of default settings (paths follow the current env).

    Canonical keys include ``port`` (11434), ``internal_port`` (11436),
    ``fa`` (True), ``cache_type`` (``f16``), and ``whitelist``. Older
    aliases (``flash_attention``, ``kv_cache_type``, ``llama_port``,
    ``outbound_whitelist``) are also present.
    """
    root = data_dir()
    whitelist = list(DEFAULT_WHITELIST)
    return {
        "whitelist": list(whitelist),
        "outbound_whitelist": list(whitelist),
        "denied_hosts": [],
        "engine_dir": str(root / "engine"),
        "models_dir": str(root / "models"),
        "logs_dir": str(root / "logs"),
        "webui": True,
        "host": "127.0.0.1",
        "port": DEFAULT_PORT,
        "internal_port": DEFAULT_INTERNAL_PORT,
        "llama_port": DEFAULT_INTERNAL_PORT,
        "fa": True,
        "flash_attention": True,
        "cache_type": "f16",
        "kv_cache_type": "f16",
        "cache_type_custom": False,
        "performance_profile": "turbo",
        "speculation_mode": "auto",
        "backend_sampling": False,
        "process_priority": "normal",
        "numa_mode": "auto",
        "cache_reuse": 0,
        "threads": None,
        "threads_batch": None,
        "batch_size": None,
        "ubatch_size": None,
        "keep_alive": True,
        "idle_unload_minutes": 0,
        "max_loaded_models": 1,
        "split_mode": "layer",
        "loop_gpu_placement": "auto",
        # llama.cpp build flavour: auto, cuda, rocm, vulkan, sycl, metal or cpu.
        "backend": "auto",
        # Additional engines (engines.py): per-model answers, and whether to ask at all.
        "engine_choice": {},
        "engine_prompt": True,
        "logs": "on",
        # Phone link / LAN dashboard. Off by default; token is created on first enable.
        "lan_mode": False,
    }


def _sync_aliases(cfg: dict[str, Any], saved: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fill canonical keys from aliases (and the other way around).

    If *saved* is given, a key present in the file wins over defaults already
    in *cfg*. ``outbound_whitelist`` is accepted as an alias of ``whitelist``.
    """
    source = saved if saved is not None else cfg
    for canon, alias in _ALIASES:
        if canon in source:
            cfg[canon] = source[canon]
            if alias not in source:
                cfg[alias] = source[canon]
            else:
                cfg[alias] = source[alias]
        elif alias in source:
            cfg[canon] = source[alias]
            cfg[alias] = source[alias]
        else:
            if canon in cfg and alias not in cfg:
                cfg[alias] = cfg[canon]
            elif alias in cfg and canon not in cfg:
                cfg[canon] = cfg[alias]
    return cfg


def _merge_default_hosts(cfg: dict[str, Any]) -> bool:
    """Add any missing default whitelist entries the user has not denied.

    Exact entries already in the list are kept. Returns True if the list changed.
    """
    denied = _norm_host_list(cfg.get("denied_hosts"))
    cfg["denied_hosts"] = list(denied)
    denied_set = set(denied)
    whitelist = [str(h).strip() for h in (cfg.get("whitelist") or []) if str(h).strip()]
    existing = {h.lower() for h in whitelist}
    added = False
    for host in DEFAULT_WHITELIST:
        key = host.lower()
        if key in existing or key in denied_set:
            continue
        whitelist.append(host)
        existing.add(key)
        added = True
    cfg["whitelist"] = whitelist
    cfg["outbound_whitelist"] = list(whitelist)
    return added


def load() -> dict[str, Any]:
    """Load config.json, creating it with defaults if it does not exist.

    Missing keys are filled from defaults. Missing default whitelist hosts are
    merged in unless they appear in ``denied_hosts``. The returned dict is a copy.
    Accepts ``outbound_whitelist`` as an alias of ``whitelist``.
    """
    path = config_path()
    defaults = default_config()
    if not path.is_file():
        save(defaults)
        return default_config()
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config is not a JSON object: {path}")
    merged = {**defaults, **data}
    _sync_aliases(merged, saved=data)
    # Migrate the old global MTP off switch. Older configs did not have the
    # generalized speculation selector, so the new default must not overwrite
    # an intentional legacy opt-out.
    if "speculation_mode" not in data and str(data.get("mtp", "")).lower() == "off":
        merged["speculation_mode"] = "off"
    changed = _merge_default_hosts(merged)
    if changed:
        save(merged)
    return merged


def save(cfg: dict[str, Any]) -> None:
    """Atomically write config.json (temp file in the same directory, then replace)."""
    _sync_aliases(cfg)
    if "denied_hosts" in cfg:
        cfg["denied_hosts"] = _norm_host_list(cfg.get("denied_hosts"))
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".config.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def get(key: str, default: Any = None) -> Any:
    """Return one config value, or *default* if the key is absent."""
    cfg = load()
    if key in cfg:
        return cfg[key]
    for canon, alias in _ALIASES:
        if key == canon and alias in cfg:
            return cfg[alias]
        if key == alias and canon in cfg:
            return cfg[canon]
    return default


def update(**kwargs: Any) -> dict[str, Any]:
    """Set one or more keys, save, and return the updated config."""
    cfg = load()
    cfg.update(kwargs)
    _sync_aliases(cfg, saved=kwargs)
    save(cfg)
    return cfg


def engine_dir() -> Path:
    """llama.cpp builds directory (config engine_dir). Created if missing."""
    path = Path(load()["engine_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    """GGUF model store (config models_dir). Created if missing."""
    path = Path(load()["models_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    """Log directory (config logs_dir). Created if missing."""
    path = Path(load()["logs_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path
