"""GitHub Releases-only auto-updater for MiniLlama (Python runtime).

Only official GitHub Releases are inspected — never git branches or third-party
package indices. Beta releases (any release marked prerelease or containing
'beta' in its title or tag) are strictly opt-in and skipped by default.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

from . import __version__, config

GITHUB_REPO = "minillama-dev/minillama-py"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases?per_page=20"
_ALLOWED_DOWNLOAD_PREFIXES = (
    f"https://github.com/{GITHUB_REPO}/releases/download/",
    "https://objects.githubusercontent.com/",
    "https://release-assets.githubusercontent.com/",
)

_LOCK = threading.Lock()
_CACHE_TTL = 300.0
_CACHE: dict[str, Any] = {"ts": 0.0, "releases": None}
_STATUS: dict[str, Any] = {
    "state": "idle",
    "progress": 0,
    "message": "Ready",
    "error": None,
    "target_tag": None,
    "target_version": None,
    "restart_required": False,
}

_SEMVER_RE = re.compile(
    r"v?(\d+)\.(\d+)\.(\d+)(?:[-._]?(?:(beta|alpha|rc)[-._]?(\d+)?))?",
    re.IGNORECASE,
)


def parse_version(raw: str, is_beta_hint: bool = False) -> tuple[int, int, int, int, int]:
    """Parse version string into sortable tuple (major, minor, patch, stability, pre_num).

    stability: 1 = stable (non-beta), 0 = beta/prerelease so stable 0.2.1 > 0.2.1-beta.
    """
    text = str(raw or "").strip()
    m = _SEMVER_RE.search(text)
    if not m:
        return (0, 0, 0, 0 if is_beta_hint else 1, 0)
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre_label = (m.group(4) or "").lower()
    pre_num = int(m.group(5)) if m.group(5) else 0
    is_pre = bool(pre_label) or is_beta_hint or ("beta" in text.lower())
    return (major, minor, patch, 0 if is_pre else 1, pre_num)


def is_beta_release(release: dict[str, Any]) -> bool:
    """Return True if a GitHub Release is a beta/prerelease (opt-in only)."""
    if bool(release.get("prerelease")):
        return True
    title = str(release.get("name") or "").lower()
    tag = str(release.get("tag_name") or "").lower()
    return ("beta" in title) or ("beta" in tag)


def is_newer_version(candidate_tag: str, current_ver: str, candidate_is_beta: bool = False) -> bool:
    cand = parse_version(candidate_tag, is_beta_hint=candidate_is_beta)
    cur = parse_version(current_ver, is_beta_hint=("beta" in str(current_ver).lower()))
    return cand > cur


def get_update_config() -> dict[str, Any]:
    cfg = config.load()
    include_beta = bool(cfg.get("app_update_include_beta", False))
    auto_mode = str(cfg.get("app_auto_update") or "check").lower()
    if auto_mode not in ("off", "check", "auto"):
        auto_mode = "check"
    return {
        "include_beta": include_beta,
        "auto_update": auto_mode,
    }


def set_update_config(
    *,
    include_beta: Optional[bool] = None,
    auto_update: Optional[str] = None,
) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    if include_beta is not None:
        patch["app_update_include_beta"] = bool(include_beta)
    if auto_update is not None:
        mode = str(auto_update).strip().lower()
        if mode not in ("off", "check", "auto"):
            raise ValueError("auto_update must be 'off', 'check', or 'auto'")
        patch["app_auto_update"] = mode
    if patch:
        config.update(**patch)
    return get_update_config()


def _fetch_releases(refresh: bool = False) -> list[dict[str, Any]]:
    now = time.time()
    with _LOCK:
        if not refresh and _CACHE["releases"] is not None and (now - _CACHE["ts"]) < _CACHE_TTL:
            return list(_CACHE["releases"])
    req = urllib.request.Request(
        RELEASES_API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"MiniLlama/{__version__}",
        },
    )
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    releases = [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
    with _LOCK:
        _CACHE["releases"] = releases
        _CACHE["ts"] = now
    return list(releases)


def _pick_wheel_asset(release: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    assets = release.get("assets") if isinstance(release.get("assets"), list) else []
    wheel: Optional[dict[str, Any]] = None
    sums: Optional[dict[str, Any]] = None
    for a in assets:
        if not isinstance(a, dict):
            continue
        name = str(a.get("name") or "")
        low = name.lower()
        if low.endswith(".whl") and "minillama" in low and wheel is None:
            wheel = a
        elif low == "sha256sums.txt":
            sums = a
    return wheel, sums


def select_best_release(
    releases: list[dict[str, Any]],
    *,
    current_version: str = __version__,
    include_beta: bool = False,
) -> tuple[Optional[dict[str, Any]], int]:
    """Select the newest eligible GitHub Release obeying the beta opt-in rule."""
    skipped_beta = 0
    best_rel: Optional[dict[str, Any]] = None
    best_key: Optional[tuple[int, int, int, int, int]] = None

    for rel in releases:
        if not isinstance(rel, dict) or bool(rel.get("draft")):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        if not tag:
            continue
        beta = is_beta_release(rel)
        if beta and not include_beta:
            skipped_beta += 1
            continue
        key = parse_version(tag, is_beta_hint=beta)
        if best_rel is None or (best_key is not None and key > best_key):
            best_rel = rel
            best_key = key

    return best_rel, skipped_beta


def check_for_updates(
    *,
    include_beta: Optional[bool] = None,
    refresh: bool = False,
    releases_override: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Check official GitHub Releases for a newer MiniLlama release."""
    ucfg = get_update_config()
    eff_beta = ucfg["include_beta"] if include_beta is None else bool(include_beta)

    try:
        releases = list(releases_override) if releases_override is not None else _fetch_releases(refresh=refresh)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "runtime": "python",
            "repo": GITHUB_REPO,
            "current_version": __version__,
            "include_beta": eff_beta,
            "auto_update": ucfg["auto_update"],
            "update_available": False,
            "error": str(exc),
        }

    best, skipped_beta = select_best_release(
        releases,
        current_version=__version__,
        include_beta=eff_beta,
    )
    if best is None:
        return {
            "ok": True,
            "runtime": "python",
            "repo": GITHUB_REPO,
            "current_version": __version__,
            "include_beta": eff_beta,
            "auto_update": ucfg["auto_update"],
            "update_available": False,
            "latest_version": __version__,
            "latest_tag": f"v{__version__}",
            "latest_title": "",
            "latest_is_beta": False,
            "release_url": f"https://github.com/{GITHUB_REPO}/releases",
            "asset_name": None,
            "asset_size": 0,
            "notes": "",
            "skipped_beta_count": skipped_beta,
        }

    tag = str(best.get("tag_name") or "").strip()
    beta = is_beta_release(best)
    wheel, _ = _pick_wheel_asset(best)
    avail = is_newer_version(tag, __version__, candidate_is_beta=beta)
    latest_ver = tag.lstrip("vV")

    return {
        "ok": True,
        "runtime": "python",
        "repo": GITHUB_REPO,
        "current_version": __version__,
        "include_beta": eff_beta,
        "auto_update": ucfg["auto_update"],
        "update_available": avail,
        "latest_version": latest_ver,
        "latest_tag": tag,
        "latest_title": str(best.get("name") or tag),
        "latest_is_beta": beta,
        "published_at": str(best.get("published_at") or ""),
        "release_url": str(best.get("html_url") or f"https://github.com/{GITHUB_REPO}/releases/tag/{tag}"),
        "asset_name": str(wheel.get("name")) if wheel else None,
        "asset_url": str(wheel.get("browser_download_url")) if wheel else None,
        "asset_size": int(wheel.get("size") or 0) if wheel else 0,
        "notes": str(best.get("body") or "")[:4000],
        "skipped_beta_count": skipped_beta,
    }


def update_status() -> dict[str, Any]:
    ucfg = get_update_config()
    with _LOCK:
        st = dict(_STATUS)
    st.update(
        runtime="python",
        repo=GITHUB_REPO,
        current_version=__version__,
        include_beta=ucfg["include_beta"],
        auto_update=ucfg["auto_update"],
    )
    return st


def _set_status(**kw: Any) -> None:
    with _LOCK:
        _STATUS.update(kw)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _expected_sha256(sums_url: str, asset_name: str) -> Optional[str]:
    if not sums_url.startswith(_ALLOWED_DOWNLOAD_PREFIXES):
        return None
    req = urllib.request.Request(sums_url, headers={"User-Agent": f"MiniLlama/{__version__}"})
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == asset_name:
            cand = parts[0].lower()
            if len(cand) == 64 and all(c in "0123456789abcdef" for c in cand):
                return cand
    return None


def start_update(*, include_beta: Optional[bool] = None) -> dict[str, Any]:
    """Download and install the latest eligible GitHub Release wheel in the background."""
    with _LOCK:
        if _STATUS.get("state") in ("checking", "downloading", "verifying", "applying"):
            return update_status()
        _STATUS.update(
            state="checking",
            progress=5,
            message="Checking official GitHub Releases…",
            error=None,
            restart_required=False,
        )

    def _worker() -> None:
        try:
            ucfg = get_update_config()
            eff_beta = ucfg["include_beta"] if include_beta is None else bool(include_beta)
            releases = _fetch_releases(refresh=True)
            best, _ = select_best_release(releases, current_version=__version__, include_beta=eff_beta)
            if best is None:
                _set_status(state="done", progress=100, message="No eligible release found.")
                return
            tag = str(best.get("tag_name") or "").strip()
            beta = is_beta_release(best)
            if not is_newer_version(tag, __version__, candidate_is_beta=beta):
                _set_status(
                    state="done",
                    progress=100,
                    target_tag=tag,
                    target_version=tag.lstrip("vV"),
                    message=f"MiniLlama v{__version__} is already up to date.",
                )
                return

            wheel, sums = _pick_wheel_asset(best)
            if not wheel or not wheel.get("browser_download_url"):
                raise RuntimeError(f"Release {tag} does not include a Python .whl asset.")

            dl_url = str(wheel["browser_download_url"])
            asset_name = str(wheel["name"])
            if not dl_url.startswith(_ALLOWED_DOWNLOAD_PREFIXES):
                raise RuntimeError("Blocked untrusted release asset URL.")

            updates_dir = config.data_dir() / "updates" / re.sub(r"[^A-Za-z0-9._-]", "_", tag)
            updates_dir.mkdir(parents=True, exist_ok=True)
            dest = updates_dir / asset_name

            _set_status(
                state="downloading",
                progress=15,
                target_tag=tag,
                target_version=tag.lstrip("vV"),
                message=f"Downloading {asset_name} ({tag})…",
            )
            req = urllib.request.Request(dl_url, headers={"User-Agent": f"MiniLlama/{__version__}"})
            with urllib.request.urlopen(req, timeout=120.0) as resp, dest.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or wheel.get("size") or 0)
                got = 0
                while True:
                    chunk = resp.read(1024 * 128)
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
                    if total > 0:
                        pct = 15 + int(min(55, (got / total) * 55))
                        _set_status(progress=pct)

            if sums and sums.get("browser_download_url"):
                _set_status(state="verifying", progress=75, message="Verifying SHA-256 checksum…")
                exp = _expected_sha256(str(sums["browser_download_url"]), asset_name)
                if exp:
                    actual = _sha256_file(dest)
                    if actual != exp:
                        dest.unlink(missing_ok=True)
                        raise RuntimeError("SHA-256 checksum mismatch for downloaded release wheel.")

            _set_status(state="applying", progress=85, message=f"Installing {asset_name}…")
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", "--no-deps", str(dest)],
                capture_output=True,
                text=True,
                timeout=180,
                creationflags=creation,
            )
            if res.returncode != 0:
                raise RuntimeError((res.stderr or res.stdout or "pip install failed")[-400:])

            _set_status(
                state="done",
                progress=100,
                restart_required=True,
                message=f"Updated to {tag}. Restart MiniLlama to use the new version.",
            )
        except Exception as exc:  # noqa: BLE001
            _set_status(state="error", progress=0, error=str(exc), message=f"Update failed: {exc}")

    threading.Thread(target=_worker, name="minillama-app-updater", daemon=True).start()
    return update_status()
