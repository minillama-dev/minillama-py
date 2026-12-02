"""The only MiniLlama module allowed to make outbound HTTP requests.

Every request is checked against config.json's whitelist (exact hosts or
``*.example.com`` wildcards). Redirects are followed manually so each hop
is checked too. Authorization and Cookie are dropped on a cross-host redirect.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

from minillama import config

ProgressCallback = Callable[[int, int | None], None]

DEFAULT_TIMEOUT = 60
DEFAULT_DOWNLOAD_TIMEOUT = 300
MAX_REDIRECTS = 10
CHUNK_SIZE = 256 * 1024
USER_AGENT = "MiniLlama"
_HOP_SECRET_HEADERS = ("authorization", "cookie")


class WhitelistError(Exception):
    """Raised when a URL's host is not on the outbound whitelist."""

    def __init__(self, url: str, host: str | None = None) -> None:
        self.url = url
        self.host = host
        label = host or url
        super().__init__(
            f"Blocked host '{label}' (not in whitelist). "
            f"Allow it with: minillama net allow {label}"
        )


def _normalize_host(host_or_url: str) -> str:
    text = (host_or_url or "").strip()
    if not text:
        return ""
    if "://" in text:
        parsed = urlparse(text)
        host = parsed.hostname or ""
    else:
        host = text.split("/")[0]
        if host.startswith("[") and "]" in host:
            host = host[1 : host.index("]")]
        elif not host.startswith("*."):
            host = host.split(":")[0]
        else:
            # Keep wildcard patterns like *.github.com intact.
            remainder = host[2:]
            if ":" in remainder and not remainder.endswith("]"):
                host = "*." + remainder.split(":")[0]
    return host.strip().lower()


def host_matches(host: str, pattern: str) -> bool:
    """True if *host* matches a whitelist pattern.

    ``*.example.com`` matches ``example.com`` and any subdomain. An exact
    entry like ``example.com`` also allows subdomains (label-aware suffix),
    so ``cdn.example.com`` matches ``example.com`` but ``evilexample.com``
    does not.
    """
    host = (host or "").strip().lower().rstrip(".")
    pattern = (pattern or "").strip().lower().rstrip(".")
    if not host or not pattern:
        return False
    if pattern.startswith("*."):
        base = pattern[2:]
        if not base or "*" in base:
            return False
        pattern = base
    return host == pattern or host.endswith("." + pattern)


def _denied_hosts() -> list[str]:
    cfg = config.load()
    return [str(h).strip().lower() for h in (cfg.get("denied_hosts") or []) if str(h).strip()]


def list_hosts() -> list[str]:
    """Return a copy of the outbound whitelist."""
    cfg = config.load()
    hosts = cfg.get("whitelist") or cfg.get("outbound_whitelist") or []
    return [str(h).strip().lower() for h in hosts if str(h).strip()]


def is_allowed(url_or_host: str) -> bool:
    """True if the host (or the host of a URL) is on the whitelist and not denied."""
    host = _normalize_host(url_or_host)
    if not host:
        return False
    if any(host_matches(host, pattern) for pattern in _denied_hosts()):
        return False
    return any(host_matches(host, pattern) for pattern in list_hosts())


def _save_lists(hosts: list[str], denied: list[str]) -> list[str]:
    cfg = config.load()
    cfg["whitelist"] = list(hosts)
    cfg["outbound_whitelist"] = list(hosts)
    cfg["denied_hosts"] = list(denied)
    config.save(cfg)
    return list(hosts)


def allow(host: str) -> list[str]:
    """Add a host to the whitelist, remove it from denied_hosts, and save."""
    host = _normalize_host(host)
    if not host:
        raise ValueError("host must not be empty")
    current = list_hosts()
    if host not in current:
        current.append(host)
    denied = [h for h in _denied_hosts() if h != host]
    return _save_lists(current, denied)


def deny(host: str) -> list[str]:
    """Remove a host from the whitelist, append it to denied_hosts, and save."""
    host = _normalize_host(host)
    if not host:
        raise ValueError("host must not be empty")
    current = [h for h in list_hosts() if h != host]
    denied = _denied_hosts()
    if host not in denied:
        denied.append(host)
    return _save_lists(current, denied)


def _check_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise WhitelistError(url, parsed.hostname)
    host = (parsed.hostname or "").lower()
    if not host:
        raise WhitelistError(url, None)
    if not is_allowed(host):
        raise WhitelistError(url, host)
    return host


def _safe_close(resp: requests.Response) -> None:
    try:
        if getattr(resp, "raw", None) is None:
            resp._content_consumed = True
        resp.close()
    except Exception:
        pass


def _iter_chunks(resp: requests.Response, chunk_size: int) -> Iterator[bytes]:
    if getattr(resp, "raw", None) is None:
        data = resp.content or b""
        for i in range(0, len(data), chunk_size):
            yield data[i : i + chunk_size]
        return
    for chunk in resp.iter_content(chunk_size=chunk_size):
        if chunk:
            yield chunk


def _drop_hop_secrets(headers: dict[str, str]) -> None:
    for key in list(headers):
        if key.lower() in _HOP_SECRET_HEADERS:
            headers.pop(key, None)


def _request(method: str, url: str, **kwargs: Any) -> requests.Response:
    timeout = kwargs.pop("timeout", DEFAULT_TIMEOUT)
    headers = dict(kwargs.pop("headers", None) or {})
    headers.setdefault("User-Agent", USER_AGENT)
    kwargs.pop("allow_redirects", None)
    stream = bool(kwargs.pop("stream", False))
    data = kwargs.pop("data", None)
    params = kwargs.pop("params", None)

    current_url = url
    current_method = method.upper()
    current_data = data
    for _ in range(MAX_REDIRECTS):
        _check_url(current_url)
        resp = requests.request(
            current_method,
            current_url,
            headers=headers,
            timeout=timeout,
            stream=stream,
            allow_redirects=False,
            data=current_data,
            params=params,
            **kwargs,
        )
        if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location") or resp.headers.get("location")
            _safe_close(resp)
            if not location:
                raise requests.exceptions.HTTPError(
                    f"redirect with no Location header from {current_url}",
                    response=resp,
                )
            next_url = urljoin(current_url, location)
            prev_host = (urlparse(current_url).hostname or "").lower()
            next_host = (urlparse(next_url).hostname or "").lower()
            if next_host != prev_host:
                _drop_hop_secrets(headers)
            current_url = next_url
            if resp.status_code in (301, 302, 303) and current_method not in ("GET", "HEAD"):
                current_method = "GET"
                current_data = None
            params = None
            continue
        return resp
    raise requests.exceptions.TooManyRedirects(f"exceeded {MAX_REDIRECTS} redirects for {url}")


def get(url: str, **kwargs: Any) -> requests.Response:
    """GET *url* if every hop is on the whitelist.

    Keyword arguments are passed to requests (timeout, headers, stream, params).
    allow_redirects is ignored; redirects are followed manually after a whitelist check.
    Pass method='HEAD' for a headers-only request.
    """
    method = kwargs.pop("method", "GET")
    return _request(str(method).upper(), url, **kwargs)


def _normalize_sha256(value: str) -> str:
    text = value.strip().lower()
    if text.startswith("sha256:"):
        text = text.split(":", 1)[1]
    return text


def download(
    url: str,
    dest: str | Path,
    *,
    resume: bool = False,
    progress: ProgressCallback | None = None,
    timeout: float | None = DEFAULT_DOWNLOAD_TIMEOUT,
    sha256: str | None = None,
    **kwargs: Any,
) -> Path:
    """Stream *url* to *dest*.

    If *dest* is a directory, the filename is taken from the URL path.
    When *resume* is True and *dest* already exists, a Range request is used.
    *progress* is called as progress(bytes_done, bytes_total_or_None).
    If *sha256* is set, the finished file is checked against it; a mismatch
    deletes the downloaded file and raises ValueError.
    """
    kwargs.pop("allow_redirects", None)
    dest_path = Path(dest)
    if dest_path.is_dir() or str(dest).endswith(("/", "\\")):
        name = Path(urlparse(url).path).name or "download"
        dest_path = dest_path / name
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    headers = dict(kwargs.pop("headers", None) or {})
    existing = 0
    mode = "wb"
    if resume and dest_path.is_file():
        existing = dest_path.stat().st_size
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"

    resp = get(url, stream=True, timeout=timeout, headers=headers or None, **kwargs)
    if resume and existing and resp.status_code == 416:
        _safe_close(resp)
        headers.pop("Range", None)
        existing = 0
        mode = "wb"
        resp = get(url, stream=True, timeout=timeout, headers=headers or None, **kwargs)
    try:
        if resume and existing and resp.status_code == 200:
            existing = 0
            mode = "wb"
        if resp.status_code >= 400:
            resp.raise_for_status()

        total: int | None = None
        if resp.status_code == 206:
            content_range = resp.headers.get("Content-Range") or ""
            if "/" in content_range:
                try:
                    total = int(content_range.rsplit("/", 1)[1])
                except ValueError:
                    total = None
        else:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = int(cl) + existing

        hasher = hashlib.sha256() if sha256 else None
        if hasher and mode == "ab" and dest_path.is_file():
            with dest_path.open("rb") as existing_fh:
                for chunk in iter(lambda: existing_fh.read(CHUNK_SIZE), b""):
                    hasher.update(chunk)

        done = existing
        if progress is not None:
            progress(done, total)

        with dest_path.open(mode) as fh:
            for chunk in _iter_chunks(resp, CHUNK_SIZE):
                fh.write(chunk)
                if hasher is not None:
                    hasher.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
    finally:
        _safe_close(resp)

    if hasher is not None and sha256:
        got = hasher.hexdigest()
        expect = _normalize_sha256(sha256)
        if got != expect:
            try:
                dest_path.unlink()
            except OSError:
                pass
            raise ValueError(
                f"sha256 mismatch for {dest_path.name}: expected {expect}, got {got}"
            )
    return dest_path
