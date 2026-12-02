"""Tests for minillama.net (Dev 2). All network I/O is mocked."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minillama import config, net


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
    config.load()
    return tmp_path


def _response(status: int, headers=None, content: bytes = b"ok", url: str = "https://api.github.com/x"):
    resp = requests.Response()
    resp.status_code = status
    resp.headers.update(headers or {})
    resp._content = content
    resp.url = url
    resp.reason = "OK" if status < 400 else "Error"
    return resp


def test_non_whitelisted_host_is_refused(isolated, monkeypatch):
    called = []

    def fake_request(*args, **kwargs):
        called.append((args, kwargs))
        return _response(200)

    monkeypatch.setattr(net.requests, "request", fake_request)
    with pytest.raises(net.WhitelistError) as exc:
        net.get("https://evil.example.com/secret")
    assert exc.value.host == "evil.example.com"
    assert str(exc.value) == (
        "Blocked host 'evil.example.com' (not in whitelist). "
        "Allow it with: minillama net allow evil.example.com"
    )
    assert called == []


def test_redirect_to_non_whitelisted_host_is_refused(isolated, monkeypatch):
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append(url)
        if url.startswith("https://github.com/"):
            return _response(
                302,
                headers={"Location": "https://evil.example.com/payload"},
                url=url,
            )
        return _response(200, content=b"should-not-happen", url=url)

    monkeypatch.setattr(net.requests, "request", fake_request)
    with pytest.raises(net.WhitelistError) as exc:
        net.get("https://github.com/ggml-org/llama.cpp")
    assert exc.value.host == "evil.example.com"
    assert "Blocked host 'evil.example.com' (not in whitelist)." in str(exc.value)
    assert "minillama net allow evil.example.com" in str(exc.value)
    assert calls == ["https://github.com/ggml-org/llama.cpp"]


def test_redirect_to_whitelisted_host_is_followed(isolated, monkeypatch):
    def fake_request(method, url, **kwargs):
        assert kwargs.get("allow_redirects") is False
        if url == "https://github.com/releases/x":
            return _response(
                302,
                headers={"Location": "https://objects.githubusercontent.com/file.bin"},
                url=url,
            )
        if url == "https://objects.githubusercontent.com/file.bin":
            return _response(200, content=b"payload", url=url)
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(net.requests, "request", fake_request)
    resp = net.get("https://github.com/releases/x")
    assert resp.status_code == 200
    assert resp.content == b"payload"


def test_cross_host_redirect_drops_authorization_and_cookie(isolated, monkeypatch):
    seen = []

    def fake_request(method, url, **kwargs):
        headers = dict(kwargs.get("headers") or {})
        seen.append((url, headers))
        if url == "https://github.com/releases/x":
            return _response(
                302,
                headers={"Location": "https://release-assets.githubusercontent.com/file.bin"},
                url=url,
            )
        if url == "https://release-assets.githubusercontent.com/file.bin":
            return _response(200, content=b"payload", url=url)
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(net.requests, "request", fake_request)
    resp = net.get(
        "https://github.com/releases/x",
        headers={"Authorization": "token secret", "Cookie": "sid=1", "X-Keep": "yes"},
    )
    assert resp.status_code == 200
    assert seen[0][0] == "https://github.com/releases/x"
    assert seen[0][1].get("Authorization") == "token secret"
    assert seen[0][1].get("Cookie") == "sid=1"
    assert seen[1][0] == "https://release-assets.githubusercontent.com/file.bin"
    lowered = {k.lower() for k in seen[1][1]}
    assert "authorization" not in lowered
    assert "cookie" not in lowered
    assert seen[1][1].get("X-Keep") == "yes"


def test_allow_deny_list(isolated):
    hosts = net.list_hosts()
    assert "*.github.com" in hosts
    assert "evil.example" not in hosts
    net.allow("evil.example")
    assert "evil.example" in net.list_hosts()
    assert "evil.example" not in config.load()["denied_hosts"]
    net.deny("evil.example")
    assert "evil.example" not in net.list_hosts()
    assert "evil.example" in config.load()["denied_hosts"]
    # deny is idempotent and stays recorded
    net.deny("evil.example")
    assert config.load()["denied_hosts"].count("evil.example") == 1
    assert "*.github.com" in net.list_hosts()
    net.allow("evil.example")
    assert "evil.example" in net.list_hosts()
    assert "evil.example" not in config.load()["denied_hosts"]


def test_deny_blocks_even_when_wildcard_allows(isolated, monkeypatch):
    net.deny("api.github.com")
    assert net.is_allowed("api.github.com") is False
    assert net.is_allowed("github.com") is True
    monkeypatch.setattr(net.requests, "request", lambda *a, **k: _response(200))
    with pytest.raises(net.WhitelistError) as exc:
        net.get("https://api.github.com/repos")
    assert exc.value.host == "api.github.com"
    # load() must not merge the exact host back, and *.github.com stays
    assert "*.github.com" in config.load()["whitelist"]
    assert "api.github.com" in config.load()["denied_hosts"]


def test_wildcard_matches_bare_domain_and_subdomains(isolated):
    assert net.is_allowed("huggingface.co") is True
    assert net.is_allowed("cdn-lfs.huggingface.co") is True
    assert net.is_allowed("https://us.aws.cdn.hf.co/file.gguf") is True
    assert net.is_allowed("hf.co") is True
    assert net.is_allowed("github.com") is True
    assert net.is_allowed("api.github.com") is True
    assert net.is_allowed("release-assets.githubusercontent.com") is True
    assert net.is_allowed("objects.githubusercontent.com") is True


def test_wildcard_rejects_lookalike_domains(isolated):
    assert net.is_allowed("evilhuggingface.co") is False
    assert net.is_allowed("huggingface.co.evil.com") is False
    assert net.is_allowed("notgithub.com") is False
    assert net.is_allowed("evilgithubusercontent.com") is False
    assert net.is_allowed("github.com.attacker.test") is False
    assert net.is_allowed("hf.com") is False
    # Prefix without a dot boundary must not match *.hf.co
    assert net.host_matches("evilhf.co", "*.hf.co") is False
    assert net.host_matches("cdn.hf.co", "*.hf.co") is True
    assert net.host_matches("hf.co", "*.hf.co") is True


def test_download_streams_and_optional_resume(isolated, monkeypatch, tmp_path):
    dest = tmp_path / "out.bin"

    def fake_request(method, url, **kwargs):
        headers = kwargs.get("headers") or {}
        if headers.get("Range") == "bytes=4-":
            resp = _response(
                206,
                headers={"Content-Range": "bytes 4-7/8", "Content-Length": "4"},
                content=b"data",
                url=url,
            )
            return resp
        return _response(200, headers={"Content-Length": "4"}, content=b"file", url=url)

    monkeypatch.setattr(net.requests, "request", fake_request)
    progress = []
    path = net.download(
        "https://huggingface.co/repo/file.bin",
        dest,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert path.read_bytes() == b"file"
    assert progress[-1][0] == 4

    progress.clear()
    path = net.download(
        "https://huggingface.co/repo/file.bin",
        dest,
        resume=True,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert path.read_bytes() == b"filedata"
    assert progress[-1] == (8, 8)


def test_sha256_mismatch_deletes_file_and_raises(isolated, monkeypatch, tmp_path):
    dest = tmp_path / "bad.bin"

    def fake_request(method, url, **kwargs):
        return _response(200, content=b"not-the-bytes", url=url)

    monkeypatch.setattr(net.requests, "request", fake_request)
    expect = hashlib.sha256(b"correct").hexdigest()
    with pytest.raises(ValueError, match="sha256 mismatch"):
        net.download(
            "https://huggingface.co/repo/file.bin",
            dest,
            sha256=expect,
        )
    assert not dest.exists()


def test_is_allowed(isolated):
    assert net.is_allowed("https://api.github.com/repos") is True
    assert net.is_allowed("api.github.com") is True
    assert net.is_allowed("https://not-allowed.example/") is False


def test_exact_base_domain_allows_subdomains(isolated):
    """An entry like hf.co (no wildcard) still matches cdn.hf.co, not evilhf.co."""
    config.update(whitelist=["hf.co", "github.com", "githubusercontent.com", "huggingface.co"],
                  outbound_whitelist=["hf.co", "github.com", "githubusercontent.com", "huggingface.co"],
                  denied_hosts=[])
    assert net.is_allowed("hf.co") is True
    assert net.is_allowed("https://cdn.hf.co/x") is True
    assert net.is_allowed("https://us.aws.cdn.hf.co/blobs/xyz") is True
    assert net.is_allowed("https://cas-bridge.xethub.hf.co/file") is True
    assert net.is_allowed("https://release-assets.githubusercontent.com/a") is True
    assert net.is_allowed("evilhf.co") is False
    assert net.is_allowed("evilhuggingface.co") is False
    assert net.is_allowed("hf.co.evil.com") is False
