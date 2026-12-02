"""Unit tests for minillama.net whitelist (domain-suffix matching).

Assumptions
- net.get() / net.download() are the only outbound HTTP helpers.
- net.WhitelistError is raised for a blocked host or a non-http(s) scheme.
- The whitelist is a list of registrable domains from config.load()
  (``outbound_whitelist`` or ``whitelist``). A host is allowed if it equals
  an entry or is a subdomain of one (label-aware suffix: "foo.hf.co" matches
  "hf.co", but "evilhf.co" and "hf.co.evil.com" do not).
- Intended base domains: huggingface.co, hf.co, github.com,
  githubusercontent.com — plus every subdomain of those.
- Redirects are followed manually; each hop is checked. A redirect from an
  allowed host to a blocked host raises WhitelistError.
- When a redirect changes host, the Authorization header is dropped.
- If a sha256 check fails, net.download must not leave the destination file
  (or a leftover .part) behind.
- These tests mock config.load (to supply the suffix-style whitelist) and
  requests.request (no real network). They may fail against the current
  exact-host matcher; that is expected until suffix matching lands.

Do not edit minillama/net.py from this suite.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WHITELIST = [
    "huggingface.co",
    "hf.co",
    "github.com",
    "githubusercontent.com",
]

ALLOWED_URLS = [
    "https://huggingface.co/api/models/Abiray/Inkling-2-Mini-Uncensored-GGUF",
    "https://release-assets.githubusercontent.com/github-production-release-asset/123",
    "https://us.aws.cdn.hf.co/blobs/xyz",
    "https://cas-bridge.xethub.hf.co/file",
]

BLOCKED_URLS = [
    "https://evilhf.co/model.gguf",
    "https://evilhuggingface.co/model.gguf",
    "https://hf.co.evil.com/model.gguf",
    "https://github.com@evil.com/secret",
    "https://github.com%40evil.com/secret",
]

NON_HTTP_URLS = [
    "file:///etc/passwd",
    "ftp://huggingface.co/file",
    "javascript:alert(1)",
    "data:text/plain,hello",
]


def _cfg():
    return {
        "outbound_whitelist": list(WHITELIST),
        "whitelist": list(WHITELIST),
    }


def _response(status=200, headers=None, content=b"", url="https://huggingface.co/ok"):
    resp = mock.Mock()
    resp.status_code = status
    resp.is_redirect = status in (301, 302, 303, 307, 308)
    resp.headers = headers or {}
    resp.content = content
    resp.raw = None
    resp.url = url
    resp.iter_content = mock.Mock(return_value=[content] if content else [])
    resp.raise_for_status = mock.Mock()
    if status >= 400:
        def _raise():
            raise Exception(f"HTTP {status}")
        resp.raise_for_status.side_effect = _raise
    resp.close = mock.Mock()
    return resp


class NetWhitelistTests(unittest.TestCase):
    def setUp(self):
        self._cfg_patch = mock.patch("minillama.config.load", side_effect=_cfg)
        self._cfg_patch.start()
        # net.py also binds the name via ``from minillama import config``
        self._net_cfg_patch = mock.patch("minillama.net.config.load", side_effect=_cfg)
        self._net_cfg_patch.start()

    def tearDown(self):
        self._net_cfg_patch.stop()
        self._cfg_patch.stop()

    def test_allowed_hosts_and_subdomains(self):
        from minillama import net
        for url in ALLOWED_URLS:
            with self.subTest(url=url):
                self.assertTrue(net.is_allowed(url), f"should allow {url}")
                with mock.patch("requests.request", return_value=_response(200, url=url)) as req:
                    resp = net.get(url)
                self.assertEqual(resp.status_code, 200)
                req.assert_called()
                self.assertFalse(req.call_args.kwargs.get("allow_redirects", True))

    def test_blocked_lookalike_hosts_and_userinfo_urls(self):
        from minillama import net
        for url in BLOCKED_URLS:
            with self.subTest(url=url):
                self.assertFalse(net.is_allowed(url), f"should block {url}")
                with self.assertRaises(net.WhitelistError):
                    net.get(url)

    def test_non_http_schemes_are_blocked(self):
        from minillama import net
        for url in NON_HTTP_URLS:
            with self.subTest(url=url):
                with self.assertRaises(net.WhitelistError):
                    net.get(url)

    def test_suffix_match_is_label_aware(self):
        """evilhf.co must not match hf.co; only a preceding dot counts as a subdomain."""
        from minillama import net
        self.assertTrue(net.is_allowed("https://cdn.hf.co/x"))
        self.assertTrue(net.is_allowed("hf.co"))
        self.assertFalse(net.is_allowed("evilhf.co"))
        self.assertFalse(net.is_allowed("notgithub.com"))
        self.assertFalse(net.is_allowed("githubusercontent.com.evil.test"))

    def test_redirect_from_allowed_host_to_blocked_host_raises(self):
        from minillama import net

        def fake_request(method, url, **kwargs):
            if "huggingface.co" in url:
                return _response(302, headers={"Location": "https://evilhf.co/payload"}, url=url)
            return _response(200, content=b"should-not-be-fetched", url=url)

        with mock.patch("requests.request", side_effect=fake_request) as req:
            with self.assertRaises(net.WhitelistError) as ctx:
                net.get("https://huggingface.co/redirect-me")
        self.assertIn("evilhf.co", str(ctx.exception).lower() + (ctx.exception.host or ""))
        # the blocked hop must never be requested
        requested = [c.args[1] if len(c.args) > 1 else c.kwargs.get("url") for c in req.call_args_list]
        self.assertTrue(all("evilhf.co" not in str(u) for u in requested))

    def test_authorization_header_dropped_when_redirect_changes_host(self):
        from minillama import net
        calls = []

        def fake_request(method, url, **kwargs):
            calls.append({"url": url, "headers": dict(kwargs.get("headers") or {})})
            if url.startswith("https://huggingface.co/"):
                return _response(
                    302,
                    headers={"Location": "https://cas-bridge.xethub.hf.co/file"},
                    url=url,
                )
            return _response(200, content=b"ok", url=url)

        with mock.patch("requests.request", side_effect=fake_request):
            net.get(
                "https://huggingface.co/start",
                headers={"Authorization": "Bearer secret-token"},
            )
        self.assertGreaterEqual(len(calls), 2)
        self.assertIn("Authorization", {k.title(): k for k in calls[0]["headers"]} or calls[0]["headers"])
        # first hop (same intent) may keep the header; the changed host must not
        second = {k.lower(): v for k, v in calls[1]["headers"].items()}
        self.assertNotIn("authorization", second,
                         "Authorization must be dropped when a redirect changes host")
        self.assertIn("cas-bridge.xethub.hf.co", calls[1]["url"])

    def test_failed_sha256_does_not_leave_the_file_behind(self):
        from minillama import net
        payload = b"hello-minillama"
        wrong = hashlib.sha256(b"not-this").hexdigest()

        def fake_request(method, url, **kwargs):
            return _response(200, content=payload, headers={"Content-Length": str(len(payload))}, url=url)

        with tempfile.TemporaryDirectory(prefix="ml-net-") as tmp:
            dest = Path(tmp) / "model.gguf"
            with mock.patch("requests.request", side_effect=fake_request):
                with self.assertRaises((ValueError, net.WhitelistError)):
                    net.download(
                        "https://huggingface.co/model.gguf",
                        dest,
                        sha256=wrong,
                    )
            leftovers = [p for p in Path(tmp).rglob("*") if p.is_file()]
            self.assertEqual(
                leftovers, [],
                f"failed sha256 left files behind: {leftovers}",
            )
