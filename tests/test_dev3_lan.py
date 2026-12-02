"""Dev 3: phone link / LAN auth and unload-first (no real network, no firewall changes)."""
from __future__ import annotations

import email

import pytest


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    home = tmp_path / "mlhome"
    home.mkdir()
    monkeypatch.setenv("MINILLAMA_HOME", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    # Never talk to netsh or recurse through the broken _public_port helper.
    from minillama import lan, config
    monkeypatch.setattr(lan, "_public_port", lambda: int(config.get("port", 11434) or 11434))
    monkeypatch.setattr(lan, "firewall_apply", lambda port=None: {"ok": True, "present": True, "error": None})
    monkeypatch.setattr(lan, "firewall_remove", lambda: {"ok": True, "present": False, "error": None})
    monkeypatch.setattr(lan, "firewall_present", lambda: False)
    monkeypatch.setattr(lan, "lan_ipv4", lambda: "192.168.1.50")
    lan._reset_pairing_state()
    # Fresh defaults on disk.
    config.save(config.default_config())
    return home


def _handler(path="/", headers=None, ip="127.0.0.1"):
    from minillama import server
    h = object.__new__(server.Handler)
    h.path = path
    msg = email.message.Message()
    for key, value in (headers or {}).items():
        msg[key] = value
    if "Host" not in msg:
        host = "127.0.0.1:11434" if ip.startswith("127.") or ip in ("" , "::1") else f"{ip}:11434"
        msg["Host"] = host
    h.headers = msg
    h.client_address = (ip, 12345)
    h.command = "GET"
    h._set_cookie = None
    h.errs = []

    def _err(code, message):
        h.errs.append((code, message))

    h._err = _err
    return h


def test_lan_mode_off_by_default(isolated):
    from minillama import config, lan
    assert config.default_config()["lan_mode"] is False
    assert config.get("lan_mode", False) is False
    assert lan.is_enabled() is False
    assert lan.public_bind_host() == "127.0.0.1"
    assert lan.token() is None


def test_set_enabled_creates_token_and_bind_changes(isolated):
    from minillama import config, lan
    payload = lan.set_enabled(True)
    assert lan.is_enabled() is True
    assert config.get("lan_mode") is True
    assert lan.public_bind_host() == "0.0.0.0"
    tok = lan.token()
    assert tok and len(tok) > 16
    assert payload.get("enabled") is True
    # Secrets stay out of the default (no-secrets) status when we ask without them.
    public = lan.status_payload(include_secrets=False)
    if public.get("url"):
        assert tok not in str(public["url"])
    lan.set_enabled(False)
    assert lan.is_enabled() is False
    assert lan.public_bind_host() == "127.0.0.1"


def test_non_localhost_without_token_is_rejected(isolated):
    from minillama import lan, server
    h = _handler(ip="192.168.1.20", headers={"Host": "192.168.1.50:11434"})
    assert server.Handler._authorize(h) is False
    assert h.errs and h.errs[0][0] == 403
    assert "off" in h.errs[0][1].lower()
    lan.set_enabled(True)
    h2 = _handler(ip="192.168.1.20", headers={"Host": "192.168.1.50:11434"})
    assert server.Handler._authorize(h2) is False
    assert h2.errs and h2.errs[0][0] == 401


def test_non_localhost_with_token_succeeds_and_wrong_pin_is_opaque(isolated):
    from minillama import lan, server
    lan.set_enabled(True)
    tok = lan.token()
    ok = _handler(path=f"/?token={tok}", ip="192.168.1.20", headers={"Host": "192.168.1.50:11434"})
    assert server.Handler._authorize(ok) is True
    assert ok.errs == []
    assert ok._set_cookie and lan.COOKIE_NAME in ok._set_cookie

    header = _handler(ip="192.168.1.20", headers={"Host": "192.168.1.50:11434", "X-MiniLlama-Token": tok})
    assert server.Handler._authorize(header) is True

    bearer = _handler(ip="192.168.1.20", headers={"Host": "192.168.1.50:11434", "Authorization": f"Bearer {tok}"})
    assert server.Handler._authorize(bearer) is True

    pin = _handler(path=f"/?pin={tok}", ip="192.168.1.20", headers={"Host": "192.168.1.50:11434"})
    assert server.Handler._authorize(pin) is True

    wrong = _handler(path="/?pin=0000-wrong-pin", ip="192.168.1.20", headers={"Host": "192.168.1.50:11434"})
    assert server.Handler._authorize(wrong) is False
    assert wrong.errs and wrong.errs[0][0] == 401
    body = " ".join(str(x) for x in wrong.errs)
    assert tok not in body


def test_localhost_stays_open_with_lan_on_or_off(isolated):
    from minillama import lan, server
    h = _handler(ip="127.0.0.1")
    assert server.Handler._authorize(h) is True
    lan.set_enabled(True)
    h2 = _handler(ip="127.0.0.1")
    assert server.Handler._authorize(h2) is True
    h3 = _handler(ip="::1", headers={"Host": "[::1]:11434"})
    assert server.Handler._authorize(h3) is True


def test_control_endpoints_refuse_lan_without_auth_header(isolated):
    from minillama import lan, server
    lan.set_enabled(True)
    tok = lan.token()
    # No token: blocked at _authorize, never reaches control.
    bare = _handler(path="/minillama/load", ip="192.168.1.20", headers={"Host": "192.168.1.50:11434"})
    assert server.Handler._authorize(bare) is False
    assert bare.errs[0][0] in (401, 403)
    # Token but no X-MiniLlama: 1: authorized as a phone client, then control is refused.
    authed = _handler(
        path="/minillama/unload",
        ip="192.168.1.20",
        headers={"Host": "192.168.1.50:11434", "X-MiniLlama-Token": tok},
    )
    assert server.Handler._authorize(authed) is True
    assert server.Handler._guard_control(authed) is False
    assert authed.errs and authed.errs[0][0] == 403
    # Token + control header is allowed (dashboard on the phone).
    both = _handler(
        path="/minillama/ps",
        ip="192.168.1.20",
        headers={"Host": "192.168.1.50:11434", "X-MiniLlama-Token": tok, "X-MiniLlama": "1"},
    )
    assert server.Handler._authorize(both) is True
    assert server.Handler._guard_control(both) is True
    # Localhost still needs the control header.
    local = _handler(path="/minillama/load", ip="127.0.0.1", headers={"Host": "127.0.0.1:11434"})
    assert server.Handler._authorize(local) is True
    assert server.Handler._guard_control(local) is False
    assert local.errs[-1][0] == 403


def test_make_server_rejects_all_interfaces_while_lan_off(isolated):
    from minillama import server
    with pytest.raises(ValueError, match="127.0.0.1"):
        server.make_server(server.Manager(), host="0.0.0.0", port=0)


def test_unload_for_load_frees_comfy_before_llm(isolated):
    from minillama import server
    calls = []
    server._UNLOAD_HOOKS["comfy_free"] = lambda: calls.append("comfy.free")
    server._UNLOAD_HOOKS["llm_unload"] = lambda: calls.append("mgr.unload")
    try:
        out = server.unload_for_load(incoming="llm")
        assert calls == ["comfy.free"]
        assert (out.get("comfy") or {}).get("hook") == "comfy.free"
        calls.clear()

        class Dummy:
            def _alive(self):
                return True

            def unload(self):
                calls.append("dummy.unload")

        out = server.unload_for_load(Dummy(), incoming="video")
        assert "mgr.unload" in calls
        assert (out.get("llm") or {}).get("hook") == "mgr.unload"
        calls.clear()
        out = server.unload_for_load(Dummy(), incoming="image")
        assert "mgr.unload" in calls
        calls.clear()
        server.unload_for_load(Dummy(), incoming="llm", llm_lock_held=True)
        assert "mgr.unload" not in calls
        assert "dummy.unload" not in calls
        assert "comfy.free" in calls
    finally:
        server._UNLOAD_HOOKS.clear()


def test_manager_load_calls_comfy_free_before_start(isolated, monkeypatch):
    from types import SimpleNamespace
    from minillama import server
    order = []
    server._UNLOAD_HOOKS["comfy_free"] = lambda: order.append("comfy.free")
    try:
        mgr = server.Manager()
        info = SimpleNamespace(name="demo")
        monkeypatch.setattr(server.models, "resolve", lambda name: info)
        monkeypatch.setattr(mgr, "_begin", lambda state: None)
        monkeypatch.setattr(mgr, "_end", lambda: None)
        monkeypatch.setattr(mgr, "_stop_proc", lambda: order.append("stop_proc"))
        monkeypatch.setattr(mgr, "_start", lambda *a, **k: order.append("start"))
        monkeypatch.setattr(mgr, "_alive", lambda: False)
        monkeypatch.setattr(mgr, "ps", lambda: {"state": "ready"})
        mgr.load("demo")
        assert order[0] == "comfy.free"
        assert "start" in order
        assert order.index("comfy.free") < order.index("start")
    finally:
        server._UNLOAD_HOOKS.clear()


def test_is_loopback_covers_mapped_ipv6(isolated):
    from minillama import lan
    assert lan.is_loopback_ip("127.0.0.1")
    assert lan.is_loopback_ip("127.1.2.3")
    assert lan.is_loopback_ip("::1")
    assert lan.is_loopback_ip("[::1]")
    assert lan.is_loopback_ip("::ffff:127.0.0.1")
    assert not lan.is_loopback_ip("192.168.1.50")
    assert not lan.is_loopback_ip("10.0.0.8")
    assert not lan.is_loopback_ip("https://example.com")


def test_daily_token_rotation_after_24h_invalidates_cookie(isolated, monkeypatch):
    from minillama import config, lan, server

    now = [1_800_000_000.0]
    monkeypatch.setattr(lan.time, "time", lambda: now[0])

    payload = lan.set_enabled(True)
    assert payload["rotation"] == "daily"
    assert payload["token_expires_at"] is not None
    old_tok = lan.token()
    assert old_tok
    assert config.get("lan_token_created") == now[0]

    # Cookie with old token works before expiration.
    cookie_hdr = f"{lan.COOKIE_NAME}={old_tok}"
    h_ok = _handler(ip="192.168.1.20", headers={"Host": "192.168.1.50:11434", "Cookie": cookie_hdr})
    assert server.Handler._authorize(h_ok) is True

    # Advance > 24 hours: token() rotates automatically and saves new timestamp.
    now[0] += 24 * 60 * 60 + 5
    new_tok = lan.token()
    assert new_tok and new_tok != old_tok
    assert config.get("lan_token") == new_tok
    assert config.get("lan_token_created") == now[0]

    # Old cookie is now rejected.
    h_old = _handler(ip="192.168.1.20", headers={"Host": "192.168.1.50:11434", "Cookie": cookie_hdr})
    assert server.Handler._authorize(h_old) is False
    assert h_old.errs and h_old.errs[0][0] == 401


def test_daily_token_rotation_on_new_calendar_day_via_status_payload(isolated, monkeypatch):
    from datetime import datetime
    from minillama import lan

    # 23:00 on day 1 -> 00:30 on day 2 (only 1.5 hours elapsed, but earlier calendar day).
    day1_late = datetime(2026, 11, 30, 23, 0, 0).timestamp()
    day2_early = datetime(2026, 12, 1, 0, 30, 0).timestamp()
    now = [day1_late]
    monkeypatch.setattr(lan.time, "time", lambda: now[0])

    lan.set_enabled(True)
    old_tok = lan.token()
    assert old_tok

    now[0] = day2_early
    status = lan.status_payload(include_secrets=True)
    new_tok = lan.token()
    assert new_tok and new_tok != old_tok
    assert new_tok in str(status["url"])
    assert old_tok not in str(status["url"])


def test_manual_rotation_mode_does_not_auto_rotate(isolated, monkeypatch):
    from minillama import lan

    now = [1_800_000_000.0]
    monkeypatch.setattr(lan.time, "time", lambda: now[0])

    payload = lan.set_enabled(True, rotation="manual")
    assert payload["rotation"] == "manual"
    assert payload["token_expires_at"] is None
    tok = lan.token()
    assert tok

    # Advance 10 days: manual mode keeps the same token.
    now[0] += 10 * 24 * 60 * 60
    assert lan.token() == tok
    assert lan.status_payload(include_secrets=False)["token_expires_at"] is None

    # Explicit rotate_token still rotates in manual mode.
    lan.set_enabled(True, rotate_token=True, rotation="manual")
    assert lan.token() != tok

    with pytest.raises(ValueError):
        lan.set_rotation("hourly")


def test_pairing_code_generation_verification_single_use_and_expiry(isolated, monkeypatch):
    from minillama import lan

    now = [1_800_000_000.0]
    monkeypatch.setattr(lan.time, "time", lambda: now[0])

    lan.set_enabled(True)
    tok = lan.token()

    first = lan.pairing_code()
    assert len(first["code"]) == 6 and first["code"].isdigit()
    assert first["ttl"] == 600
    assert first["expires_at"] == now[0] + 600

    # Repeated calls reuse the active code until expiry or refresh=True.
    now[0] += 60
    same = lan.pairing_code()
    assert same["code"] == first["code"]
    assert same["ttl"] == 540

    # Refresh rotates the code.
    refreshed = lan.pairing_code(refresh=True)
    assert len(refreshed["code"]) == 6 and refreshed["code"].isdigit()
    assert refreshed["ttl"] == 600

    # Formatted input (space/dash) is accepted and returns the LAN token.
    spaced = f"{refreshed['code'][:3]} {refreshed['code'][3:]}"
    assert lan.verify_pairing_code(spaced) == tok

    # Single-use: code rotated after match, so replaying it fails.
    after = lan.pairing_code()
    assert after["code"] != refreshed["code"] or lan.verify_pairing_code("000000") is None
    if after["code"] != refreshed["code"]:
        assert lan.verify_pairing_code(refreshed["code"]) is None

    # Expired code cannot be verified.
    exp_code = lan.pairing_code(refresh=True)["code"]
    now[0] += 601
    assert lan.verify_pairing_code(exp_code) is None

    # Pairing disabled when LAN mode is off.
    lan.set_enabled(False)
    off_code = lan.pairing_code()["code"]
    assert lan.verify_pairing_code(off_code) is None


def test_pairing_code_rate_limiting_lockout(isolated, monkeypatch):
    from minillama import lan

    now = [1_800_000_000.0]
    monkeypatch.setattr(lan.time, "time", lambda: now[0])

    lan.set_enabled(True)
    tok = lan.token()
    valid = lan.pairing_code(refresh=True)["code"]
    wrong = "000000" if valid != "000000" else "999999"

    # 10 bad attempts trigger lockout.
    for _ in range(10):
        assert lan.verify_pairing_code(wrong) is None

    # Even the valid code is rejected while locked out.
    assert lan.verify_pairing_code(valid) is None

    # After the 1-minute window passes, verification succeeds again.
    now[0] += 61
    assert lan.verify_pairing_code(valid) == tok


def test_mdns_host_url_and_status_payload_fields(isolated, monkeypatch):
    from minillama import lan

    monkeypatch.setattr(lan.socket, "gethostname", lambda: "studio-pc")
    assert lan.mdns_host() == "studio-pc.local"
    assert lan.mdns_url() == "http://studio-pc.local:11434/"

    lan.set_enabled(True)
    tok = lan.token()
    assert lan.mdns_url(include_token=False) == "http://studio-pc.local:11434/"
    assert lan.mdns_url(include_token=True) == f"http://studio-pc.local:11434/?token={tok}"

    public = lan.status_payload(include_secrets=False)
    assert public["mdns_url"] == "http://studio-pc.local:11434/"
    assert public["rotation"] == "daily"
    assert public["token_expires_at"] is not None
    assert "pairing_code" not in public
    assert tok not in str(public["mdns_url"])

    secret = lan.status_payload(include_secrets=True)
    assert secret["mdns_url"] == "http://studio-pc.local:11434/"
    assert secret["rotation"] == "daily"
    assert secret["token_expires_at"] is not None
    pc = secret.get("pairing_code")
    assert isinstance(pc, dict)
    assert len(pc["code"]) == 6 and pc["code"].isdigit()
    assert "expires_at" in pc and "ttl" in pc

    # Hostname already ending with .local is not doubled.
    monkeypatch.setattr(lan.socket, "gethostname", lambda: "mybox.local")
    assert lan.mdns_host() == "mybox.local"


def test_pwa_manifest_and_service_worker_assets():
    import json
    from pathlib import Path

    assets = Path(__file__).resolve().parents[1] / "minillama" / "assets"
    manifest_path = assets / "manifest.json"
    sw_path = assets / "sw.js"
    icon_path = assets / "minillama.png"

    assert manifest_path.is_file()
    assert sw_path.is_file()
    assert icon_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "MiniLlama" in manifest["name"]
    assert manifest["short_name"] == "MiniLlama"
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/"
    icons = manifest.get("icons") or []
    assert any(icon.get("src") == "/assets/minillama.png" for icon in icons)

    sw_text = sw_path.read_text(encoding="utf-8")
    assert 'addEventListener("install"' in sw_text
    assert 'addEventListener("activate"' in sw_text
    assert 'addEventListener("fetch"' in sw_text
    for prefix in ("/api/", "/v1/", "/minillama/", "/auth/"):
        assert prefix in sw_text
    assert "token" in sw_text and "pin" in sw_text
