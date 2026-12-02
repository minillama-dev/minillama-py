"""Tests for local Root CA, SAN cert rotation, and HTTPS PWA serving."""
from __future__ import annotations

import ipaddress
import threading

import requests
from cryptography import x509

from ml_helpers import iso  # noqa: F401 - shared isolated config fixture
from minillama import lan, server, tls


def test_ca_and_san_cert_generation_and_rotation(iso):
    assert tls.available() is True
    ca_crt, ca_key = tls.ensure_ca()
    assert ca_crt.is_file() and ca_key.is_file()
    ca_bytes = tls.ca_cert_bytes()
    ca_obj = x509.load_pem_x509_certificate(ca_bytes)
    assert ca_obj.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is True

    # Initial leaf cert with LAN IP 192.168.1.50
    crt1, key1 = tls.ensure_server_cert(lan_ip="192.168.1.50", mdns_host="minipc.local")
    assert crt1.is_file() and key1.is_file()
    cert1 = x509.load_pem_x509_certificate(crt1.read_bytes())
    assert (cert1.not_valid_after_utc - cert1.not_valid_before_utc).days <= 398
    san1 = cert1.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "localhost" in san1.get_values_for_type(x509.DNSName)
    assert "minipc.local" in san1.get_values_for_type(x509.DNSName)
    ips1 = {str(x) for x in san1.get_values_for_type(x509.IPAddress)}
    assert {"127.0.0.1", "192.168.1.50"}.issubset(ips1)

    # Re-calling with same SANs reuses the exact cert serial
    crt_same, _ = tls.ensure_server_cert(lan_ip="192.168.1.50", mdns_host="minipc.local")
    assert x509.load_pem_x509_certificate(crt_same.read_bytes()).serial_number == cert1.serial_number

    # Changing LAN IP triggers a fresh SAN leaf cert signed by the same CA
    crt2, _ = tls.ensure_server_cert(lan_ip="10.0.0.42", mdns_host="minipc.local")
    cert2 = x509.load_pem_x509_certificate(crt2.read_bytes())
    assert cert2.serial_number != cert1.serial_number
    san2 = cert2.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert ipaddress.ip_address("10.0.0.42") in san2.get_values_for_type(x509.IPAddress)
    assert x509.load_pem_x509_certificate(tls.ca_cert_bytes()).serial_number == ca_obj.serial_number


def test_https_server_serves_verified_pwa_assets_and_ca_download(iso, monkeypatch):
    monkeypatch.setattr(lan, "firewall_apply", lambda port=None: {"ok": True, "present": True, "error": None})
    monkeypatch.setattr(lan, "firewall_remove", lambda: {"ok": True, "present": False, "error": None})
    lan.set_enabled(True)

    class StubMgr:
        def ps(self):
            return {"running": False, "state": "idle", "model": None}

    ca_crt, _ = tls.ensure_ca()
    sctx = tls.ssl_context(lan_ip="127.0.0.1", mdns_host="localhost")
    port = server.free_port()
    httpd = server.make_server(StubMgr(), "127.0.0.1", port, ssl_context=sctx)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base = f"https://127.0.0.1:{port}"
        for path, ctype in (
            ("/healthz", "application/json"),
            ("/manifest.json", "application/manifest+json"),
            ("/sw.js", "application/javascript"),
            ("/assets/icon-192.png", "image/png"),
            ("/assets/icon-512.png", "image/png"),
            ("/assets/icon-maskable-512.png", "image/png"),
            ("/apple-touch-icon.png", "image/png"),
            ("/favicon.ico", "image/x-icon"),
            ("/minillama/lan/ca.crt", "application/x-x509-ca-cert"),
        ):
            r = requests.get(base + path, verify=str(ca_crt), timeout=5)
            assert r.status_code == 200, path
            assert ctype in (r.headers.get("Content-Type") or "")
        assert requests.get(base + "/minillama/lan/ca.crt", verify=str(ca_crt), timeout=5).content == ca_crt.read_bytes()
    finally:
        httpd.shutdown()
        httpd.server_close()
