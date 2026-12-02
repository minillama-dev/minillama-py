"""Regression coverage for dashboard/tray startup and local port recovery."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import http_json, wait_port
from ml_helpers import iso  # noqa: F401 - shared isolated config fixture
from minillama import config, daemon, procs, server


def test_select_public_port_uses_preferred_when_free(monkeypatch):
    monkeypatch.setattr(server, "port_open", lambda port: False)
    assert daemon._select_public_port(11434, {"internal_port": 11436}) == 11434


def test_select_public_port_avoids_occupied_port_and_internal_port(monkeypatch):
    occupied = {11434, 11435, 11436}
    monkeypatch.setattr(server, "port_open", lambda port: port in occupied)
    assert daemon._select_public_port(11434, {"internal_port": 11436}) == 11437


def test_select_public_port_falls_back_to_ephemeral_port(monkeypatch):
    monkeypatch.setattr(server, "port_open", lambda _port: True)
    monkeypatch.setattr(server, "free_port", lambda: 45678)
    assert daemon._select_public_port(65530, {"internal_port": 11436}) == 45678


def test_dashboard_endpoint_uses_public_port(monkeypatch):
    monkeypatch.setattr(server, "_cfg", lambda: {"port": 12001, "internal_port": 12002})
    web = next(item for item in server.endpoints(12001) if item[0] == "MiniLlama dashboard")
    assert web[1] == "http://127.0.0.1:12001/"


def test_dashboard_refresh_does_not_require_optional_endpoints_to_succeed():
    html = (Path(__file__).parents[1] / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    assert "await api('/healthz')" in html
    assert "await api('/minillama/ps')" in html
    assert "Promise.allSettled" in html
    assert "Connected ·" in html


def test_launcher_reads_dynamic_configured_port():
    bat = (Path(__file__).parents[1] / "start_minillama.bat").read_text("utf-8")
    assert "config.load().get('port', 11434)" in bat
    assert "/healthz" in bat
    assert "!ML_PORT!" in bat
    assert "import pystray" in bat


def test_control_host_parser_accepts_loopback_ipv4_and_ipv6():
    handler = object.__new__(server.Handler)
    errors = []
    handler.headers = {"Host": "127.0.0.1:11434", "X-MiniLlama": "1"}
    handler._err = lambda code, msg: errors.append((code, msg))
    assert handler._guard_control() is True
    handler.headers = {"Host": "[::1]:11434", "X-MiniLlama": "1"}
    assert handler._guard_control() is True
    handler.headers = {"Host": "example.com:11434", "X-MiniLlama": "1"}
    assert handler._guard_control() is False
    assert errors and errors[-1][0] == 403


def test_tray_is_integrated_with_daemon_and_dashboard_uses_public_port():
    source = (Path(__file__).parents[1] / "minillama" / "tray.py").read_text("utf-8")
    assert 'server.public_port()' in source
    assert 'pystray.MenuItem("Open dashboard"' in source
    assert 'tray_mod.run(mgr, request_stop, icon_holder)' in (Path(__file__).parents[1] / "minillama" / "daemon.py").read_text("utf-8")


def test_dashboard_and_control_api_respond_on_same_public_server():
    import http.client
    import json
    import threading

    class StubManager:
        def ps(self):
            return {"running": False, "state": "idle", "port": 17891, "model": None}

    port = server.free_port()
    httpd = server.make_server(StubManager(), "127.0.0.1", port)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/")
        page = conn.getresponse()
        body = page.read()
        assert page.status == 200
        assert b"MiniLlama" in body and b"refreshAll" in body
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/minillama/ps", headers={"X-MiniLlama": "1"})
        response = conn.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200
        assert payload["state"] == "idle"
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_tray_import_failure_does_not_take_down_dashboard(iso, monkeypatch):
    import sys
    import threading

    port = server.public_port()
    # Force the optional UI module to fail at import, matching a broken/missing
    # system-tray dependency. The local proxy must remain available headless.
    monkeypatch.setitem(sys.modules, "minillama.tray", None)
    result = []
    worker = threading.Thread(target=lambda: result.append(daemon.main(tray=True)), daemon=True)
    worker.start()
    try:
        wait_port(port, timeout=8)
        health_status, health_payload, _ = http_json("GET", f"http://127.0.0.1:{port}/healthz")
        assert health_status == 200 and health_payload["service"] == "minillama"
        status, payload, _ = http_json(
            "GET", f"http://127.0.0.1:{port}/minillama/ps",
            headers={"X-MiniLlama": "1"}, timeout=4,
        )
        assert status == 200 and payload["state"] == "idle"
        http_json("POST", f"http://127.0.0.1:{port}/minillama/stop", body={},
                  headers={"X-MiniLlama": "1"}, timeout=4)
        worker.join(timeout=8)
        assert not worker.is_alive()
        assert result == [0]
    finally:
        if worker.is_alive():
            try:
                daemon.control("POST", "/minillama/stop", port=port, timeout=2)
            except Exception:
                pass
            worker.join(timeout=5)


def test_tray_loop_is_restarted_if_it_exits_unexpectedly(iso, monkeypatch):
    import sys
    import threading
    from types import SimpleNamespace

    port = server.public_port()
    calls = []

    def fake_run(mgr, on_quit, holder):
        calls.append("run")
        if len(calls) >= 2:
            on_quit()

    monkeypatch.setitem(sys.modules, "minillama.tray", SimpleNamespace(run=fake_run))
    result = []
    worker = threading.Thread(target=lambda: result.append(daemon.main(tray=True)), daemon=True)
    worker.start()
    try:
        wait_port(port, timeout=8)
        worker.join(timeout=8)
        assert not worker.is_alive()
        assert len(calls) == 2
        assert result == [0]
    finally:
        if worker.is_alive():
            try:
                daemon.control("POST", "/minillama/stop", port=port, timeout=2)
            except Exception:
                pass
            worker.join(timeout=5)


def test_real_port_conflict_moves_dashboard_and_preserves_other_service(iso):
    import socket
    import threading
    import time

    original_port = server.public_port()
    occupied = socket.socket()
    occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    occupied.bind(("127.0.0.1", original_port))
    occupied.listen(64)
    # Accept and drop connections like a real service would, so MiniLlama's own
    # probes of this port don't fill the backlog and make the check below time out.
    occupied.settimeout(0.2)
    stop_accept = threading.Event()

    def _accept_loop():
        while not stop_accept.is_set():
            try:
                conn, _ = occupied.accept()
                conn.close()
            except OSError:
                pass

    threading.Thread(target=_accept_loop, daemon=True).start()
    results = []
    worker = threading.Thread(target=lambda: results.append(daemon.main(tray=False)), daemon=True)
    worker.start()
    active_port = None
    try:
        deadline = time.time() + 8
        while time.time() < deadline:
            active_port = server.public_port()
            if active_port != original_port and daemon.is_running(active_port):
                break
            time.sleep(0.05)
        assert active_port != original_port
        status, health, _ = http_json("GET", f"http://127.0.0.1:{active_port}/healthz")
        assert status == 200 and health["port"] == active_port
        # The service that owned the preferred port is not terminated or hijacked.
        probe = socket.create_connection(("127.0.0.1", original_port), timeout=2)
        probe.close()
        daemon.control("POST", "/minillama/stop", port=active_port, timeout=3)
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert results == [0]
    finally:
        stop_accept.set()
        occupied.close()
        if worker.is_alive():
            if active_port and active_port != original_port:
                try:
                    daemon.control("POST", "/minillama/stop", port=active_port, timeout=2)
                except Exception:
                    pass
            worker.join(timeout=5)
