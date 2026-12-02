"""Self-test for phone-link, unload-first switch, and media pages.

Safe to run while the real MiniLlama daemon is up: uses a temp MINILLAMA_HOME
and a free port. Never prints the access token. Does not change the Windows
firewall on this PC.

Run:
    minillama selftest
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
import traceback
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlparse

PASSED = 0
FAILED = 0


def _ok(name: str, detail: str = "") -> None:
    global PASSED
    PASSED += 1
    extra = f" — {detail}" if detail else ""
    print(f"PASS  {name}{extra}")


def _fail(name: str, detail: str = "") -> None:
    global FAILED
    FAILED += 1
    extra = f" — {detail}" if detail else ""
    print(f"FAIL  {name}{extra}")


def _check(name: str, cond, detail: str = "") -> bool:
    if cond:
        _ok(name, detail)
        return True
    _fail(name, detail)
    return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        return None
    return None


def _http(method: str, url: str, body=None, headers=None, timeout: float = 5):
    parsed = urlparse(url)
    conn = HTTPConnection(parsed.hostname, parsed.port, timeout=timeout)
    try:
        raw = json.dumps(body).encode() if body is not None and not isinstance(body, (bytes, bytearray)) else body
        hdrs = dict(headers or {})
        if raw is not None and "Content-Type" not in {k.title(): k for k in hdrs}:
            hdrs.setdefault("Content-Type", "application/json")
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        conn.request(method, path, raw, hdrs)
        resp = conn.getresponse()
        data = resp.read()
        hdr = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, data, hdr
    finally:
        conn.close()


def main(argv=None) -> int:
    global PASSED, FAILED
    PASSED = FAILED = 0
    print("MiniLlama selftest (phone link, unload-first, media pages)")
    print("Using a temporary config so the real MiniLlama install is left alone.")

    tmp = Path(tempfile.mkdtemp(prefix="minillama-selftest-"))
    os.environ["MINILLAMA_HOME"] = str(tmp)
    # Isolate from a previously imported minillama bound to the real home.
    for name in list(sys.modules):
        if name == "minillama" or name.startswith("minillama."):
            del sys.modules[name]

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from minillama import config, lan, server

    # --- defaults
    _check("LAN mode off by default", config.get("lan_mode", False) is False)
    _check("no token until LAN is enabled", not lan.token())
    try:
        server.make_server(server.Manager(), host="0.0.0.0", port=_free_port())
        _fail("make_server rejects 0.0.0.0 while LAN is off", "did not raise")
    except ValueError:
        _ok("make_server rejects 0.0.0.0 while LAN is off")
    except Exception as exc:  # noqa: BLE001
        _fail("make_server rejects 0.0.0.0 while LAN is off", str(exc))

    cmds = lan.firewall_commands(11434)
    _check(
        "firewall add command is inbound TCP on the Private profile",
        "dir=in" in cmds["add"] and "profile=private" in cmds["add"]
        and "protocol=TCP" in cmds["add"] and "localport=11434" in cmds["add"]
        and lan.FIREWALL_RULE in cmds["add"],
        f"rule={lan.FIREWALL_RULE}",
    )
    present = lan.firewall_present()
    _ok(
        "firewall rule state queried",
        "PRESENT on this PC" if present else "ABSENT on this PC (expected while phone link is off)",
    )

    # --- unload-first hooks
    calls: list[str] = []
    server._UNLOAD_HOOKS["comfy_free"] = lambda: calls.append("comfy.free")
    server._UNLOAD_HOOKS["llm_unload"] = lambda: calls.append("mgr.unload")
    try:
        out = server.unload_for_load(incoming="llm")
        _check(
            "unload-first before LLM calls comfy.free (not stop)",
            calls == ["comfy.free"] and (out.get("comfy") or {}).get("hook") == "comfy.free",
            f"hooks={calls!r}",
        )
        calls.clear()

        class Dummy:
            def _alive(self):
                return True

            def unload(self):
                calls.append("mgr.unload")

        out = server.unload_for_load(Dummy(), incoming="video")
        _check(
            "unload-first before image/video unloads the LLM",
            "mgr.unload" in calls and (out.get("llm") or {}).get("hook") == "mgr.unload",
            f"hooks={calls!r}",
        )
        calls.clear()
        out = server.unload_for_load(Dummy(), incoming="llm", llm_lock_held=True)
        _check(
            "unload-first with LLM lock held does not call Manager.unload (avoids deadlock)",
            "mgr.unload" not in calls and (out.get("comfy") or {}).get("hook") == "comfy.free",
            f"hooks={calls!r}",
        )
    finally:
        server._UNLOAD_HOOKS.clear()

    # --- HTTP: localhost open, LAN token required, media pages served
    port = _free_port()
    config.update(port=port, lan_mode=False)
    mgr = server.Manager()
    httpd = server.make_server(mgr, "127.0.0.1", port)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.15)
    try:
        st, body, _ = _http("GET", f"http://127.0.0.1:{port}/")
        html = body.decode("utf-8", "replace")
        _check("localhost dashboard is open without a token", st == 200, f"status={st}")
        _check("dashboard serves Image page (view-image)", 'id="view-image"' in html)
        _check("dashboard serves Video page (view-video)", 'id="view-video"' in html)
        _check("dashboard serves Phone link page (view-phone)", 'id="view-phone"' in html)
        st, body, _ = _http("GET", f"http://127.0.0.1:{port}/api/media/models")
        _check("GET /api/media/models on localhost", st == 200, f"status={st}")

        from minillama import media
        try:
            media.save_upload_bytes(b"x" * (media.MAX_UPLOAD + 1), "too-big.png")
            _fail("upload rejects files over 25 MB", "did not raise")
        except ValueError:
            _ok("upload rejects files over 25 MB")
        except Exception as exc:  # noqa: BLE001
            _fail("upload rejects files over 25 MB", str(exc))

        try:
            media.save_upload_bytes(b"MZ" + b"\x00" * 40, "payload.exe")
            _fail("upload rejects non-image files by magic bytes", "did not raise")
        except media.UnsupportedImage:
            _ok("upload rejects non-image files by magic bytes")
        except Exception as exc:  # noqa: BLE001
            _fail("upload rejects non-image files by magic bytes", f"{type(exc).__name__}: {exc}")

        import io, struct, zlib
        def _tiny_png() -> bytes:
            def chunk(tag, data):
                crc = zlib.crc32(tag + data) & 0xFFFFFFFF
                return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
            ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
            raw = zlib.compress(b"\x00\xff\x00\x00")
            return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
        png = _tiny_png()
        boundary = "----MinillamaSelftestBoundary"
        payload = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="dot.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("ascii") + png + f"\r\n--{boundary}--\r\n".encode("ascii")
        st, body, _ = _http(
            "POST", f"http://127.0.0.1:{port}/api/media/upload",
            body=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-MiniLlama": "1"},
        )
        try:
            info = json.loads(body.decode() or "{}")
        except ValueError:
            info = {}
        _check("POST /api/media/upload accepts multipart", st in (200, 201) and info.get("id"), f"status={st}")
        if info.get("id"):
            st, raw, hdr = _http("GET", f"http://127.0.0.1:{port}/api/media/uploads/{info['id']}")
            _check("GET /api/media/uploads/<id> returns the file", st == 200 and raw[:8] == b"\x89PNG\r\n\x1a\n", f"status={st}")

        exe_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="payload.exe"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("ascii") + b"MZ" + b"\x00" * 40 + f"\r\n--{boundary}--\r\n".encode("ascii")
        st, _, _ = _http(
            "POST", f"http://127.0.0.1:{port}/api/media/upload",
            body=exe_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-MiniLlama": "1"},
        )
        _check("POST /api/media/upload rejects a .exe with 415", st == 415, f"status={st}")

        # Enable LAN in this temp config and rebind.
        tok = lan.ensure_token()
        config.update(lan_mode=True)
        httpd.shutdown()
        httpd.server_close()
        time.sleep(0.25)
        httpd = server.make_server(mgr, "0.0.0.0", port)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        time.sleep(0.2)

        st, _, _ = _http("GET", f"http://127.0.0.1:{port}/")
        _check("localhost stays unauthenticated after LAN is on", st == 200, f"status={st}")

        ip = _lan_ip()
        if not ip:
            _fail("token required from non-localhost", "no LAN IPv4 to connect through")
        else:
            # Connecting via the LAN address makes client_address a non-loopback IP.
            st, _, _ = _http("GET", f"http://{ip}:{port}/")
            _check("non-localhost without token is rejected", st in (401, 403), f"status={st}")
            st, body, hdr = _http("GET", f"http://{ip}:{port}/?token={tok}")
            _check("non-localhost with token is allowed", st == 200, f"status={st}")
            cookie = hdr.get("set-cookie") or ""
            _check("token in the URL sets a session cookie", lan.COOKIE_NAME in cookie.lower() or lan.COOKIE_NAME in cookie)
            if cookie:
                st, _, _ = _http("GET", f"http://{ip}:{port}/", headers={"Cookie": cookie.split(";")[0]})
                _check("cookie keeps the phone logged in", st == 200, f"status={st}")
            st, _, _ = _http("GET", f"http://{ip}:{port}/api/media/models")
            _check("non-localhost /api/media/models without token is rejected", st in (401, 403), f"status={st}")
    except Exception as exc:  # noqa: BLE001
        _fail("HTTP selftest", f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:  # noqa: BLE001
            pass
        config.update(lan_mode=False)

    print("")
    print(f"{PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
