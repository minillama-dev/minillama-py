"""Background service: proxy + tray. Loads NO model until a request or `run` arrives."""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from pathlib import Path

from . import config, procs, server


def control(method: str, path: str, body: dict | None = None, timeout: float = 5, port: int | None = None):
    """Talk to the running daemon's control endpoints. Returns (status, json) or raises OSError."""
    c = http.client.HTTPConnection("127.0.0.1", port or server.public_port(), timeout=timeout)
    try:
        data = json.dumps(body or {}) if method == "POST" else None
        c.request(method, path, data, {"Content-Type": "application/json", "X-MiniLlama": "1"})
        r = c.getresponse()
        raw = r.read()
        try:
            return r.status, json.loads(raw or b"{}")
        except ValueError:
            return r.status, {"raw": raw.decode("utf-8", "replace")}
    finally:
        c.close()


def is_running(port: int | None = None) -> bool:
    try:
        st, d = control("GET", "/minillama/ps", port=port, timeout=2)
        return st == 200 and "state" in d
    except (OSError, http.client.HTTPException):
        return False


def _logger():
    try:
        from . import logs
        return logs.get_logger("daemon")
    except Exception:  # noqa: BLE001
        import logging
        return logging.getLogger("minillama.daemon")


def _update_tag():
    """Newer llama.cpp tag than the installed one, or None. Network only via engine -> net."""
    from . import engine
    r = engine.check_update()          # dict: current, latest, update_available, ...
    return r.get("latest") if r.get("update_available") else None


def _select_public_port(preferred: int, cfg: dict, *, preferred_occupied: bool = False) -> int:
    """Choose a free public port without colliding with llama-server's private port."""
    if not preferred_occupied and not server.port_open(preferred):
        return int(preferred)
    blocked = {int(cfg.get("internal_port", 11436) or 11436)}
    start = max(1024, int(preferred) + 1)
    for candidate in range(start, min(65535, start + 128)):
        if candidate not in blocked and not server.port_open(candidate):
            return candidate
    return server.free_port()


def main(argv=None, tray: bool = True) -> int:
    log = _logger()
    cfg = config.load()
    try:
        from . import engine
        cleanup = engine.prune_versions(keep=2)
        if cleanup["removed"]:
            log.info("removed old llama.cpp builds: %s", ", ".join(cleanup["removed"]))
        if cleanup["failed"]:
            log.warning("will retry removing locked llama.cpp build folders: %s", ", ".join(cleanup["failed"]))
    except Exception as exc:  # noqa: BLE001 - startup must still work offline
        log.warning("engine retention cleanup skipped: %s", exc)
    preferred_port = server.public_port(cfg)
    port = preferred_port
    if server.port_open(port):
        if is_running(port):
            print(f"MiniLlama is already running on 127.0.0.1:{port}")
            return 0
        port = _select_public_port(preferred_port, cfg, preferred_occupied=True)
        config.update(port=port)
        cfg = config.load()
        log.warning("configured port %s is occupied by another program; using 127.0.0.1:%s",
                    preferred_port, port)
        print(f"Port {preferred_port} is occupied. MiniLlama will use 127.0.0.1:{port} instead.")
    mgr = server.Manager()
    stop = threading.Event()
    icon_holder = {}

    def request_stop():
        stop.set()
        ic = icon_holder.get("icon")
        if ic:
            try:
                ic.stop()
            except Exception:  # noqa: BLE001
                pass

    # Recover from a port that becomes occupied between the probe and bind.
    last_bind_error = None
    for _attempt in range(10):
        try:
            bind_host = server.public_bind_host()
            httpd = server.make_server(mgr, bind_host, port, on_stop=request_stop)
            break
        except OSError as exc:
            last_bind_error = exc
            if getattr(exc, "errno", None) not in (98, 10048, 48):
                raise
            next_port = _select_public_port(port, cfg, preferred_occupied=True)
            if next_port == port:
                next_port = server.free_port()
            log.warning("public port %s was taken during startup; retrying on %s", port, next_port)
            port = next_port
            config.update(port=port)
            cfg = config.load()
    else:
        raise OSError(f"could not bind MiniLlama to a free local port: {last_bind_error}")
    threading.Thread(target=httpd.serve_forever, daemon=True, name="proxy").start()
    server.attach_http_server(httpd, mgr, port, request_stop)
    bind_host = server.public_bind_host()
    log.info("MiniLlama daemon listening on %s:%s (no model loaded)", bind_host, port)

    httpsd = None
    try:
        from . import lan, tls
        if tls.available():
            hport = tls.https_port(cfg)
            if hport in (port, int(cfg.get("internal_port", 11436) or 11436)) or server.port_open(hport):
                hport = server.free_port()
            sctx = tls.ssl_context(lan.lan_ipv4(), lan.mdns_host())
            httpsd = server.make_server(mgr, bind_host, hport, on_stop=request_stop, ssl_context=sctx)
            if int(cfg.get("https_port") or 0) != hport:
                config.update(https_port=hport)
                cfg = config.load()
            threading.Thread(target=httpsd.serve_forever, daemon=True, name="proxy-https").start()
            server.attach_https_server(httpsd, hport)
            log.info("MiniLlama HTTPS listening on %s:%s", bind_host, hport)
    except Exception as exc:  # noqa: BLE001
        log.warning("companion HTTPS listener skipped: %s", exc)
    if bind_host != "127.0.0.1":
        try:
            from . import lan
            lan.firewall_apply(port)
        except Exception as exc:  # noqa: BLE001
            log.warning("LAN firewall rule could not be applied: %s", exc)
    procs.write_pid("daemon")

    def housekeeping():
        last_clean = 0.0
        while not stop.wait(30):
            try:
                mgr.idle_check()
                if time.time() - last_clean > 3600:
                    last_clean = time.time()
                    from . import logs
                    getattr(logs, "cleanup", lambda: None)()
            except Exception as e:  # noqa: BLE001
                log.warning("housekeeping: %s", e)

    threading.Thread(target=housekeeping, daemon=True, name="housekeeping").start()

    def boot_update_check():
        time.sleep(5)
        try:
            tag = _update_tag()
            if tag:
                msg = f"llama.cpp {tag} available. Run `minillama update` to install."
                log.info(msg)
                if mgr.notify:
                    mgr.notify(msg)
        except Exception as e:  # noqa: BLE001
            log.info("update check skipped: %s", e)

    threading.Thread(target=boot_update_check, daemon=True, name="update-check").start()

    try:
        if tray:
            # Keep the tray in the daemon process as in the original working
            # MiniLlama build. If its UI loop exits unexpectedly, try to restore
            # it without stopping the HTTP dashboard/API.
            while not stop.is_set():
                try:
                    from . import tray as tray_mod
                    tray_mod.run(mgr, request_stop, icon_holder)
                except ImportError as exc:
                    log.exception("system tray is unavailable; dashboard remains active: %s", exc)
                    # Retry periodically so installing/fixing the tray dependency
                    # does not require restarting the already-running HTTP daemon.
                    if stop.wait(10):
                        break
                except Exception as exc:  # noqa: BLE001
                    log.exception("system tray crashed; dashboard remains active: %s", exc)
                    if stop.wait(2):
                        break
                else:
                    if not stop.is_set():
                        log.warning("system tray exited without a shutdown request; restarting it")
                        if stop.wait(1):
                            break
        else:
            stop.wait()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            mgr.unload()
        except Exception:  # noqa: BLE001
            pass
        httpd.shutdown()
        httpd.server_close()
        server.shutdown_https_server()
        procs.clear_pid("daemon")
    return 0