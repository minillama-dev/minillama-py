"""Unit tests for minillama.daemon (no model on start, keep_alive, idle unload).

Assumptions
- daemon.main(argv=None, tray=False) starts the proxy + housekeeping and loads
  NO model (no llama-server process, no VRAM). Tests use tray=False so pystray
  is not required.
- daemon.control / is_running talk to GET /minillama/ps.
- Ollama-style keep_alive: 0 unloads the model but the daemon/proxy keeps
  listening; a later request (or /minillama/load / ``run``) loads it again.
- Optional idle unload is config idle_unload_minutes, default 0 / off
  (Manager.idle_check is a no-op when the value is 0).
- Server control: POST /minillama/load {model, ctx}, POST /minillama/unload,
  GET /minillama/ps, POST /minillama/stop.
"""
from __future__ import annotations

import threading
import time

from helpers import IsolatedTestCase, control, http_json, wait_port


class DaemonTests(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.put_model()

    def _start_daemon(self):
        from minillama import daemon
        self._daemon_code = []

        def run():
            self._daemon_code.append(daemon.main(tray=False))

        t = threading.Thread(target=run, daemon=True, name="daemon-main")
        t.start()
        self._daemon_thread = t
        wait_port(self.port, timeout=8)
        return t

    def _stop_daemon(self):
        try:
            control(self.port, "POST", "/minillama/stop", timeout=5)
        except Exception:
            pass
        if getattr(self, "_daemon_thread", None):
            self._daemon_thread.join(timeout=5)

    def tearDown(self):
        self._stop_daemon()
        self.httpd = None
        super().tearDown()

    def test_daemon_starts_without_loading_a_model(self):
        self._start_daemon()
        st, ps, _ = control(self.port, "GET", "/minillama/ps")
        self.assertEqual(st, 200)
        self.assertFalse(ps.get("running"))
        self.assertIn("state", ps)
        self.assertEqual(len(self.recorder.llama_arg_lists()), 0,
                         "daemon must not start llama-server until a request or run arrives")
        from minillama import daemon
        self.assertTrue(daemon.is_running(self.port))

    def test_keep_alive_zero_unloads_but_daemon_stays(self):
        self._start_daemon()
        model = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0"
        st, body, _ = control(self.port, "POST", "/minillama/load",
                              {"model": model, "ctx": 512}, timeout=20)
        self.assertEqual(st, 200)
        self.assertTrue(body.get("running"))
        st, _, _ = http_json(
            "POST", f"http://127.0.0.1:{self.port}/api/generate",
            {"model": model, "prompt": "hi", "stream": False, "keep_alive": 0},
            timeout=20,
        )
        self.assertEqual(st, 200)
        for _ in range(40):
            st, ps, _ = control(self.port, "GET", "/minillama/ps")
            if st == 200 and not ps.get("running"):
                break
            time.sleep(0.1)
        self.assertFalse(ps.get("running"))
        st, ver, _ = http_json("GET", f"http://127.0.0.1:{self.port}/api/version")
        self.assertEqual(st, 200)
        from minillama import daemon
        self.assertTrue(daemon.is_running(self.port))

    def test_next_request_reloads_after_unload(self):
        self._start_daemon()
        model = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0"
        control(self.port, "POST", "/minillama/load", {"model": model, "ctx": 512}, timeout=20)
        control(self.port, "POST", "/minillama/unload")
        st, ps, _ = control(self.port, "GET", "/minillama/ps")
        self.assertFalse(ps.get("running"))
        starts_before = len(self.recorder.llama_arg_lists())
        st, body, _ = http_json(
            "POST", f"http://127.0.0.1:{self.port}/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": False},
            timeout=20,
        )
        self.assertEqual(st, 200)
        self.assertTrue(body["choices"][0]["message"]["content"])
        st, ps, _ = control(self.port, "GET", "/minillama/ps")
        self.assertTrue(ps.get("running"))
        self.assertEqual(ps.get("model"), model)
        self.assertGreater(len(self.recorder.llama_arg_lists()), starts_before)

    def test_idle_unload_default_is_off(self):
        from minillama import config, server
        self.assertEqual(int(config.load().get("idle_unload_minutes") or 0), 0)
        mgr = server.Manager()
        mgr.info = type("I", (), {"name": "demo"})()
        mgr.ctx = 512
        mgr.last_used = time.time() - 24 * 3600
        # pretend a server is alive without launching one
        mgr.lp = type("LP", (), {"alive": staticmethod(lambda: True), "proc": type("P", (), {"pid": 1})()})()
        called = []
        mgr.unload = lambda: called.append("unload") or {"running": False, "state": "idle"}
        mgr.idle_check()
        self.assertEqual(called, [], "idle unload must be off by default (idle_unload_minutes=0)")
