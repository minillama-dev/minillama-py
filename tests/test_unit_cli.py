"""Unit tests for minillama.cli commands: unload, stop, restart, status, kill.

Assumptions
- minillama.cli.main(argv) -> int is the CLI entry (also python -m minillama).
- ``unload [<model>]`` frees the loaded model from VRAM/RAM (POST /minillama/unload)
  but leaves the daemon / proxy listening. Optional model: if it does not match
  the loaded model, do not unload.
- ``stop`` unloads and shuts the daemon down; the listen port is freed.
- ``restart`` reloads the same model that was loaded (same name, new llama-server).
- ``status`` (and, if still present, ``ps``) prints the loaded model, context, and
  VRAM per GPU.
- ``kill`` is a last-resort process cleanup that may only signal MiniLlama's own
  processes (the daemon and llama-server.exe under engine_dir). It must never
  target unrelated PIDs, including a llama-server.exe that does not live in
  MiniLlama's engine directory.
- Control endpoints need header X-MiniLlama: 1; CLI uses daemon.control for that.
- No real GPUs; llama-server is faked via helpers.LaunchRecorder.
"""
from __future__ import annotations

import time
from unittest import mock

from helpers import IsolatedTestCase, control, http_json, run_cli


class CliParserTests(IsolatedTestCase):
    def test_parser_accepts_unload_stop_restart_status_kill(self):
        from minillama.cli import build_parser
        p = build_parser()
        commands = set()
        for act in p._subparsers._actions:
            if getattr(act, "choices", None):
                commands.update(act.choices)
        for name in ("unload", "stop", "restart", "status", "kill"):
            self.assertIn(name, commands, f"CLI is missing command {name!r}")

    def test_version_runs_without_a_daemon(self):
        r = run_cli(["version"])
        self.assertEqual(r.code, 0)
        self.assertIn("MiniLlama", r.stdout)

    def test_advanced_performance_config_values_are_validated(self):
        bad_threads = run_cli(["config", "set", "threads", "300"])
        self.assertNotEqual(bad_threads.code, 0)
        self.assertIn("automatic", bad_threads.stdout + bad_threads.stderr)
        bad_cache = run_cli(["config", "set", "cache_reuse", "8"])
        self.assertNotEqual(bad_cache.code, 0)
        self.assertIn("32 to 4096", bad_cache.stdout + bad_cache.stderr)

    def test_custom_kv_cache_setting_is_marked_explicit(self):
        from minillama import config
        r = run_cli(["config", "set", "cache_type", "q5_0"])
        self.assertEqual(r.code, 0, r)
        cfg = config.load()
        self.assertEqual(cfg["cache_type"], "q5_0")
        self.assertTrue(cfg["cache_type_custom"])


class UnloadStopTests(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.put_model()
        self.start_proxy()

    def _load(self):
        st, body, _ = control(
            self.port, "POST", "/minillama/load",
            {"model": "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0", "ctx": 512},
            timeout=20,
        )
        self.assertEqual(st, 200)
        self.assertTrue(body.get("running"))
        return body

    def test_unload_when_nothing_running_is_clean(self):
        # No daemon on a random unused setup: this proxy IS running, but nothing loaded.
        r = run_cli(["unload"])
        self.assertEqual(r.code, 0)
        st, ver, _ = http_json("GET", f"http://127.0.0.1:{self.port}/api/version")
        self.assertEqual(st, 200)

    def test_unload_frees_model_but_keeps_proxy_up(self):
        self._load()
        r = run_cli(["unload"])
        self.assertEqual(r.code, 0, r)
        st, ps, _ = control(self.port, "GET", "/minillama/ps")
        self.assertEqual(st, 200)
        self.assertFalse(ps.get("running"))
        st, ver, _ = http_json("GET", f"http://127.0.0.1:{self.port}/api/version")
        self.assertEqual(st, 200)
        self.assertIn("version", ver)
        self.assertRegex(r.out, r"Unloaded|keeps running")

    def test_unload_other_model_does_not_unload_loaded_one(self):
        self._load()
        # a second file so resolve() can succeed for a different name
        self.put_model("other-model", mmproj=False)
        r = run_cli(["unload", "other-model"])
        self.assertEqual(r.code, 0, r)
        st, ps, _ = control(self.port, "GET", "/minillama/ps")
        self.assertTrue(ps.get("running"))
        self.assertEqual(ps.get("model"), "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0")

    def test_stop_unloads_and_frees_the_port(self):
        from minillama import server
        self._load()
        r = run_cli(["stop"])
        self.assertEqual(r.code, 0, r)
        for _ in range(40):
            if not server.port_open(self.port):
                break
            time.sleep(0.1)
        self.assertFalse(server.port_open(self.port), "stop must free the listen port")
        self.httpd = None

    def test_restart_reloads_the_same_model(self):
        body = self._load()
        model = body["model"]
        r = run_cli(["restart"])
        self.assertEqual(r.code, 0, r)
        st, ps, _ = control(self.port, "GET", "/minillama/ps")
        self.assertEqual(st, 200)
        self.assertTrue(ps.get("running"))
        self.assertEqual(ps.get("model"), model)
        # A new llama-server should have been launched (at least two starts: load + restart)
        self.assertGreaterEqual(len(self.recorder.llama_arg_lists()), 2)

    def test_status_shows_model_ctx_and_vram_per_gpu(self):
        self._load()
        r = run_cli(["status"])
        self.assertEqual(r.code, 0, r)
        out = r.out
        self.assertIn("hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0", out)
        self.assertRegex(out, r"[Cc]tx|[Cc]ontext", msg="status should show context")
        self.assertRegex(out, r"GPU|VRAM|MiB|5070|A4000", msg="status should show VRAM per GPU")


class KillTests(IsolatedTestCase):
    def test_kill_never_targets_unrelated_pids(self):
        """kill may only signal MiniLlama's own PIDs (daemon / engine llama-server)."""
        our_server_exe = str(self.llama_exe)
        foreign_server_exe = str(self.root / "other" / "llama-server.exe")
        (self.root / "other").mkdir(exist_ok=True)
        (self.root / "other" / "llama-server.exe").write_bytes(b"MZ")

        our_pid = 71001
        foreign_llama_pid = 72002
        notepad_pid = 73003
        other_python_pid = 74004
        targeted = []

        class FakeProc:
            def __init__(self, pid, name, exe):
                self.pid = pid
                self.info = {"pid": pid, "name": name, "exe": exe}
                self._name = name
                self._exe = exe

            def name(self):
                return self._name

            def exe(self):
                return self._exe

            def cmdline(self):
                return [self._exe]

            def kill(self):
                targeted.append(self.pid)

            def terminate(self):
                targeted.append(self.pid)

        procs = [
            FakeProc(our_pid, "llama-server.exe", our_server_exe),
            FakeProc(foreign_llama_pid, "llama-server.exe", foreign_server_exe),
            FakeProc(notepad_pid, "notepad.exe", r"C:\Windows\System32\notepad.exe"),
            FakeProc(other_python_pid, "python.exe", r"C:\Python310\python.exe"),
        ]

        def process_iter(attrs=None):
            return list(procs)

        def os_kill(pid, sig=None):
            targeted.append(pid)

        try:
            import psutil
        except ImportError:
            psutil = None

        patches = [
            mock.patch("os.kill", os_kill),
        ]
        if psutil is not None:
            patches.append(mock.patch("psutil.process_iter", process_iter))
            patches.append(mock.patch("psutil.Process", side_effect=lambda pid: next(p for p in procs if p.pid == pid)))

        # Also catch ctypes / taskkill style helpers if the CLI shells out.
        def fake_run(args, *a, **kw):
            text = " ".join(str(x) for x in (args if not isinstance(args, str) else [args]))
            if "taskkill" in text.lower():
                for pid in (our_pid, foreign_llama_pid, notepad_pid, other_python_pid):
                    if str(pid) in text:
                        targeted.append(pid)
                return mock.Mock(returncode=0, stdout="", stderr="")
            if "nvidia-smi" in text.lower():
                return mock.Mock(returncode=0, stdout="0, RTX 5070 Ti, 0, 16303, 16303\n", stderr="")
            return mock.Mock(returncode=0, stdout="", stderr="")

        patches.append(mock.patch("subprocess.run", fake_run))

        for p in patches:
            p.start()
        try:
            r = run_cli(["kill"])
        finally:
            for p in reversed(patches):
                p.stop()

        self.assertEqual(r.code, 0, r)
        self.assertNotIn(foreign_llama_pid, targeted,
                         "kill must not target a llama-server.exe outside MiniLlama's engine dir")
        self.assertNotIn(notepad_pid, targeted)
        self.assertNotIn(other_python_pid, targeted)
