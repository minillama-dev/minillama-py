"""Unit tests for minillama.server (launch flags, proxy API, keep_alive).

Assumptions
- server.build_args(exe, info, ctx, cfg, extra=()) builds the llama-server
  command. It always includes ``--fit on`` and never ``-ngl`` / ``-ngl 99`` /
  ``-ngl 999`` / ``--n-gpu-layers``. Defaults: ``-fa on``,
  Turbo ``--cache-type-k/v f16``, ``--split-mode layer``, ``--host 127.0.0.1``.
- server._child_env() sets HF_HUB_OFFLINE=1.
- server.make_server(mgr, host, port, on_stop=) binds 127.0.0.1 only.
- Proxy serves /api/generate, /api/chat, /api/tags, /api/version and
  /v1/chat/completions. Control: POST /minillama/load {model, ctx},
  POST /minillama/unload, GET /minillama/ps, POST /minillama/stop
  (header X-MiniLlama: 1 required).
- keep_alive 0 / "0" / "0s" / "0m" on an Ollama or OpenAI request unloads the
  model (Manager.unload) but leaves the proxy up.
- Config keys the server reads: port, internal_port, cache_type, fa, webui.
  (Dev 2's config.py currently uses kv_cache_type / flash_attention — see report.)
- No real GPUs: llama-server is a fake HTTP process; nvidia-smi is mocked.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

from helpers import IsolatedTestCase, control, http_json


def _info(name="demo-model", path="demo.gguf", mmproj=None, max_ctx=8192):
    from minillama.models import ModelInfo
    return ModelInfo(
        name=name, path=str(path), mmproj=mmproj, arch="inkling2_loop",
        max_ctx=max_ctx, n_layer=24, is_moe=True, expert_count=128, size=1000,
        n_head_kv=8, head_dim=128,
    )


def _cfg_for(test, **extra):
    cfg = {
        "internal_port": test.internal_port,
        "port": test.port,
        "fa": "on",
        "cache_type": "q4_0",  # legacy default; Turbo uses f16 unless explicitly customized
        "webui": False,
        "split_mode": "layer",
        "logs": "off",
        "host": "127.0.0.1",
    }
    cfg.update(extra)
    return cfg


class BuildArgsTests(IsolatedTestCase):
    def _args(self, profile=None, **cfg):
        from minillama import server
        info = _info(path=self.models_dir / "demo.gguf",
                     mmproj=str(self.models_dir / "demo.mmproj.gguf") if cfg.pop("with_mmproj", False) else None)
        return server.build_args(str(self.llama_exe), info, 4096, _cfg_for(self, **cfg), profile=profile)

    def test_build_args_includes_fit_on(self):
        args = self._args()
        if "--fit" in args:
            self.assertEqual(args[args.index("--fit") + 1], "on")
        else:
            self.assertIn("--fit=on", args)

    def test_build_args_never_includes_ngl(self):
        args = self._args()
        joined = args + [f"{a} {b}" for a, b in zip(args, args[1:])]
        for flag in ("-ngl", "--n-gpu-layers", "--gpu-layers"):
            self.assertNotIn(flag, args, f"build_args must not pass {flag}")
        self.assertNotIn("-ngl 99", joined)
        self.assertNotIn("-ngl 999", joined)
        self.assertNotIn("--n-gpu-layers 99", joined)
        self.assertNotIn("--n-gpu-layers 999", joined)

    def test_build_args_flash_attention_on(self):
        args = self._args()
        self.assertIn("-fa", args)
        self.assertEqual(args[args.index("-fa") + 1], "on")

    def test_build_args_turbo_uses_full_precision_gpu_kv(self):
        args = self._args()
        self.assertEqual(args[args.index("--cache-type-k") + 1], "f16")
        self.assertEqual(args[args.index("--cache-type-v") + 1], "f16")
        self.assertNotIn("--no-kv-offload", args)

    def test_build_args_ram_safe_uses_host_kv_cache(self):
        args = self._args(profile="ram_safe")
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q4_0")
        self.assertEqual(args[args.index("--cache-type-v") + 1], "q4_0")
        self.assertIn("--no-kv-offload", args)

    def test_build_args_balanced_uses_q8_gpu_kv_cache(self):
        args = self._args(profile="balanced")
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
        self.assertNotIn("--no-kv-offload", args)

    def test_build_args_explicit_cache_override_is_respected_for_turbo(self):
        args = self._args(cache_type="q5_0", cache_type_custom=True)
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q5_0")

    def test_build_args_split_mode_layer(self):
        args = self._args()
        self.assertIn("--split-mode", args)
        self.assertEqual(args[args.index("--split-mode") + 1], "layer")

    def test_build_args_host_is_loopback(self):
        args = self._args()
        self.assertIn("--host", args)
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertNotIn("0.0.0.0", args)

    def test_build_args_mmproj_and_no_webui(self):
        dest = self.models_dir / "demo.mmproj.gguf"
        dest.write_bytes(b"GGUF")
        args = self._args(with_mmproj=True, webui=False)
        self.assertIn("--mmproj", args)
        self.assertIn("--no-webui", args)

    def test_build_args_rejects_ngl_in_extra(self):
        from minillama import server
        with self.assertRaises(ValueError):
            server.build_args(str(self.llama_exe), _info(), 512, _cfg_for(self), extra=["-ngl", "999"])

    def test_child_env_sets_hf_hub_offline(self):
        from minillama import server
        env = server._child_env()
        self.assertEqual(env.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(env.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")

    def test_make_server_rejects_non_loopback_host(self):
        from minillama import server
        with self.assertRaises(ValueError):
            server.make_server(server.Manager(), host="0.0.0.0", port=self.port)


class ProxyApiTests(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.put_model()
        self.start_proxy()

    def test_api_version_and_tags(self):
        st, body, _ = http_json("GET", f"http://127.0.0.1:{self.port}/api/version")
        self.assertEqual(st, 200)
        self.assertIn("version", body)
        st, body, _ = http_json("GET", f"http://127.0.0.1:{self.port}/api/tags")
        self.assertEqual(st, 200)
        names = [m.get("name") or m.get("model") for m in body.get("models", [])]
        self.assertIn("hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0", names)

    def test_control_ps_starts_with_no_model(self):
        st, body, _ = control(self.port, "GET", "/minillama/ps")
        self.assertEqual(st, 200)
        self.assertFalse(body.get("running"))
        self.assertIn(body.get("state"), ("idle", "ready", "unloading"))

    def test_performance_endpoint_reports_profiles_and_saves_tuning(self):
        st, body, _ = control(self.port, "GET", "/minillama/performance")
        self.assertEqual(st, 200)
        self.assertIn("turbo", body.get("profiles", {}))
        self.assertIn("host", body)
        self.assertIn("gpus", body)
        self.assertFalse(body.get("running"))

        st, result, _ = control(self.port, "POST", "/minillama/performance",
                                {"profile": "balanced", "threads": 8, "cache_reuse": 128,
                                 "loop_gpu_placement": "off"})
        self.assertEqual(st, 200)
        self.assertEqual(result.get("configured_profile"), "balanced")
        self.assertFalse(result.get("restarted"))
        st, updated, _ = control(self.port, "GET", "/minillama/performance")
        self.assertEqual(st, 200)
        self.assertEqual(updated.get("profile"), "balanced")
        self.assertEqual(updated["tuning"]["threads"], 8)
        self.assertEqual(updated["tuning"]["cache_reuse"], 128)
        self.assertEqual(updated["tuning"]["loop_gpu_placement"], "off")

    def test_performance_endpoint_rejects_unsafe_tuning_ranges(self):
        st, body, _ = control(self.port, "POST", "/minillama/performance",
                              {"profile": "turbo", "threads": 999})
        self.assertEqual(st, 400)
        self.assertIn("threads must be between 1 and 256", body.get("message", ""))

    def test_benchmark_requires_a_loaded_model(self):
        st, body, _ = control(self.port, "POST", "/minillama/benchmark", {"tokens": 128})
        self.assertEqual(st, 400)
        self.assertIn("load a model", body.get("message", ""))

    def test_control_requires_x_minillama_header(self):
        st, body, _ = http_json("GET", f"http://127.0.0.1:{self.port}/minillama/ps")
        self.assertEqual(st, 403)

    def test_v1_chat_completions_and_ollama_generate_chat(self):
        model = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0"
        st, body, _ = http_json(
            "POST", f"http://127.0.0.1:{self.port}/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": False},
            timeout=20,
        )
        self.assertEqual(st, 200)
        text = body["choices"][0]["message"]["content"]
        self.assertTrue(text)

        st, body, _ = http_json(
            "POST", f"http://127.0.0.1:{self.port}/api/generate",
            {"model": model, "prompt": "hi", "stream": False},
            timeout=20,
        )
        self.assertEqual(st, 200)
        self.assertTrue(body.get("response") or body.get("message") or body.get("done") is not None)

        st, body, _ = http_json(
            "POST", f"http://127.0.0.1:{self.port}/api/chat",
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": False},
            timeout=20,
        )
        self.assertEqual(st, 200)
        msg = body.get("message") or {}
        self.assertTrue(msg.get("content") or body.get("response") or body.get("done") is not None)

    def test_keep_alive_zero_unloads_model(self):
        model = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0"
        st, _, _ = http_json(
            "POST", f"http://127.0.0.1:{self.port}/api/generate",
            {"model": model, "prompt": "hi", "stream": False, "keep_alive": 0},
            timeout=20,
        )
        self.assertEqual(st, 200)
        # unload is kicked off on a daemon thread after the response
        import time
        for _ in range(40):
            st, ps, _ = control(self.port, "GET", "/minillama/ps")
            if st == 200 and not ps.get("running"):
                break
            time.sleep(0.1)
        self.assertFalse(ps.get("running"))
        # proxy itself must still answer
        st, ver, _ = http_json("GET", f"http://127.0.0.1:{self.port}/api/version")
        self.assertEqual(st, 200)
        self.assertIn("version", ver)

    def test_control_load_unload_and_stop_frees_port(self):
        import time
        from minillama import server

        model = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0"
        st, body, _ = control(self.port, "POST", "/minillama/load", {"model": model, "ctx": 512}, timeout=20)
        self.assertEqual(st, 200)
        self.assertTrue(body.get("running"))
        self.assertEqual(body.get("model"), model)

        st, body, _ = control(self.port, "POST", "/minillama/unload")
        self.assertEqual(st, 200)
        self.assertFalse(body.get("running"))
        st, ver, _ = http_json("GET", f"http://127.0.0.1:{self.port}/api/version")
        self.assertEqual(st, 200)

        st, body, _ = control(self.port, "POST", "/minillama/stop")
        self.assertEqual(st, 200)
        for _ in range(40):
            if not server.port_open(self.port):
                break
            time.sleep(0.1)
        self.assertFalse(server.port_open(self.port))
        self.httpd = None  # tearDown should not shutdown twice
