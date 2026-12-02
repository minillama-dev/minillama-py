import http.client
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from ml_helpers import iso, make_gguf  # noqa: F401
from minillama import config, models, mtp, server

FAKE = str(Path(__file__).with_name("fake_llama.py"))


def req(port, method, path, body=None, headers=None, raw=False):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h = {"Content-Type": "application/json", **(headers or {})}
    c.request(method, path, json.dumps(body) if body is not None else None, h)
    r = c.getresponse()
    data = r.read()
    c.close()
    if raw:
        return r.status, data
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


CTL = {"X-MiniLlama": "1"}


@pytest.fixture
def srv(iso, monkeypatch):
    """Manager + proxy on free ports, with a fake llama-server child."""
    d = models.models_dir()
    make_gguf(d / "m.gguf", ctx=32768, layers=4)
    make_gguf(d / "other.gguf", ctx=32768, layers=4)
    monkeypatch.setattr(server, "_engine_exe", lambda: Path(sys.executable))
    monkeypatch.setattr(mtp, "plan", lambda *a, **k: mtp.Plan())
    monkeypatch.setattr(server, "gpu_info", lambda: [])

    def fake_args(exe, info, ctx, cfg, extra=(), layout=(), profile=None):
        return [sys.executable, FAKE, "--port", str(server.internal_port(cfg)), "-c", str(ctx)]
    monkeypatch.setattr(server, "build_args", fake_args)
    mgr = server.Manager()
    stopped = threading.Event()
    httpd = server.make_server(mgr, "127.0.0.1", server.public_port(), on_stop=stopped.set)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = server.public_port()
    yield mgr, port, stopped
    httpd.shutdown()
    httpd.server_close()
    try:
        mgr.unload()
    except Exception:  # noqa: BLE001
        pass


def wait(cond, secs=30):
    t0 = time.time()
    while time.time() - t0 < secs:
        if cond():
            return True
        time.sleep(0.1)
    return False


# ---------------------------------------------------------------- arg building
def _info(**kw):
    base = dict(name="m", path="C:/x/m.gguf", n_layer=24, is_moe=True, expert_count=128, max_ctx=65536, arch="inkling2_loop")
    base.update(kw)
    return models.ModelInfo(**base)


def test_build_args_fit_on_never_ngl(iso):
    cfg = config.load()
    a = server.build_args("llama-server.exe", _info(mmproj="C:/x/m.mmproj.gguf"), 8192, cfg)
    assert a[a.index("--fit") + 1] == "on"
    assert "-ngl" not in a and "--n-gpu-layers" not in a and "--gpu-layers" not in a
    assert a[a.index("--host") + 1] == "127.0.0.1"
    assert a[a.index("--split-mode") + 1] == "layer"
    assert a[a.index("-c") + 1] == "8192" and a[a.index("-fa") + 1] == "on"
    assert a[a.index("--cache-type-k") + 1] == "f16" == a[a.index("--cache-type-v") + 1]
    assert "--no-kv-offload" not in a
    assert a[a.index("--port") + 1] == str(cfg["internal_port"])
    assert a[a.index("--mmproj") + 1].endswith("m.mmproj.gguf")
    assert "--no-webui" not in a


def test_build_args_uses_config_keys(iso):
    cfg = config.load()
    cfg.update(cache_type="q8_0", cache_type_custom=True, fa=False, webui=False)
    cfg.pop("kv_cache_type", None)
    cfg.pop("flash_attention", None)
    a = server.build_args("x.exe", _info(), 4096, cfg)
    assert a[a.index("--cache-type-k") + 1] == "q8_0" and a[a.index("-fa") + 1] == "off"
    assert "--no-webui" in a
    # missing keys fall back to defaults
    a = server.build_args("x.exe", _info(), 4096, {})
    assert a[a.index("--cache-type-k") + 1] == "f16" and a[a.index("--port") + 1] == "11436"


def test_build_args_refuses_ngl(iso):
    with pytest.raises(ValueError, match="reserves context and memory-placement flags"):
        server.build_args("x.exe", _info(), 4096, config.load(), ["-ngl", "999"])




@pytest.mark.parametrize("extra", [
    ["--ctx-size=16384"], ["-c", "4096"], ["--fit", "off"],
    ["--split-mode=row"], ["--kv-offload"], ["--no-cache-prompt"], ["-ot", "blk.*=CPU"],
    ["--n-gpu-layers=999"],
])
def test_build_args_blocks_legacy_context_and_memory_overrides(iso, extra):
    with pytest.raises(ValueError, match="reserves context and memory-placement flags"):
        server.build_args("x.exe", _info(), 4096, config.load(), extra)


def test_build_args_blocks_legacy_overrides_from_config(iso):
    cfg = config.load()
    cfg["extra_args"] = ["--ctx-size", "8192"]
    with pytest.raises(ValueError, match="reserves context and memory-placement flags"):
        server.build_args("x.exe", _info(), 4096, cfg)


def test_initial_ctx_preserves_exact_gguf_max_and_ignores_old_caps(iso):
    info = _info(max_ctx=1048576)
    assert server.initial_ctx(info) == 1048576
    server.save_cap("m", 32768)                 # old ctx_caps.json must not limit the model
    assert server.initial_ctx(info) == 1048576
    assert server.initial_ctx(_info(name="z", max_ctx=10000)) == 10000  # no rounding
    assert server.initial_ctx(_info(name="override", max_ctx=10000), {"ctx": 4097}) == 4097
    assert server.initial_ctx(_info(name="larger-override", max_ctx=10000), {"ctx": 20000}) == 20000


def test_start_retries_ram_safe_on_oom_without_changing_context(iso, monkeypatch):
    from minillama import performance

    cfg = {"internal_port": server.free_port(), "performance_profile": "turbo",
           "logs": "off", "webui": False, "fa": True, "parallel": 1}
    monkeypatch.setattr(server, "_cfg", lambda: cfg)
    monkeypatch.setattr(server, "_engine_exe", lambda: "llama-server")
    monkeypatch.setattr(server, "port_open", lambda port: False)
    monkeypatch.setattr(mtp, "plan", lambda *a, **k: mtp.Plan())
    monkeypatch.setattr(mtp, "server_help", lambda exe: "--kv-offload --no-kv-offload -ctk --cache-type-k -ctv --cache-type-v")
    attempts = []

    class FakeProc:
        def __init__(self, args, port, log_path, track=False):
            self.args = args
            self.port = port
        def start(self):
            attempts.append(self.args)
            return self
        def wait_ready(self):
            if "--no-kv-offload" not in self.args:
                raise server.LoadError("CUDA out of memory", oom=True)
        def stop(self):
            return None
        def alive(self):
            return True
        def log_text(self):
            return ""

    monkeypatch.setattr(server, "LlamaProc", FakeProc)
    manager = server.Manager()
    info = _info(path="C:/x/m.gguf", max_ctx=65537)
    manager._start(info, None)
    assert len(attempts) == 3
    assert [args[args.index("-c") + 1] for args in attempts] == ["65537", "65537", "65537"]
    assert attempts[0][attempts[0].index("--cache-type-k") + 1] == "f16"
    assert attempts[1][attempts[1].index("--cache-type-k") + 1] == "q8_0"
    assert "--no-kv-offload" not in attempts[0] and "--no-kv-offload" not in attempts[1]
    assert attempts[2][attempts[2].index("--cache-type-k") + 1] == "q4_0"
    assert "--no-kv-offload" in attempts[2]
    assert manager.ctx == 65537
    assert manager.performance_profile == "ram_safe"


def test_moe_override_uses_loop_metadata_and_skips_looped_layers(iso):
    info = _info(extra={"loop": {"loop.start": 6, "loop.end": 18}})
    assert server.looped_range(info, {}) == (6, 17)
    ot = server.moe_override_args(info, {}, 0.25)
    assert ot[0] == "-ot" and "blk\\.(21|22|23)\\." in ot[1] and ot[1].endswith("=CPU")
    assert server.moe_override_args(_info(is_moe=False), {}, 0.5) == []


# ----------------------------------------------------------- Ollama translation
def test_ollama_option_and_message_translation():
    p = server._ollama_common({"options": {"temperature": 0.2, "num_predict": 50, "num_ctx": 999, "stop": ["x"]},
                               "format": "json", "think": False})
    assert p["temperature"] == 0.2 and p["max_tokens"] == 50 and "num_ctx" not in p
    assert p["response_format"] == {"type": "json_object"}
    assert p["chat_template_kwargs"] == {"enable_thinking": False}
    m = server._to_openai_msg({"role": "user", "content": "hi", "images": ["AAA"]})
    assert m["content"][1]["image_url"]["url"] == "data:image/png;base64,AAA"
    tc = server._tool_calls_to_ollama([{"function": {"name": "f", "arguments": '{"a": 1}'}}])
    assert tc == [{"function": {"name": "f", "arguments": {"a": 1}}}]


# ------------------------------------------------------------ live (fake child)
def test_no_model_endpoints(srv):
    mgr, port, _ = srv
    assert req(port, "GET", "/api/version")[1]["version"]
    names = [m["name"] for m in req(port, "GET", "/api/tags")[1]["models"]]
    assert names == ["m", "other"]
    assert [m["id"] for m in req(port, "GET", "/v1/models")[1]["data"]] == ["m", "other"]
    assert req(port, "GET", "/api/ps")[1] == {"models": []}
    status, page = req(port, "GET", "/", raw=True)
    assert status == 200 and b"Local AI Control Room" in page and b"/assets/minillama.png" in page
    assert req(port, "GET", "/assets/minillama.png", raw=True)[0] == 200


def test_control_endpoints_need_header_and_localhost_host(srv):
    _, port, _ = srv
    assert req(port, "GET", "/minillama/ps")[0] == 403
    assert req(port, "POST", "/minillama/unload", {})[0] == 403
    assert req(port, "GET", "/minillama/ps", headers={**CTL, "Host": "evil.example"})[0] == 403
    st, ps = req(port, "GET", "/minillama/ps", headers=CTL)
    assert st == 200 and ps["running"] is False and ps["state"] == "idle"


def test_dashboard_data_endpoints_require_header_and_return_inventory(srv):
    _, port, _ = srv
    assert req(port, "GET", "/minillama/models")[0] == 403
    assert req(port, "GET", "/minillama/engines")[0] == 403
    st, payload = req(port, "GET", "/minillama/models", headers=CTL)
    assert st == 200 and [m["name"] for m in payload["models"]] == ["m", "other"]
    st, payload = req(port, "GET", "/minillama/engines", headers=CTL)
    assert st == 200 and payload["keep"] == 2 and isinstance(payload["installed"], list)
    st, status = req(port, "GET", "/minillama/update-status", headers=CTL)
    assert st == 200 and status["state"] == "idle"


def test_load_unload_and_auto_reload_after_unload(srv):
    mgr, port, _ = srv
    st, ps = req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    assert st == 200 and ps["running"] and ps["model"] == "m" and ps["ctx"] == 32768
    assert ps["fixed_ctx"] is True
    st, r = req(port, "POST", "/v1/chat/completions", {"model": "m", "messages": []})
    assert st == 200 and r["choices"][0]["message"]["content"] == "hello"
    # unload -> nothing loaded
    st, ps = req(port, "POST", "/minillama/unload", {}, CTL)
    assert ps["running"] is False and not mgr._alive()
    assert req(port, "GET", "/api/ps")[1] == {"models": []}
    # 1) next /v1 request reloads it
    st, r = req(port, "POST", "/v1/chat/completions", {"model": "m", "messages": []})
    assert st == 200 and mgr.ps()["running"]
    # 2) Ollama /api/chat after unload reloads too (Ollama-style name)
    req(port, "POST", "/minillama/unload", {}, CTL)
    st, r = req(port, "POST", "/api/chat", {"model": "m", "stream": False, "messages": [{"role": "user", "content": "x"}]})
    assert st == 200 and r["message"]["content"] == "hello" and r["done"] is True
    assert r["prompt_eval_count"] == 10 and r["eval_count"] == 2
    # 3) /minillama/load again
    req(port, "POST", "/minillama/unload", {}, CTL)
    assert req(port, "POST", "/minillama/load", {"model": "m"}, CTL)[1]["running"]
    # loading a different model swaps (one model at a time)
    assert req(port, "POST", "/minillama/load", {"model": "other"}, CTL)[1]["model"] == "other"


def test_fixed_ctx_override_and_unknown_model(srv):
    _, port, _ = srv
    st, ps = req(port, "POST", "/minillama/load", {"model": "m", "ctx": 4096}, CTL)
    assert ps["ctx"] == 4096 and ps["fixed_ctx"] is True
    st, r = req(port, "POST", "/minillama/load", {"model": "nope"}, CTL)
    assert st == 404 and "not found" in json.dumps(r)


def test_explicit_context_override_is_not_clamped_to_gguf_metadata(srv):
    mgr, port, _ = srv
    st, ps = req(port, "POST", "/minillama/load", {"model": "m", "ctx": 65536}, CTL)
    assert st == 200 and ps["ctx"] == 65536 and mgr.ctx == 65536


def test_ollama_streaming_and_generate(srv):
    _, port, _ = srv
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", "/api/chat", json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}))
    r = c.getresponse()
    lines = [json.loads(l) for l in r.read().decode().splitlines() if l.strip()]
    assert r.getheader("Content-Type") == "application/x-ndjson"
    assert "".join(l["message"]["content"] for l in lines) == "hello"
    assert lines[-1]["done"] is True and lines[-1]["done_reason"] == "stop" and lines[-1]["eval_count"] == 2
    st, g = req(port, "POST", "/api/generate", {"model": "m", "prompt": "hi", "stream": False})
    assert g["response"] == "hello" and g["done"]


def test_keep_alive_zero_unloads_and_empty_request_loads(srv):
    mgr, port, _ = srv
    st, r = req(port, "POST", "/api/chat", {"model": "m", "messages": []})
    assert r["done_reason"] == "load" and mgr._alive()
    st, r = req(port, "POST", "/api/chat", {"model": "m", "messages": [], "keep_alive": 0})
    assert r["done_reason"] == "unload" and not mgr._alive()
    req(port, "POST", "/api/generate", {"model": "m", "prompt": "hi", "stream": False, "keep_alive": 0})
    assert wait(lambda: not mgr._alive())


def test_stop_endpoint_unloads_and_signals(srv):
    mgr, port, stopped = srv
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    st, r = req(port, "POST", "/minillama/stop", {}, CTL)
    assert st == 200 and r["stopped"] is True
    assert stopped.wait(5) and not mgr._alive()


def test_context_never_auto_grows_or_restarts_after_requests(srv, monkeypatch):
    mgr, port, _ = srv
    monkeypatch.setenv("FAKE_PROMPT_TOKENS", "30000")
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    first_pid, first_ctx = mgr.lp.proc.pid, mgr.ctx
    assert first_ctx == 32768
    for _ in range(2):
        assert req(port, "POST", "/v1/chat/completions", {"model": "m", "messages": []})[0] == 200
    time.sleep(0.3)
    assert mgr.ctx == 32768 and mgr.lp.proc.pid == first_pid
    assert mgr.state == "ready" and mgr.cap is None


def test_initial_load_does_not_silently_shrink_context(srv, monkeypatch):
    mgr, port, _ = srv
    monkeypatch.setenv("FAKE_FAIL_ABOVE", "8192")
    st, result = req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    assert st == 500 and "out of memory" in json.dumps(result)
    assert not mgr._alive() and mgr.state == "idle"
    assert server.initial_ctx(models.resolve("m")) == 32768


def test_fixed_ctx_that_fails_is_an_error_not_a_silent_shrink(srv, monkeypatch):
    mgr, port, _ = srv
    monkeypatch.setenv("FAKE_FAIL_ABOVE", "4096")
    st, r = req(port, "POST", "/minillama/load", {"model": "m", "ctx": 8192}, CTL)
    assert st == 500 and "out of memory" in json.dumps(r)
    assert not mgr._alive() and mgr.state == "idle"


def test_requests_queue_while_reloading(srv):
    mgr, port, _ = srv
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    results = []
    with mgr.cond:
        mgr.busy = True                       # simulate a reload in progress
    t = threading.Thread(target=lambda: results.append(req(port, "POST", "/v1/chat/completions",
                                                          {"model": "m", "messages": []})[0]))
    t.start()
    time.sleep(0.5)
    assert results == []                      # waiting, not an error
    with mgr.cond:
        mgr.busy = False
        mgr.cond.notify_all()
    t.join(10)
    assert results == [200]


def test_pid_file_tracks_llama_server(srv):
    from minillama import procs
    mgr, port, _ = srv
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    assert procs.read_pid("llama-server") == mgr.lp.proc.pid
    req(port, "POST", "/minillama/unload", {}, CTL)
    assert procs.read_pid("llama-server") is None