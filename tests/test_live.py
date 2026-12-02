"""Opt-in end-to-end test against a real local GGUF model on local GPUs.

Skipped unless the environment variable MINILLAMA_LIVE=1. Do not run this
while the GPUs are in use for something else: it starts MiniLlama, loads
hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0, hits the Ollama and OpenAI
endpoints, unloads, and checks with nvidia-smi that VRAM was freed.

Assumptions
- MiniLlama is installed in this project (python -m minillama) and the model
  already lives in %LOCALAPPDATA%\\MiniLlama\\models under that name.
- After Ollama's removal the listen port is 11434 (config ``port``); 11435 is
  also tried if 11434 is not MiniLlama.
- Control endpoints: POST /minillama/load {model, ctx}, POST /minillama/unload,
  GET /minillama/ps (header X-MiniLlama: 1). Public API: /api/generate,
  /api/chat, /v1/chat/completions.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIVE = os.environ.get("MINILLAMA_LIVE") == "1"
MODEL = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0"
LOAD_TIMEOUT = 900
REQ_TIMEOUT = 180


def _http(method, url, body=None, headers=None, timeout=REQ_TIMEOUT):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            parsed = raw.decode("utf-8", "replace")
        return e.code, parsed


def _control(port, method, path, body=None, timeout=REQ_TIMEOUT):
    return _http(method, f"http://127.0.0.1:{port}{path}", body, {"X-MiniLlama": "1"}, timeout)


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _vram():
    """Return {index: used_mb} from nvidia-smi, or {} if the tool is missing."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    out = {}
    for line in p.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            out[int(parts[0])] = int(float(parts[1]))
    return out


@unittest.skipUnless(LIVE, "set MINILLAMA_LIVE=1 to run the real-model end-to-end test")
class LiveInklingTests(unittest.TestCase):
    proc = None
    port = None
    started_here = False

    @classmethod
    def setUpClass(cls):
        cls.port = cls._discover_or_start()
        cls.baseline = _vram()

    @classmethod
    def tearDownClass(cls):
        try:
            if cls.port:
                _control(cls.port, "POST", "/minillama/unload", timeout=60)
        except Exception:
            pass
        if cls.started_here and cls.proc and cls.proc.poll() is None:
            try:
                _control(cls.port, "POST", "/minillama/stop", timeout=30)
            except Exception:
                pass
            cls.proc.terminate()
            try:
                cls.proc.wait(30)
            except subprocess.TimeoutExpired:
                cls.proc.kill()

    @classmethod
    def _discover_or_start(cls):
        for port in (11434, 11435):
            if _port_open(port):
                st, body = _control(port, "GET", "/minillama/ps", timeout=5)
                if st == 200 and isinstance(body, dict) and "state" in body:
                    return port
        # start a headless server on whatever port config.json already has
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "minillama", "serve", "--no-tray"],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        cls.started_here = True
        deadline = time.time() + 30
        while time.time() < deadline:
            for port in (11434, 11435):
                if not _port_open(port):
                    continue
                st, body = _control(port, "GET", "/minillama/ps", timeout=2)
                if st == 200 and isinstance(body, dict) and "state" in body:
                    return port
            if cls.proc.poll() is not None:
                out = cls.proc.stdout.read().decode("utf-8", "replace") if cls.proc.stdout else ""
                raise RuntimeError(f"minillama serve exited {cls.proc.returncode}: {out[-2000:]}")
            time.sleep(0.3)
        raise RuntimeError("MiniLlama did not start listening on 11434 or 11435")

    def test_live_generate_chat_completions_then_unload_frees_vram(self):
        port = self.port
        st, ps = _control(port, "GET", "/minillama/ps", timeout=10)
        self.assertEqual(st, 200)
        if ps.get("running") and ps.get("model") != MODEL:
            st, _ = _control(port, "POST", "/minillama/unload", timeout=120)
            self.assertEqual(st, 200)

        before = _vram()
        st, loaded = _control(port, "POST", "/minillama/load", {"model": MODEL}, timeout=LOAD_TIMEOUT)
        self.assertEqual(st, 200, loaded)
        self.assertTrue(loaded.get("running"), loaded)
        self.assertEqual(loaded.get("model"), MODEL)
        after_load = _vram()

        st, gen = _http("POST", f"http://127.0.0.1:{port}/api/generate",
                        {"model": MODEL, "prompt": "Reply with the single word: pong.",
                         "stream": False, "keep_alive": -1}, timeout=REQ_TIMEOUT)
        self.assertEqual(st, 200, gen)
        self.assertTrue((gen or {}).get("response") or (gen or {}).get("done"))

        st, chat = _http("POST", f"http://127.0.0.1:{port}/api/chat",
                         {"model": MODEL,
                          "messages": [{"role": "user", "content": "Reply with the single word: pong."}],
                          "stream": False, "keep_alive": -1}, timeout=REQ_TIMEOUT)
        self.assertEqual(st, 200, chat)
        content = ((chat or {}).get("message") or {}).get("content") or (chat or {}).get("response")
        self.assertTrue(content)

        st, oai = _http("POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                        {"model": MODEL,
                         "messages": [{"role": "user", "content": "Reply with the single word: pong."}],
                         "stream": False}, timeout=REQ_TIMEOUT)
        self.assertEqual(st, 200, oai)
        self.assertTrue(oai["choices"][0]["message"]["content"])

        st, _ = _control(port, "POST", "/minillama/unload", timeout=120)
        self.assertEqual(st, 200)
        # give Windows a moment to actually release the CUDA context
        deadline = time.time() + 30
        after_unload = _vram()
        while time.time() < deadline:
            after_unload = _vram()
            if before and after_unload and all(
                after_unload.get(i, 0) <= before.get(i, 0) + 2048 for i in set(before) | set(after_unload)
            ):
                break
            time.sleep(1)

        st, ps = _control(port, "GET", "/minillama/ps", timeout=10)
        self.assertEqual(st, 200)
        self.assertFalse(ps.get("running"), "model should be unloaded")

        if before and after_load and after_unload:
            # used VRAM should have risen on at least one GPU while loaded, then
            # fallen back to near the pre-load baseline after unload (2 GiB slack
            # for driver leftovers).
            rose = any(after_load.get(i, 0) > before.get(i, 0) + 1024 for i in after_load)
            self.assertTrue(rose, f"expected VRAM to rise on load: before={before} loaded={after_load}")
            for i, used in after_unload.items():
                slack = before.get(i, 0) + 2048
                self.assertLessEqual(
                    used, slack,
                    f"GPU {i} still has {used} MiB used after unload (baseline {before.get(i)} MiB)",
                )


    def test_live_long_prompt_with_tools(self):
        """Regression for the Inkling '?'-only output (llama.cpp #32778) that
        crashed the tool-call grammar with a 500. Needs --no-op-offload."""
        port = self.port
        st, loaded = _control(port, "POST", "/minillama/load", {"model": MODEL}, timeout=LOAD_TIMEOUT)
        self.assertEqual(st, 200, loaded)
        filler = " ".join(
            f"Note {i}: the weather station logged a calm reading with light wind." for i in range(30)
        )  # well past the ~96-token threshold
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]
        messages = [{"role": "user", "content": filler + "\n\nIn one short sentence, what did the notes say?"}]
        url = f"http://127.0.0.1:{port}/v1/chat/completions"

        for label, body in (
            ("plain", {"model": MODEL, "messages": messages, "stream": False, "max_tokens": 64}),
            ("tools", {"model": MODEL, "messages": messages, "tools": tools, "stream": False, "max_tokens": 64}),
        ):
            st, out = _http("POST", url, body, timeout=REQ_TIMEOUT)
            self.assertEqual(st, 200, f"{label}: {out}")
            msg = out["choices"][0]["message"]
            text = (msg.get("content") or "").strip()
            self.assertTrue(text or msg.get("tool_calls"), f"{label}: empty reply {out}")
            if text:
                self.assertFalse(set(text) <= set("? \n"), f"{label}: '?'-only output {text!r}")

        # streaming with tools: must finish with [DONE] and no error event
        data = json.dumps({"model": MODEL, "messages": messages, "tools": tools,
                           "stream": True, "max_tokens": 64}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        pieces, done = [], False
        with urllib.request.urlopen(req, timeout=REQ_TIMEOUT) as resp:
            self.assertEqual(resp.status, 200)
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                    break
                ev = json.loads(payload)
                self.assertNotIn("error", ev, f"stream error: {ev}")
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    pieces.append((d.get("content") or "") + json.dumps(d.get("tool_calls") or ""))
        self.assertTrue(done, "stream ended without [DONE]")
        self.assertTrue("".join(pieces).strip(), "stream produced no content")
