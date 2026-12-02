"""Shared unittest helpers for MiniLlama tests.

Not collected by ``unittest discover`` (filename does not start with ``test``).
No conftest.py — these tests stay unittest-style so both unittest and pytest can run them.

Assumptions used across the suite (see also the header of each test file):
- Data/config paths follow the current APPDATA / LOCALAPPDATA / USERPROFILE /
  OLLAMA_MODELS environment variables (minillama.config.*).
- CLI entry is ``minillama.cli.main(argv) -> int`` (SystemExit is also accepted).
- Unit tests must never read or write the real %LOCALAPPDATA%\\MiniLlama or
  %APPDATA%\\MiniLlama directories, and must never load a model onto the GPUs.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest import mock

# Project root (parent of tests/) on sys.path so ``import minillama`` works
# when the suite is started with: python -m unittest discover -s tests -v
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Capture the real dirs BEFORE any test patches the environment.
_REAL_LOCALAPPDATA = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
_REAL_APPDATA = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
REAL_DATA_DIR = os.path.normcase(os.path.abspath(os.path.join(_REAL_LOCALAPPDATA, "MiniLlama")))
REAL_CONFIG_DIR = os.path.normcase(os.path.abspath(os.path.join(_REAL_APPDATA, "MiniLlama")))

DEFAULT_WHITELIST = [
    "api.github.com",
    "github.com",
    "objects.githubusercontent.com",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cas-bridge.xethub.hf.co",
]

SAFE_MSG = "It's safe to uninstall Ollama now."
SAFE_MSG_PREFIX = "All "
SAFE_MSG_SUFFIX = " Ollama models work in MiniLlama. It's safe to uninstall Ollama now."


def _is_under(path, root: str) -> bool:
    try:
        path = os.path.normcase(os.path.abspath(os.fspath(path)))
        root = os.path.normcase(os.path.abspath(root))
    except (TypeError, ValueError, OSError):
        return False
    sep = os.sep
    return path == root or path.startswith(root + sep)


def assert_not_real_minillama(path, op: str = "touch") -> None:
    if path is None or isinstance(path, int):
        return
    try:
        path = os.fspath(path)
    except TypeError:
        return
    if _is_under(path, REAL_DATA_DIR) or _is_under(path, REAL_CONFIG_DIR):
        raise AssertionError(
            f"unit test tried to {op} the real MiniLlama directory: {path}"
        )


class _RealDirGuard:
    """Block filesystem mutations (and reads) of the real MiniLlama data/config dirs."""

    def __init__(self):
        self._patches: list[mock._patch] = []

    def start(self) -> "_RealDirGuard":
        builtin_open = io.open

        def guarded_open(file, mode="r", *args, **kwargs):
            if not isinstance(file, int):
                assert_not_real_minillama(file, f"open({mode!r})")
            return builtin_open(file, mode, *args, **kwargs)

        self._patches.append(mock.patch("builtins.open", guarded_open))

        def wrap(fn, name):
            def wrapped(path, *args, **kwargs):
                assert_not_real_minillama(path, name)
                if name in ("rename", "replace", "link") and args:
                    assert_not_real_minillama(args[0], name + " dest")
                return fn(path, *args, **kwargs)

            return wrapped

        for mod, names in (
            (os, ("mkdir", "makedirs", "remove", "unlink", "rmdir", "rename", "replace", "link", "symlink")),
            (shutil, ("copy", "copy2", "copyfile", "copytree", "move", "rmtree")),
        ):
            for n in names:
                if hasattr(mod, n):
                    self._patches.append(mock.patch.object(mod, n, wrap(getattr(mod, n), n)))

        for p in self._patches:
            p.start()
        return self

    def stop(self) -> None:
        for p in reversed(self._patches):
            p.stop()
        self._patches.clear()


def find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, host: str = "127.0.0.1", timeout: float = 8.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                return
        except OSError as e:
            last = e
            time.sleep(0.05)
    raise TimeoutError(f"nothing listening on {host}:{port} ({last})")


def write_gguf(path, size: int = 1024) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = max(int(size), 4)
    path.write_bytes(b"GGUF" + b"\x00" * (size - 4))
    return path


def write_ollama_model(
    store,
    parts,
    size: int = 2048,
    mmproj: bool = False,
    gguf: bool = True,
    proj_gguf: bool = True,
) -> dict:
    """Create one Ollama manifest + blob under *store*.

    *parts* is the path under manifests/, e.g.
    ``("hf.co", "Abiray", "Inkling-2-Mini-Uncensored-GGUF", "Q8_0")`` or
    ``("registry.ollama.ai", "library", "llama3", "latest")``.
    """
    store = Path(store)
    payload = (b"GGUF" if gguf else b"XXXX") + os.urandom(max(size - 4, 0))
    digest = hashlib.sha256(payload).hexdigest()
    blob = store / "blobs" / f"sha256-{digest}"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(payload)
    layers = [{
        "mediaType": "application/vnd.ollama.image.model",
        "digest": f"sha256:{digest}",
        "size": len(payload),
    }]
    proj_blob = None
    if mmproj:
        pb = (b"GGUF" if proj_gguf else b"XXXX") + os.urandom(252)
        pd = hashlib.sha256(pb).hexdigest()
        proj_blob = store / "blobs" / f"sha256-{pd}"
        proj_blob.write_bytes(pb)
        layers.append({
            "mediaType": "application/vnd.ollama.image.projector",
            "digest": f"sha256:{pd}",
            "size": len(pb),
        })
    manifest = store / "manifests" / Path(*parts)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"schemaVersion": 2, "mediaType": "application/vnd.ollama.image.model",
                                    "layers": layers}), encoding="utf-8")
    return {"blob": blob, "proj": proj_blob, "manifest": manifest, "parts": tuple(parts)}


class CliResult:
    def __init__(self, code, stdout: str, stderr: str):
        self.code = 0 if code is None else code
        self.stdout = stdout
        self.stderr = stderr

    @property
    def out(self) -> str:
        return self.stdout + "\n" + self.stderr

    def __repr__(self) -> str:
        return f"CliResult(code={self.code!r}, stdout={self.stdout!r}, stderr={self.stderr!r})"


def run_cli(argv, stdin: Optional[str] = None) -> CliResult:
    """Invoke ``minillama.cli.main(argv)`` and capture stdio. Never spawns a subprocess."""
    from minillama.cli import main

    stdout, stderr = io.StringIO(), io.StringIO()
    in_buf = io.StringIO(stdin if stdin is not None else "")
    code: object = 0
    with mock.patch("sys.stdout", stdout), mock.patch("sys.stderr", stderr), \
            mock.patch("sys.stdin", in_buf):
        try:
            try:
                result = main(list(argv))
            except TypeError:
                with mock.patch.object(sys, "argv", ["minillama", *list(argv)]):
                    result = main()
            if isinstance(result, int):
                code = result
        except SystemExit as e:
            if e.code is None:
                code = 0
            elif isinstance(e.code, int):
                code = e.code
            else:
                code = 1
                stderr.write(str(e.code))
    return CliResult(code, stdout.getvalue(), stderr.getvalue())


def http_json(method: str, url: str, body=None, headers=None, timeout: float = 8):
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            parsed = json.loads(raw.decode("utf-8")) if raw else None
            return resp.status, parsed, raw
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            parsed = raw.decode("utf-8", "replace")
        return e.code, parsed, raw


def control(port: int, method: str, path: str, body=None, timeout: float = 8):
    headers = {"X-MiniLlama": "1"}
    return http_json(method, f"http://127.0.0.1:{port}{path}", body, headers, timeout)


class FakeLlamaHandler(BaseHTTPRequestHandler):
    """Stand-in for llama-server's HTTP API (health + /v1/chat/completions)."""

    reply = "hello from mock llama-server"

    def log_message(self, fmt, *args):  # noqa: A003 - keep tests quiet
        return

    def _send(self, code, obj, ctype="application/json"):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/health", "/v1/models", "/models"):
            self._send(200, {"status": "ok", "object": "list", "data": [{"id": "mock", "object": "model"}]})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def do_HEAD(self):  # noqa: N802
        self.do_GET()

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {}
        content = getattr(self.server, "reply", self.reply)
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "delta": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        }
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._send(200, payload)


class FakeProc:
    def __init__(self, args, httpd=None, pid: int = 41001):
        self.args = args
        self.pid = pid
        self.returncode = None
        self._httpd = httpd

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0
        self._stop_httpd()

    def kill(self):
        self.returncode = 1
        self._stop_httpd()

    def wait(self, timeout=None):
        if self.returncode is None:
            self.terminate()
        return self.returncode

    def _stop_httpd(self):
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass


def _arg_value(args, flag: str) -> Optional[str]:
    args = list(args)
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            return args[i + 1]
    prefix = flag + "="
    for a in args:
        if a.startswith(prefix):
            return a[len(prefix):]
    return None


def looks_like_llama_server(args) -> bool:
    text = " ".join(str(a) for a in args).lower()
    return "llama-server" in text


class LaunchRecorder:
    """Record subprocess launches; serve a fake llama-server HTTP API for those processes."""

    def __init__(self):
        self.calls: list[dict] = []
        self.procs: list[FakeProc] = []
        self._httpds: list[ThreadingHTTPServer] = []
        self._pid = 41001
        self._orig_popen = subprocess.Popen
        self._orig_run = subprocess.run
        self._patch_popen = None
        self._patch_run = None

    def start(self) -> "LaunchRecorder":
        rec = self

        def popen(args, *a, **kw):
            args_list = list(args) if not isinstance(args, (str, bytes)) else [args]
            rec.calls.append({"args": args_list, "env": kw.get("env"), "cwd": kw.get("cwd")})
            if looks_like_llama_server(args_list):
                port = int(_arg_value(args_list, "--port") or 0)
                httpd = None
                if port:
                    httpd = ThreadingHTTPServer(("127.0.0.1", port), FakeLlamaHandler)
                    threading.Thread(target=httpd.serve_forever, daemon=True, name="fake-llama").start()
                    rec._httpds.append(httpd)
                rec._pid += 1
                proc = FakeProc(args_list, httpd=httpd, pid=rec._pid)
                rec.procs.append(proc)
                return proc
            raise AssertionError(f"unexpected Popen in unit test (not llama-server): {args_list!r}")

        def run(args, *a, **kw):
            args_list = list(args) if not isinstance(args, (str, bytes)) else [args]
            joined = " ".join(str(x) for x in args_list)
            if "nvidia-smi" in joined:
                stdout = "0, RTX 5070 Ti, 512, 16303, 15791\n1, RTX A4000, 256, 16376, 16120\n"
                return subprocess.CompletedProcess(args_list, 0, stdout=stdout, stderr="")
            if args_list and str(args_list[0]).endswith("--help") or "--help" in args_list:
                return subprocess.CompletedProcess(args_list, 0, stdout="--model-draft\n--draft-max\n--draft-min\n", stderr="")
            if looks_like_llama_server(args_list) or "--version" in args_list:
                return subprocess.CompletedProcess(args_list, 0, stdout="version: b12633\n", stderr="")
            return rec._orig_run(args, *a, **kw)

        self._patch_popen = mock.patch("subprocess.Popen", popen)
        self._patch_run = mock.patch("subprocess.run", run)
        self._patch_popen.start()
        self._patch_run.start()
        return self

    def stop(self) -> None:
        for httpd in self._httpds:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        self._httpds.clear()
        for proc in self.procs:
            if proc.returncode is None:
                proc.terminate()
        if self._patch_run:
            self._patch_run.stop()
        if self._patch_popen:
            self._patch_popen.stop()

    def llama_arg_lists(self) -> list[list]:
        return [c["args"] for c in self.calls if looks_like_llama_server(c["args"])]


class IsolatedTestCase(unittest.TestCase):
    """Temp APPDATA / LOCALAPPDATA / OLLAMA_MODELS, real MiniLlama dirs blocked, GPUs unused."""

    def setUp(self):
        self._cwd = os.getcwd()
        self._root = tempfile.mkdtemp(prefix="minillama-test-")
        self.root = Path(self._root)
        self.localapp = self.root / "Local"
        self.appdata = self.root / "Roaming"
        self.user = self.root / "User"
        self.data_dir = self.localapp / "MiniLlama"
        self.config_dir = self.appdata / "MiniLlama"
        self.models_dir = self.data_dir / "models"
        self.engine_dir = self.data_dir / "engine" / "b12633"
        self.logs_dir = self.data_dir / "logs"
        self.ollama_models = self.root / "ollama_models"
        for p in (self.models_dir, self.engine_dir, self.logs_dir, self.config_dir, self.ollama_models, self.user):
            p.mkdir(parents=True, exist_ok=True)
        self.llama_exe = self.engine_dir / "llama-server.exe"
        self.llama_exe.write_bytes(b"MZ")

        self.port = find_free_port()
        self.internal_port = find_free_port()
        self.env = {
            "LOCALAPPDATA": str(self.localapp),
            "APPDATA": str(self.appdata),
            "USERPROFILE": str(self.user),
            "HOME": str(self.user),
            "OLLAMA_MODELS": str(self.ollama_models),
            "HF_HUB_OFFLINE": "1",
            "MINILLAMA_HOME": str(self.data_dir),
        }
        self._env_patch = mock.patch.dict(os.environ, self.env, clear=False)
        self._env_patch.start()
        os.chdir(self.root)

        self._guard = _RealDirGuard().start()
        cfg = {
            "outbound_whitelist": list(DEFAULT_WHITELIST),
            "engine_dir": str(self.data_dir / "engine"),
            "models_dir": str(self.models_dir),
            "logs_dir": str(self.logs_dir),
            "webui": False,
            "host": "127.0.0.1",
            "port": self.port,
            "internal_port": self.internal_port,
            "llama_port": self.internal_port,
            "flash_attention": True,
            "fa": "on",
            "kv_cache_type": "f16",
            "cache_type": "f16",
            "keep_alive": True,
            "idle_unload_minutes": 0,
            "max_loaded_models": 1,
            "split_mode": "layer",
            "logs": "off",
        }
        (self.data_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        self.httpd = None
        self.mgr = None
        self.recorder = LaunchRecorder().start()
        self._engine_patch = None
        try:
            from minillama import engine  # optional; Dev 2 owns this module
        except Exception:
            engine = None  # type: ignore
        if engine is not None and hasattr(engine, "server_exe"):
            self._engine_patch = mock.patch.object(engine, "server_exe", return_value=str(self.llama_exe))
            self._engine_patch.start()

    def tearDown(self):
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
            except Exception:
                pass
            try:
                self.httpd.server_close()
            except Exception:
                pass
            self.httpd = None
        if self.mgr is not None:
            try:
                self.mgr.unload()
            except Exception:
                pass
        if self.recorder is not None:
            self.recorder.stop()
        if self._engine_patch is not None:
            self._engine_patch.stop()
        self._guard.stop()
        self._env_patch.stop()
        try:
            os.chdir(self._cwd)
        except OSError:
            pass
        shutil.rmtree(self._root, ignore_errors=True)

    def start_proxy(self):
        from minillama import server

        self.mgr = server.Manager()
        stopped = threading.Event()

        def on_stop():
            stopped.set()
            if self.httpd is not None:
                threading.Thread(target=self.httpd.shutdown, daemon=True).start()

        self._stopped = stopped
        self.httpd = server.make_server(self.mgr, "127.0.0.1", self.port, on_stop=on_stop)
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="proxy").start()
        wait_port(self.port)
        return self.mgr

    def put_model(self, name: str = "hf.co-Abiray-Inkling-2-Mini-Uncensored-GGUF-Q8_0", size: int = 4096,
                  mmproj: bool = True):
        gguf = write_gguf(self.models_dir / f"{name}.gguf", size)
        proj = write_gguf(self.models_dir / f"{name}.mmproj.gguf", 512) if mmproj else None
        return SimpleNamespace(name=name, path=gguf, mmproj=proj)
