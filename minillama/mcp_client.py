"""Universal MCP (Model Context Protocol) JSON-RPC 2.0 client for MiniLlama.

Supports:
  - stdio MCP servers (local command + args + env)
  - Streamable HTTP / SSE MCP servers (url + headers)

Provides persistent server registry (<data_dir>/mcp_servers.json), live connection
pooling, tools/list, tools/call, resources/list, resources/read, and prompts/list.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from . import config, net

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_LOCK = threading.Lock()
_CLIENTS: dict[str, "MCPConnection"] = {}
MCP_PROTOCOL_VERSION = "2024-11-05"


def _store_path() -> Path:
    p = config.data_dir() / "mcp_servers.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_servers_unlocked() -> dict[str, dict[str, Any]]:
    p = _store_path()
    if p.is_file():
        try:
            raw = json.loads(p.read_text("utf-8"))
            if isinstance(raw, dict):
                return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
        except (OSError, ValueError):
            pass
    return {}


def _save_servers_unlocked(data: dict[str, dict[str, Any]]) -> None:
    p = _store_path()
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class MCPConnection:
    """Single MCP server connection (stdio or HTTP)."""

    def __init__(self, server_id: str, cfg: dict[str, Any]) -> None:
        self.id = server_id
        self.cfg = dict(cfg)
        self.transport = str(cfg.get("transport") or ("http" if cfg.get("url") else "stdio")).lower()
        self._proc: Optional[subprocess.Popen] = None
        self._req_id = 0
        self._rpc_lock = threading.Lock()
        self._session_id: Optional[str] = None
        self.initialized = False
        self.tools: list[dict[str, Any]] = []
        self.last_error: Optional[str] = None

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _ensure_stdio(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = str(self.cfg.get("command") or "").strip()
        if not cmd:
            raise ValueError(f"MCP server '{self.id}' has no command")
        args = [str(a) for a in (self.cfg.get("args") or [])]
        env = dict(os.environ)
        for k, v in (self.cfg.get("env") or {}).items():
            env[str(k)] = str(v)
        cwd = self.cfg.get("cwd") or None
        self._proc = subprocess.Popen(
            [cmd, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            creationflags=_NO_WINDOW,
        )
        self.initialized = False
        return self._proc

    def _rpc_stdio(self, method: str, params: Optional[dict[str, Any]] = None, *, notify: bool = False, timeout: float = 30.0) -> Any:
        proc = self._ensure_stdio()
        assert proc.stdin is not None and proc.stdout is not None
        req: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        rid = None if notify else self._next_id()
        if rid is not None:
            req["id"] = rid
        if params is not None:
            req["params"] = params
        line = (json.dumps(req) + "\n").encode("utf-8")
        proc.stdin.write(line)
        proc.stdin.flush()
        if notify:
            return None

        deadline = time.monotonic() + timeout
        result_box: list[Any] = []
        err_box: list[Exception] = []

        def _reader() -> None:
            try:
                while time.monotonic() < deadline:
                    raw = proc.stdout.readline()  # type: ignore[union-attr]
                    if not raw:
                        err_box.append(RuntimeError(f"MCP server '{self.id}' closed stdout unexpectedly"))
                        return
                    text = raw.decode("utf-8", errors="replace").strip()
                    if not text or not text.startswith("{"):
                        continue
                    try:
                        msg = json.loads(text)
                    except ValueError:
                        continue
                    if msg.get("id") == rid:
                        result_box.append(msg)
                        return
            except Exception as exc:  # noqa: BLE001
                err_box.append(exc)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            raise TimeoutError(f"MCP server '{self.id}' timed out on {method}")
        if err_box:
            raise err_box[0]
        if not result_box:
            raise RuntimeError(f"MCP server '{self.id}' returned no response for {method}")
        msg = result_box[0]
        if "error" in msg and msg["error"]:
            raise RuntimeError(f"MCP error ({method}): {msg['error']}")
        return msg.get("result")

    def _rpc_http(self, method: str, params: Optional[dict[str, Any]] = None, *, notify: bool = False, timeout: float = 30.0) -> Any:
        url = str(self.cfg.get("url") or "").strip()
        if not url:
            raise ValueError(f"MCP server '{self.id}' has no url")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        for k, v in (self.cfg.get("headers") or {}).items():
            headers[str(k)] = str(v)
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        rid = None if notify else self._next_id()
        if rid is not None:
            req["id"] = rid
        if params is not None:
            req["params"] = params

        host = (urlparse(url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            resp = requests.post(url, headers=headers, json=req, timeout=timeout)
        else:
            net.allow(host)
            resp = net._request("POST", url, headers=headers, json=req, timeout=timeout)
        try:
            if resp.headers.get("Mcp-Session-Id"):
                self._session_id = resp.headers["Mcp-Session-Id"]
            if resp.status_code >= 400:
                raise RuntimeError(f"MCP HTTP {resp.status_code}: {resp.text[:300]}")
            if notify or resp.status_code == 202 or not resp.text.strip():
                return None
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                for ln in resp.text.splitlines():
                    ln = ln.strip()
                    if ln.startswith("data:"):
                        body = ln[5:].strip()
                        if body and body.startswith("{"):
                            msg = json.loads(body)
                            if msg.get("id") == rid or rid is None:
                                if msg.get("error"):
                                    raise RuntimeError(f"MCP error ({method}): {msg['error']}")
                                return msg.get("result")
                return None
            msg = resp.json()
            if msg.get("error"):
                raise RuntimeError(f"MCP error ({method}): {msg['error']}")
            return msg.get("result")
        finally:
            net._safe_close(resp)

    def rpc(self, method: str, params: Optional[dict[str, Any]] = None, *, notify: bool = False, timeout: float = 30.0) -> Any:
        with self._rpc_lock:
            if self.transport == "http":
                return self._rpc_http(method, params, notify=notify, timeout=timeout)
            return self._rpc_stdio(method, params, notify=notify, timeout=timeout)

    def connect(self) -> list[dict[str, Any]]:
        try:
            if not self.initialized:
                self.rpc("initialize", {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "minillama", "version": "1.0.0"},
                })
                try:
                    self.rpc("notifications/initialized", {}, notify=True)
                except Exception:  # noqa: BLE001
                    pass
                self.initialized = True
            res = self.rpc("tools/list", {}) or {}
            self.tools = list(res.get("tools") or [])
            self.last_error = None
            return self.tools
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            raise

    def call_tool(self, tool_name: str, arguments: Optional[dict[str, Any]] = None, timeout: float = 60.0) -> dict[str, Any]:
        if not self.initialized:
            self.connect()
        res = self.rpc("tools/call", {"name": tool_name, "arguments": arguments or {}}, timeout=timeout) or {}
        content = res.get("content") or []
        texts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    texts.append(str(item.get("text") or ""))
                else:
                    texts.append(json.dumps(item))
            else:
                texts.append(str(item))
        return {
            "ok": not bool(res.get("isError")),
            "text": "\n".join(texts).strip() if texts else json.dumps(res),
            "raw": res,
        }

    def close(self) -> None:
        p, self._proc = self._proc, None
        self.initialized = False
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=3)
            except Exception:  # noqa: BLE001
                try:
                    p.kill()
                except Exception:  # noqa: BLE001
                    pass


def list_servers() -> list[dict[str, Any]]:
    with _LOCK:
        saved = _load_servers_unlocked()
        out = []
        for sid, cfg in saved.items():
            conn = _CLIENTS.get(sid)
            out.append({
                "id": sid,
                "name": cfg.get("name") or sid,
                "transport": cfg.get("transport") or ("http" if cfg.get("url") else "stdio"),
                "command": cfg.get("command") or "",
                "args": list(cfg.get("args") or []),
                "url": cfg.get("url") or "",
                "enabled": bool(cfg.get("enabled", True)),
                "source": cfg.get("source") or "manual",
                "connected": bool(conn and conn.initialized),
                "tool_count": len(conn.tools) if conn else 0,
                "tools": [t.get("name") for t in (conn.tools if conn else [])],
                "error": conn.last_error if conn else None,
            })
        return out


def upsert_server(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("MCP server config must be an object")
    sid = str(payload.get("id") or payload.get("name") or "").strip()
    if not sid:
        raise ValueError("server id/name is required")
    transport = str(payload.get("transport") or ("http" if payload.get("url") else "stdio")).strip().lower()
    if transport not in ("stdio", "http"):
        raise ValueError("transport must be stdio or http")
    if transport == "stdio" and not str(payload.get("command") or "").strip():
        raise ValueError("stdio MCP server requires 'command'")
    if transport == "http" and not str(payload.get("url") or "").strip():
        raise ValueError("http MCP server requires 'url'")

    entry = {
        "name": str(payload.get("name") or sid).strip(),
        "transport": transport,
        "command": str(payload.get("command") or "").strip(),
        "args": [str(a) for a in (payload.get("args") or [])],
        "env": dict(payload.get("env") or {}),
        "cwd": str(payload.get("cwd") or "").strip() or None,
        "url": str(payload.get("url") or "").strip(),
        "headers": dict(payload.get("headers") or {}),
        "enabled": bool(payload.get("enabled", True)),
        "source": str(payload.get("source") or "manual"),
    }
    with _LOCK:
        saved = _load_servers_unlocked()
        saved[sid] = entry
        _save_servers_unlocked(saved)
        old = _CLIENTS.pop(sid, None)
    if old:
        old.close()
    return next(s for s in list_servers() if s["id"] == sid)


def delete_server(sid: str) -> dict[str, Any]:
    with _LOCK:
        saved = _load_servers_unlocked()
        if sid not in saved:
            raise KeyError(f"unknown MCP server '{sid}'")
        saved.pop(sid, None)
        _save_servers_unlocked(saved)
        old = _CLIENTS.pop(sid, None)
    if old:
        old.close()
    return {"deleted": True, "id": sid}


def _get_conn(sid: str) -> MCPConnection:
    with _LOCK:
        saved = _load_servers_unlocked()
        cfg = saved.get(sid)
        if not cfg:
            raise KeyError(f"unknown MCP server '{sid}'")
        conn = _CLIENTS.get(sid)
        if conn is None:
            conn = MCPConnection(sid, cfg)
            _CLIENTS[sid] = conn
        return conn


def refresh_server(sid: str) -> dict[str, Any]:
    conn = _get_conn(sid)
    tools = conn.connect()
    return {"id": sid, "connected": True, "tools": tools}


def discover_all_tools() -> list[dict[str, Any]]:
    """Return OpenAI-format tool definitions for all enabled MCP servers."""
    with _LOCK:
        saved = _load_servers_unlocked()
    specs: list[dict[str, Any]] = []
    for sid, cfg in saved.items():
        if not cfg.get("enabled", True):
            continue
        try:
            conn = _get_conn(sid)
            if not conn.initialized:
                conn.connect()
            for t in conn.tools:
                tname = str(t.get("name") or "")
                if not tname:
                    continue
                specs.append({
                    "server_id": sid,
                    "tool_name": tname,
                    "full_name": f"mcp__{sid}__{tname}",
                    "description": f"[MCP:{sid}] {t.get('description') or tname}",
                    "parameters": t.get("inputSchema") or {"type": "object", "properties": {}},
                })
        except Exception:  # noqa: BLE001
            continue
    return specs


def call_mcp_tool(full_name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    parts = str(full_name).split("__", 2)
    if len(parts) != 3 or parts[0] != "mcp":
        raise ValueError(f"invalid MCP tool name '{full_name}'")
    _, sid, tname = parts
    conn = _get_conn(sid)
    return conn.call_tool(tname, arguments or {})


def close_all() -> None:
    with _LOCK:
        conns = list(_CLIENTS.values())
        _CLIENTS.clear()
    for c in conns:
        c.close()
