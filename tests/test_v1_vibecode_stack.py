"""Tests for MiniLlama Cloud+Local Providers, MCP Client, and Universal Harness Importer."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import requests

from minillama import cli, extensions, mcp_client, providers, server


@pytest.fixture
def isolated_v1(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr("minillama.config.data_dir", lambda: data_dir)
    monkeypatch.setattr("minillama.net.allow", lambda host: [host])
    mcp_client.close_all()
    return tmp_path, data_dir


def test_providers_registry_and_model_routing(isolated_v1):
    res = providers.upsert_provider({
        "id": "gemini",
        "api_key": "AIzaSyTestKey1234567890",
        "enabled": True,
    })
    assert res["id"] == "gemini"
    assert res["enabled"] is True
    assert res["has_key"] is True
    assert "1234567890" not in res["key_preview"]

    assert providers.parse_model_ref("gemini/gemini-2.5-pro") == ("gemini", "gemini-2.5-pro")
    assert providers.parse_model_ref("my-local-gguf") == ("local", "my-local-gguf")

    selectable = providers.all_selectable_models(local_models=[{"name": "qwen3-8b"}])
    ids = [m["id"] for m in selectable]
    assert "qwen3-8b" in ids
    assert "gemini/gemini-2.5-pro" in ids

    providers.delete_provider("gemini")


def test_mcp_stdio_and_http_clients(isolated_v1, tmp_path):
    # 1. Real stdio MCP echo server in Python
    stdio_script = tmp_path / "fake_mcp.py"
    stdio_script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    m = req.get('method')\n"
        "    if m == 'initialize':\n"
        "        out = {'jsonrpc':'2.0','id':req['id'],'result':{'protocolVersion':'2024-11-05','capabilities':{}}}\n"
        "    elif m == 'tools/list':\n"
        "        out = {'jsonrpc':'2.0','id':req['id'],'result':{'tools':[{'name':'ping','description':'Ping tool','inputSchema':{'type':'object','properties':{'msg':{'type':'string'}}}}]}}\n"
        "    elif m == 'tools/call':\n"
        "        out = {'jsonrpc':'2.0','id':req['id'],'result':{'content':[{'type':'text','text':'pong:' + req['params']['arguments'].get('msg','')}]}}\n"
        "    else:\n"
        "        continue\n"
        "    sys.stdout.write(json.dumps(out) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    mcp_client.upsert_server({"id": "echo_stdio", "transport": "stdio", "command": sys.executable, "args": [str(stdio_script)]})
    ref = mcp_client.refresh_server("echo_stdio")
    assert [t["name"] for t in ref["tools"]] == ["ping"]
    call_res = mcp_client.call_mcp_tool("mcp__echo_stdio__ping", {"msg": "hello"})
    assert call_res["ok"] is True
    assert call_res["text"] == "pong:hello"

    # 2. Real HTTP MCP server
    class FakeMCPHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(ln) or b"{}")
            m = req.get("method")
            if m == "initialize":
                res = {"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2024-11-05"}}
            elif m == "tools/list":
                res = {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{"name": "add", "description": "Add", "inputSchema": {"type": "object"}}]}}
            elif m == "tools/call":
                a = req["params"]["arguments"]
                res = {"jsonrpc": "2.0", "id": req["id"], "result": {"content": [{"type": "text", "text": str(a["a"] + a["b"])}]}}
            else:
                self.send_response(202)
                self.end_headers()
                return
            raw = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), FakeMCPHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        mcp_client.upsert_server({"id": "math_http", "transport": "http", "url": f"http://127.0.0.1:{srv.server_address[1]}"})
        assert len(mcp_client.refresh_server("math_http")["tools"]) == 1
        assert mcp_client.call_mcp_tool("mcp__math_http__add", {"a": 19, "b": 23})["text"] == "42"
    finally:
        mcp_client.close_all()
        srv.shutdown()
        srv.server_close()


def test_universal_harness_importer_and_native_python_plugin(isolated_v1, tmp_path):
    fake_home = tmp_path / "fake_home"
    ws = tmp_path / "project"
    ws.mkdir(parents=True)

    # Claude Code .mcp.json + CLAUDE.md
    (ws / ".mcp.json").write_text(json.dumps({"mcpServers": {"claude_fs": {"command": "npx", "args": ["-y", "fs"]}}}), encoding="utf-8")
    (ws / "CLAUDE.md").write_text("Always write tests.", encoding="utf-8")
    # Cursor .cursor/mcp.json + .cursorrules
    (ws / ".cursor").mkdir()
    (ws / ".cursor" / "mcp.json").write_text(json.dumps({"mcpServers": {"cursor_http": {"url": "https://mcp.example.com"}}}), encoding="utf-8")
    (ws / ".cursorrules").write_text("Use TypeScript strict mode.", encoding="utf-8")
    # OpenCode opencode.json
    (ws / "opencode.json").write_text(json.dumps({"mcp": {"oc_tool": {"type": "local", "command": ["python", "srv.py"]}}}), encoding="utf-8")
    # Pi pi.json + skill
    (ws / ".pi" / "skills" / "deploy").mkdir(parents=True)
    (ws / ".pi" / "skills" / "deploy" / "SKILL.md").write_text("---\nname: deploy-skill\ndescription: Deploy helper\n---\nRun deploy.", encoding="utf-8")
    # Codex config.toml
    (fake_home / ".codex").mkdir(parents=True)
    (fake_home / ".codex" / "config.toml").write_text('[mcp_servers.codex_srv]\ncommand = "uvx"\nargs = ["mcp-git"]\n', encoding="utf-8")
    # Gemini CLI settings.json
    (fake_home / ".gemini").mkdir(parents=True)
    (fake_home / ".gemini" / "settings.json").write_text(json.dumps({"mcpServers": {"gem_srv": {"httpUrl": "https://gem.example.com/mcp"}}}), encoding="utf-8")

    imported = extensions.import_from_harnesses(workspace=ws, home=fake_home)
    for h in ("claude", "cursor", "opencode", "pi", "codex", "gemini"):
        assert h in imported["harnesses"]
    for m in ("claude_fs", "cursor_http", "oc_tool", "codex_srv", "gem_srv"):
        assert m in imported["imported_mcp"]
    assert "deploy-skill" in imported["imported_skills"]
    assert imported["rules_found"] >= 2

    # Native Python plugin
    plug = extensions.plugins_dir() / "mathplug.py"
    plug.write_text(
        "def _double(args, workspace=None):\n"
        "    return str(int(args.get('n', 0)) * 2)\n"
        "TOOLS = [{'name': 'double', 'description': 'Double a number', 'parameters': {'type':'object','properties':{'n':{'type':'integer'}}}, 'handler': _double, 'mutates': False}]\n",
        encoding="utf-8",
    )
    loaded = extensions.load_native_plugins(workspace=ws)
    assert any(t["name"] == "plugin__mathplug__double" for t in loaded)
    double_tool = next(t for t in loaded if t["name"] == "plugin__mathplug__double")
    assert double_tool["handler"]({"n": 21}) == "42"


def test_http_v1_endpoints_and_cli_parsers(isolated_v1, tmp_path):
    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-MiniLlama": "1"}
    try:
        assert requests.get(f"{base}/api/providers", headers=hdr, timeout=5).status_code == 200
        assert requests.get(f"{base}/api/mcp/servers", headers=hdr, timeout=5).status_code == 200
        assert requests.get(f"{base}/api/extensions", headers=hdr, timeout=5).status_code == 200
        # Vibecode routes are completely removed
        assert requests.get(f"{base}/api/code/sessions", headers=hdr, timeout=5).status_code == 404
    finally:
        srv.shutdown()
        srv.server_close()

    # CLI subcommands parse cleanly (and 'code' is removed)
    p = cli.build_parser()
    assert p.parse_args(["provider", "list"]).cmd == "provider"
    assert p.parse_args(["mcp", "list"]).cmd == "mcp"
    assert p.parse_args(["plugins", "import"]).cmd == "plugins"
    with pytest.raises(SystemExit):
        p.parse_args(["code"])

    # Dashboard HTML has Vibecode completely removed
    html = (Path(__file__).resolve().parent.parent / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for forbidden in ('id="view-code"', 'data-view="code"', '/api/code/sessions', 'Pi Workbench'):
        assert forbidden not in html
