"""Universal extension, skill, rule, and MCP importer + native Python/JS plugin loader.

Supports importing from other coding harnesses (both user home and workspace):
  - Claude Code (.claude/settings.json, .mcp.json, CLAUDE.md, .claude/skills/)
  - Cursor      (.cursor/mcp.json, .cursor/rules/*.mdc, .cursorrules)
  - OpenCode    (opencode.json, .opencode/opencode.json, .opencode/skills/)
  - Pi          (.pi/settings.json, pi.json, .pi/skills/)
  - Codex       (.codex/config.toml, AGENTS.md, .codex/skills/)
  - Cline       (cline_mcp_settings.json, .clinerules)
  - Gemini CLI  (.gemini/settings.json, GEMINI.md, .gemini/skills/)

Also loads native MiniLlama plugins from <data_dir>/plugins/ and <workspace>/.minillama/plugins/:
  - Python plugins (*.py): exposes TOOLS = [{"name", "description", "parameters", "handler", "mutates"}]
  - JavaScript/Node plugins (*.js / *.mjs): supports --manifest (JSON) and --call <tool> with JSON stdin
  - SKILL.md bundles (**/SKILL.md): YAML frontmatter name/description + markdown instructions
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from . import config, mcp_client

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n([\s\S]*?)\r?\n---\s*\r?\n?([\s\S]*)$")


def plugins_dir() -> Path:
    d = config.data_dir() / "plugins"
    d.mkdir(parents=True, exist_ok=True)
    return d


def skills_dir() -> Path:
    d = config.data_dir() / "skills"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text("utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _parse_simple_toml_mcp(text: str) -> dict[str, dict[str, Any]]:
    """Minimal parser for Codex [mcp_servers.<name>] TOML sections (no external deps)."""
    try:
        import tomllib  # Python 3.11+
        data = tomllib.loads(text)
        raw = data.get("mcp_servers") or data.get("mcpServers") or {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    except Exception:  # noqa: BLE001
        pass
    out: dict[str, dict[str, Any]] = {}
    cur_name: Optional[str] = None
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = re.match(r"^\[mcp_servers\.([^\]]+)\]$", ln)
        if m:
            cur_name = m.group(1).strip().strip('"').strip("'")
            out.setdefault(cur_name, {})
            continue
        if ln.startswith("["):
            cur_name = None
            continue
        if cur_name and "=" in ln:
            k, v = ln.split("=", 1)
            k = k.strip()
            v = v.strip()
            try:
                out[cur_name][k] = json.loads(v)
            except ValueError:
                out[cur_name][k] = v.strip('"').strip("'")
    return out


def _extract_mcp_map(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract MCP server definitions across Claude/Cursor/OpenCode/Pi/Cline/Gemini schemas."""
    out: dict[str, dict[str, Any]] = {}
    for key in ("mcpServers", "mcp_servers", "mcp"):
        block = data.get(key)
        if not isinstance(block, dict):
            continue
        for name, cfg in block.items():
            if not isinstance(cfg, dict):
                continue
            # OpenCode uses {"type": "local", "command": ["npx", ...]} or {"type": "remote", "url": "..."}
            if isinstance(cfg.get("command"), list) and cfg["command"]:
                cmd = str(cfg["command"][0])
                args = [str(a) for a in cfg["command"][1:]]
                out[str(name)] = {
                    "transport": "stdio",
                    "command": cmd,
                    "args": args,
                    "env": dict(cfg.get("environment") or cfg.get("env") or {}),
                    "enabled": bool(cfg.get("enabled", True)),
                }
            elif cfg.get("url") or cfg.get("serverUrl") or cfg.get("httpUrl"):
                out[str(name)] = {
                    "transport": "http",
                    "url": str(cfg.get("url") or cfg.get("serverUrl") or cfg.get("httpUrl")),
                    "headers": dict(cfg.get("headers") or {}),
                    "enabled": bool(cfg.get("enabled", True)),
                }
            elif cfg.get("command"):
                out[str(name)] = {
                    "transport": "stdio",
                    "command": str(cfg["command"]),
                    "args": [str(a) for a in (cfg.get("args") or [])],
                    "env": dict(cfg.get("env") or cfg.get("environment") or {}),
                    "enabled": bool(cfg.get("enabled", True)),
                }
    return out


def _parse_skill_md(path: Path, source: str) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        raw = path.read_text("utf-8", errors="replace")
    except OSError:
        return None
    name = path.parent.name if path.name.lower() == "skill.md" else path.stem
    desc = ""
    body = raw.strip()
    m = _FRONTMATTER_RE.match(raw)
    if m:
        fm, body = m.group(1), m.group(2).strip()
        for ln in fm.splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                k = k.strip().lower()
                v = v.strip().strip('"').strip("'")
                if k == "name" and v:
                    name = v
                elif k == "description" and v:
                    desc = v
    if not desc:
        first_line = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), "")
        desc = first_line[:160]
    return {
        "name": name,
        "description": desc,
        "body": body,
        "path": str(path),
        "source": source,
    }


def _harness_roots(workspace: Optional[Path] = None, home: Optional[Path] = None) -> list[tuple[str, Path]]:
    h = Path(home) if home else Path.home()
    roots: list[tuple[str, Path]] = [
        ("claude", h / ".claude"),
        ("cursor", h / ".cursor"),
        ("opencode", h / ".config" / "opencode"),
        ("opencode", h / ".opencode"),
        ("pi", h / ".pi"),
        ("codex", h / ".codex"),
        ("cline", h / ".cline"),
        ("gemini", h / ".gemini"),
    ]
    if workspace:
        ws = Path(workspace)
        roots.extend([
            ("claude", ws / ".claude"),
            ("cursor", ws / ".cursor"),
            ("opencode", ws / ".opencode"),
            ("pi", ws / ".pi"),
            ("codex", ws / ".codex"),
            ("cline", ws / ".cline"),
            ("gemini", ws / ".gemini"),
            ("minillama", ws / ".minillama"),
        ])
    return roots


def discover_external_harnesses(workspace: Optional[str | Path] = None, home: Optional[Path] = None) -> dict[str, Any]:
    """Scan Claude Code, Cursor, OpenCode, Pi, Codex, Cline, and Gemini CLI configs (read-only)."""
    h = Path(home) if home else Path.home()
    ws = Path(workspace) if workspace else None
    found_mcp: dict[str, dict[str, Any]] = {}
    found_skills: list[dict[str, Any]] = []
    found_rules: list[dict[str, Any]] = []
    harnesses_seen: set[str] = set()

    json_candidates: list[tuple[str, Path]] = [
        ("claude", h / ".claude.json"),
        ("claude", h / ".claude" / "settings.json"),
        ("cursor", h / ".cursor" / "mcp.json"),
        ("opencode", h / ".config" / "opencode" / "opencode.json"),
        ("opencode", h / ".opencode" / "opencode.json"),
        ("pi", h / ".pi" / "settings.json"),
        ("pi", h / ".pi" / "pi.json"),
        ("cline", h / ".cline" / "cline_mcp_settings.json"),
        ("gemini", h / ".gemini" / "settings.json"),
    ]
    if ws:
        json_candidates.extend([
            ("claude", ws / ".mcp.json"),
            ("claude", ws / ".claude" / "settings.json"),
            ("cursor", ws / ".cursor" / "mcp.json"),
            ("opencode", ws / "opencode.json"),
            ("opencode", ws / ".opencode" / "opencode.json"),
            ("pi", ws / "pi.json"),
            ("pi", ws / ".pi" / "settings.json"),
            ("cline", ws / "cline_mcp_settings.json"),
            ("gemini", ws / ".gemini" / "settings.json"),
        ])

    for harness, path in json_candidates:
        data = _read_json(path)
        if not data:
            continue
        harnesses_seen.add(harness)
        for name, cfg in _extract_mcp_map(data).items():
            cfg["source"] = f"import:{harness}"
            found_mcp[name] = cfg

    # Codex config.toml
    for harness, path in [("codex", h / ".codex" / "config.toml")] + ([("codex", ws / ".codex" / "config.toml")] if ws else []):
        if path.is_file():
            harnesses_seen.add(harness)
            try:
                raw = path.read_text("utf-8", errors="replace")
                for name, cfg in _parse_simple_toml_mcp(raw).items():
                    if cfg.get("url"):
                        found_mcp[name] = {"transport": "http", "url": str(cfg["url"]), "headers": dict(cfg.get("headers") or {}), "enabled": True, "source": "import:codex"}
                    elif cfg.get("command"):
                        found_mcp[name] = {"transport": "stdio", "command": str(cfg["command"]), "args": [str(a) for a in (cfg.get("args") or [])], "env": dict(cfg.get("env") or {}), "enabled": True, "source": "import:codex"}
            except OSError:
                pass

    # Skills (SKILL.md) across all harness directories
    seen_skill_paths: set[str] = set()
    for harness, root in _harness_roots(ws, h):
        sdir = root / "skills"
        if not sdir.is_dir():
            continue
        harnesses_seen.add(harness)
        for sf in sdir.rglob("SKILL.md"):
            rp = str(sf.resolve()).lower()
            if rp in seen_skill_paths:
                continue
            seen_skill_paths.add(rp)
            parsed = _parse_skill_md(sf, source=harness)
            if parsed:
                found_skills.append(parsed)

    # Instruction / rule files in workspace (and global CLAUDE.md / GEMINI.md / AGENTS.md)
    rule_files: list[tuple[str, Path]] = []
    if ws:
        rule_files.extend([
            ("codex", ws / "AGENTS.md"),
            ("claude", ws / "CLAUDE.md"),
            ("gemini", ws / "GEMINI.md"),
            ("cursor", ws / ".cursorrules"),
            ("cline", ws / ".clinerules"),
        ])
        for sub_h, sub_dir, pat in (
            ("cursor", ws / ".cursor" / "rules", "*.mdc"),
            ("cursor", ws / ".cursor" / "rules", "*.md"),
            ("minillama", ws / ".minillama" / "rules", "*.md"),
            ("claude", ws / ".claude" / "rules", "*.md"),
        ):
            if sub_dir.is_dir():
                for rf in sorted(sub_dir.glob(pat)):
                    rule_files.append((sub_h, rf))
    for harness, rf in rule_files:
        if rf.is_file():
            harnesses_seen.add(harness)
            try:
                content = rf.read_text("utf-8", errors="replace").strip()
                if content:
                    found_rules.append({"harness": harness, "name": rf.name, "path": str(rf), "content": content[:12000]})
            except OSError:
                pass

    return {
        "harnesses": sorted(harnesses_seen),
        "mcp_servers": found_mcp,
        "skills": found_skills,
        "rules": found_rules,
    }


def import_from_harnesses(workspace: Optional[str | Path] = None, home: Optional[Path] = None) -> dict[str, Any]:
    """Import MCP servers and SKILL.md bundles from all detected coding harnesses into MiniLlama."""
    disc = discover_external_harnesses(workspace=workspace, home=home)
    imported_mcp: list[str] = []
    imported_skills: list[str] = []

    for name, cfg in disc["mcp_servers"].items():
        try:
            mcp_client.upsert_server({"id": name, "name": name, **cfg})
            imported_mcp.append(name)
        except Exception:  # noqa: BLE001
            continue

    sroot = skills_dir()
    for sk in disc["skills"]:
        src = Path(sk["path"])
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", sk["name"]).strip("-") or "skill"
        dest = sroot / safe_name / "SKILL.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src, dest)
            imported_skills.append(safe_name)
        except OSError:
            continue

    return {
        "harnesses": disc["harnesses"],
        "imported_mcp": imported_mcp,
        "imported_skills": imported_skills,
        "rules_found": len(disc["rules"]),
    }


# --------------------------------------------------------------------------- Native MiniLlama Plugins (Python + JS + SKILL.md)


def _load_python_plugin(path: Path) -> list[dict[str, Any]]:
    spec = importlib.util.spec_from_file_location(f"minillama_plugin_{path.stem}", str(path))
    if spec is None or spec.loader is None:
        return []
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    raw_tools = getattr(mod, "TOOLS", None)
    if not isinstance(raw_tools, list):
        return []
    out = []
    for t in raw_tools:
        if not isinstance(t, dict) or not t.get("name") or not callable(t.get("handler")):
            continue
        out.append({
            "name": f"plugin__{path.stem}__{t['name']}",
            "short_name": str(t["name"]),
            "plugin": path.stem,
            "runtime": "python",
            "path": str(path),
            "description": f"[Plugin:{path.stem}] {t.get('description') or t['name']}",
            "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            "mutates": bool(t.get("mutates", False)),
            "handler": t["handler"],
        })
    return out


def _load_js_plugin(path: Path) -> list[dict[str, Any]]:
    node = shutil.which("node")
    if not node:
        return []
    try:
        r = subprocess.run(
            [node, str(path), "--manifest"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=_NO_WINDOW, timeout=10,
        )
        if r.returncode != 0 or not (r.stdout or "").strip():
            return []
        manifest = json.loads(r.stdout.strip())
    except Exception:  # noqa: BLE001
        return []
    raw_tools = manifest if isinstance(manifest, list) else (manifest.get("tools") if isinstance(manifest, dict) else [])
    out = []
    for t in raw_tools or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        short_name = str(t["name"])

        def _make_handler(js_path: Path, tool_name: str, node_bin: str):
            def _run(args: dict[str, Any], workspace: Optional[str] = None) -> str:
                res = subprocess.run(
                    [node_bin, str(js_path), "--call", tool_name],
                    input=json.dumps({"arguments": args or {}, "workspace": workspace or ""}),
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    creationflags=_NO_WINDOW, timeout=30,
                )
                if res.returncode != 0:
                    raise RuntimeError((res.stderr or res.stdout or f"JS plugin exited {res.returncode}").strip()[:500])
                return (res.stdout or "").strip()
            return _run

        out.append({
            "name": f"plugin__{path.stem}__{short_name}",
            "short_name": short_name,
            "plugin": path.stem,
            "runtime": "node",
            "path": str(path),
            "description": f"[JS Plugin:{path.stem}] {t.get('description') or short_name}",
            "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            "mutates": bool(t.get("mutates", False)),
            "handler": _make_handler(path, short_name, node),
        })
    return out


def load_native_plugins(workspace: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Discover and load Python (*.py) and Node (*.js/*.mjs) tool plugins."""
    dirs = [plugins_dir()]
    if workspace:
        wp = Path(workspace) / ".minillama" / "plugins"
        if wp.is_dir():
            dirs.append(wp)
    tools: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.name.startswith("_") or not f.is_file():
                continue
            loaded: list[dict[str, Any]] = []
            try:
                if f.suffix.lower() == ".py":
                    loaded = _load_python_plugin(f)
                elif f.suffix.lower() in (".js", ".mjs"):
                    loaded = _load_js_plugin(f)
            except Exception:  # noqa: BLE001
                continue
            for t in loaded:
                if t["name"] not in seen_names:
                    seen_names.add(t["name"])
                    tools.append(t)
    return tools


def list_all_skills(workspace: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Return all installed MiniLlama SKILL.md skills + workspace-local skills."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    roots = [("minillama", skills_dir())]
    if workspace:
        roots.append(("workspace", Path(workspace) / ".minillama" / "skills"))
    for src, root in roots:
        if not root.is_dir():
            continue
        for sf in sorted(root.rglob("SKILL.md")):
            parsed = _parse_skill_md(sf, source=src)
            if parsed and parsed["name"] not in seen:
                seen.add(parsed["name"])
                out.append(parsed)
    return out


def extensions_summary(workspace: Optional[str | Path] = None) -> dict[str, Any]:
    """Unified overview for the Extensions & MCP UI tab."""
    disc = discover_external_harnesses(workspace=workspace)
    plugins = load_native_plugins(workspace=workspace)
    skills = list_all_skills(workspace=workspace)
    return {
        "mcp_servers": mcp_client.list_servers(),
        "plugins": [
            {k: v for k, v in t.items() if k != "handler"}
            for t in plugins
        ],
        "skills": [
            {k: v for k, v in s.items() if k != "body"}
            for s in skills
        ],
        "workspace_rules": [
            {"harness": r["harness"], "name": r["name"], "path": r["path"]}
            for r in disc["rules"]
        ],
        "detected_harnesses": disc["harnesses"],
        "detected_mcp_count": len(disc["mcp_servers"]),
        "detected_skills_count": len(disc["skills"]),
        "plugins_dir": str(plugins_dir()),
        "skills_dir": str(skills_dir()),
    }
