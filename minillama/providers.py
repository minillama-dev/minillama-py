"""Unified Local + Cloud LLM provider registry and streaming/tool-calling router.

Supports:
  - local (MiniLlama's active llama.cpp / Strata / KoboldCpp / ik_llama runtime)
  - gemini (Google Gemini API - native generateContent / streamGenerateContent)
  - anthropic (Claude API - native /v1/messages)
  - openai, openrouter, deepseek, groq, xai, custom (OpenAI-compatible /chat/completions)

Keys are stored strictly locally in <data_dir>/providers.json and never logged.
Enabling a cloud provider explicitly whitelists only its API host in minillama.net.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import urlparse

import requests

from . import config, net

_LOCK = threading.Lock()

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "gemini": {
        "name": "Google Gemini",
        "kind": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "env_key": "GEMINI_API_KEY",
        "default_models": [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ],
    },
    "anthropic": {
        "name": "Anthropic Claude",
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "env_key": "ANTHROPIC_API_KEY",
        "default_models": [
            "claude-sonnet-4-20250514",
            "claude-opus-4-20250514",
            "claude-3-5-haiku-20241022",
        ],
    },
    "openai": {
        "name": "OpenAI",
        "kind": "openai",
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "default_models": ["gpt-4.1", "gpt-4.1-mini", "o4-mini", "gpt-4o"],
    },
    "openrouter": {
        "name": "OpenRouter",
        "kind": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "default_models": [
            "google/gemini-2.5-pro",
            "anthropic/claude-sonnet-4",
            "openai/gpt-4.1",
            "deepseek/deepseek-r1",
        ],
    },
    "deepseek": {
        "name": "DeepSeek",
        "kind": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
        "default_models": ["deepseek-chat", "deepseek-reasoner"],
    },
    "groq": {
        "name": "Groq",
        "kind": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "default_models": ["llama-3.3-70b-versatile", "qwen/qwen3-32b"],
    },
    "xai": {
        "name": "xAI (Grok)",
        "kind": "openai",
        "base_url": "https://api.x.ai/v1",
        "env_key": "XAI_API_KEY",
        "default_models": ["grok-3", "grok-3-mini"],
    },
    "custom": {
        "name": "Custom OpenAI-Compatible",
        "kind": "openai",
        "base_url": "http://127.0.0.1:1234/v1",
        "env_key": "",
        "default_models": [],
    },
}


def _store_path() -> Path:
    p = config.data_dir() / "providers.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_unlocked() -> dict[str, dict[str, Any]]:
    p = _store_path()
    if p.is_file():
        try:
            raw = json.loads(p.read_text("utf-8"))
            if isinstance(raw, dict):
                return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
        except (OSError, ValueError):
            pass
    return {}


def _save_unlocked(data: dict[str, dict[str, Any]]) -> None:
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


def _mask_key(key: str) -> str:
    s = str(key or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "••••"
    return f"{s[:4]}••••{s[-4:]}"


def _allow_provider_host(base_url: str) -> None:
    host = (urlparse(base_url).hostname or "").strip().lower()
    if host and host not in ("127.0.0.1", "localhost", "::1"):
        try:
            net.allow(host)
        except Exception:  # noqa: BLE001
            pass


def list_providers(*, include_secrets: bool = False) -> list[dict[str, Any]]:
    """Return configured + preset providers (secrets masked unless include_secrets=True)."""
    with _LOCK:
        saved = _load_unlocked()
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pid, preset in PROVIDER_PRESETS.items():
        seen.add(pid)
        rec = dict(saved.get(pid) or {})
        env_key = os.environ.get(preset.get("env_key") or "", "") if preset.get("env_key") else ""
        api_key = str(rec.get("api_key") or env_key or "").strip()
        enabled = bool(rec.get("enabled", bool(api_key and pid != "custom")))
        item = {
            "id": pid,
            "name": rec.get("name") or preset["name"],
            "kind": rec.get("kind") or preset["kind"],
            "base_url": rec.get("base_url") or preset["base_url"],
            "enabled": enabled,
            "has_key": bool(api_key),
            "key_preview": _mask_key(api_key),
            "models": list(rec.get("models") or preset.get("default_models") or []),
            "preset": True,
        }
        if include_secrets:
            item["api_key"] = api_key
        out.append(item)
    for pid, rec in saved.items():
        if pid in seen:
            continue
        api_key = str(rec.get("api_key") or "").strip()
        item = {
            "id": pid,
            "name": rec.get("name") or pid,
            "kind": rec.get("kind") or "openai",
            "base_url": rec.get("base_url") or "",
            "enabled": bool(rec.get("enabled", True)),
            "has_key": bool(api_key),
            "key_preview": _mask_key(api_key),
            "models": list(rec.get("models") or []),
            "preset": False,
        }
        if include_secrets:
            item["api_key"] = api_key
        out.append(item)
    return out


def get_provider(pid: str, *, include_secrets: bool = False) -> Optional[dict[str, Any]]:
    want = str(pid or "").strip().lower()
    for p in list_providers(include_secrets=include_secrets):
        if p["id"].lower() == want:
            return p
    return None


def upsert_provider(payload: dict[str, Any]) -> dict[str, Any]:
    """Create or update a provider entry. Explicitly whitelists its host when enabled."""
    if not isinstance(payload, dict):
        raise ValueError("provider payload must be an object")
    pid = str(payload.get("id") or "").strip().lower()
    if not pid:
        raise ValueError("provider id is required")
    if pid == "local":
        raise ValueError("'local' is reserved for MiniLlama's local runtime")
    preset = PROVIDER_PRESETS.get(pid) or {}
    with _LOCK:
        saved = _load_unlocked()
        cur = dict(saved.get(pid) or {})
        base_url = str(payload.get("base_url") or cur.get("base_url") or preset.get("base_url") or "").strip().rstrip("/")
        if not base_url:
            raise ValueError("base_url is required")
        kind = str(payload.get("kind") or cur.get("kind") or preset.get("kind") or "openai").strip().lower()
        if kind not in ("openai", "gemini", "anthropic"):
            raise ValueError("kind must be openai, gemini, or anthropic")
        name = str(payload.get("name") or cur.get("name") or preset.get("name") or pid).strip()
        api_key = cur.get("api_key") or ""
        if "api_key" in payload:
            raw_k = str(payload.get("api_key") or "").strip()
            if raw_k and "••••" not in raw_k:
                api_key = raw_k
            elif raw_k == "":
                api_key = ""
        models_list = cur.get("models") or list(preset.get("default_models") or [])
        if "models" in payload:
            raw_m = payload["models"]
            if isinstance(raw_m, str):
                models_list = [x.strip() for x in raw_m.replace("\n", ",").split(",") if x.strip()]
            elif isinstance(raw_m, list):
                models_list = [str(x).strip() for x in raw_m if str(x).strip()]
        enabled = bool(payload.get("enabled", cur.get("enabled", True)))
        saved[pid] = {
            "name": name,
            "kind": kind,
            "base_url": base_url,
            "api_key": api_key,
            "models": models_list,
            "enabled": enabled,
        }
        _save_unlocked(saved)
    if enabled:
        _allow_provider_host(base_url)
    return get_provider(pid, include_secrets=False) or saved[pid]


def delete_provider(pid: str) -> dict[str, Any]:
    want = str(pid or "").strip().lower()
    with _LOCK:
        saved = _load_unlocked()
        if want not in saved:
            raise KeyError(f"unknown provider '{pid}'")
        saved.pop(want, None)
        _save_unlocked(saved)
    return {"deleted": True, "id": want}


def all_selectable_models(local_models: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    """Unified list of local GGUF models + enabled cloud provider models."""
    items: list[dict[str, Any]] = []
    if local_models is None:
        try:
            from . import models as local_mod
            local_models = [{"name": m.name, "arch": m.arch, "max_ctx": m.max_ctx, "size": m.size} for m in local_mod.list_models()]
        except Exception:  # noqa: BLE001
            local_models = []
    for m in local_models:
        items.append({
            "id": m["name"],
            "model": m["name"],
            "provider": "local",
            "provider_name": "Local",
            "cloud": False,
            "label": m["name"],
        })
    for p in list_providers(include_secrets=False):
        if not p["enabled"]:
            continue
        if p["preset"] and p["id"] != "custom" and not p["has_key"]:
            continue
        for mid in p.get("models") or []:
            items.append({
                "id": f"{p['id']}/{mid}",
                "model": mid,
                "provider": p["id"],
                "provider_name": p["name"],
                "cloud": True,
                "label": f"{mid} ({p['name']})",
            })
    return items


def parse_model_ref(model_ref: str) -> tuple[str, str]:
    """Split 'provider/model' into (provider_id, model_name), defaulting to ('local', ref)."""
    raw = str(model_ref or "").strip()
    if "/" in raw:
        head, tail = raw.split("/", 1)
        if head.lower() == "local":
            return "local", tail
        if get_provider(head.lower()):
            return head.lower(), tail
    return "local", raw


def _post_stream(url: str, headers: dict[str, str], body: dict[str, Any], timeout: int = 180) -> requests.Response:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return requests.post(url, headers=headers, json=body, stream=True, timeout=timeout)
    _allow_provider_host(url)
    return net._request("POST", url, headers=headers, json=body, stream=True, timeout=timeout)


# --------------------------------------------------------------------------- Unified streaming + tool-calling


def _stream_openai_compat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    temperature: float = 0.2,
    max_tokens: int = 0,
    timeout: int = 180,
) -> Iterator[dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
    }
    if max_tokens and max_tokens > 0:
        payload["max_tokens"] = int(max_tokens)
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    resp = _post_stream(f"{base_url.rstrip('/')}/chat/completions", headers, payload, timeout=timeout)
    try:
        if resp.status_code >= 400:
            txt = ""
            try:
                txt = resp.text[:400]
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"Provider HTTP {resp.status_code}: {txt}")

        tool_acc: dict[int, dict[str, Any]] = {}
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except ValueError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reasoning_content"):
                yield {"type": "reasoning", "text": str(delta["reasoning_content"])}
            if delta.get("content"):
                yield {"type": "text", "text": str(delta["content"])}
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_acc.setdefault(idx, {"id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}", "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["arguments"] += str(fn["arguments"])

        for idx in sorted(tool_acc):
            slot = tool_acc[idx]
            try:
                args = json.loads(slot["arguments"]) if slot["arguments"].strip() else {}
            except ValueError:
                args = {"_raw": slot["arguments"]}
            if slot["name"]:
                yield {"type": "tool_call", "id": slot["id"], "name": slot["name"], "arguments": args}
    finally:
        net._safe_close(resp)


def _to_gemini_payload(
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    sys_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "system":
            sys_parts.append(str(content))
            continue
        if role == "assistant":
            parts: list[dict[str, Any]] = []
            if isinstance(content, str) and content:
                parts.append({"text": content})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except ValueError:
                    args = {}
                parts.append({"functionCall": {"name": fn.get("name") or "", "args": args}})
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            name = m.get("name") or "tool"
            contents.append({
                "role": "user",
                "parts": [{"functionResponse": {"name": name, "response": {"result": str(content)}}}],
            })
        else:
            contents.append({"role": "user", "parts": [{"text": str(content)}]})

    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": temperature},
    }
    if max_tokens and max_tokens > 0:
        body["generationConfig"]["maxOutputTokens"] = int(max_tokens)
    if sys_parts:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
    if tools:
        decls = []
        for t in tools:
            fn = t.get("function") or {}
            decls.append({
                "name": fn.get("name") or "",
                "description": fn.get("description") or "",
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        body["tools"] = [{"functionDeclarations": decls}]
    return body


def _stream_gemini(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    temperature: float = 0.2,
    max_tokens: int = 0,
    timeout: int = 180,
) -> Iterator[dict[str, Any]]:
    if not api_key:
        raise ValueError("Google Gemini API key is required")
    url = f"{base_url.rstrip('/')}/models/{model}:streamGenerateContent?alt=sse&key={api_key}"
    body = _to_gemini_payload(messages, tools, temperature, max_tokens)
    resp = _post_stream(url, {"Content-Type": "application/json"}, body, timeout=timeout)
    try:
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:400]}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except ValueError:
                continue
            for cand in chunk.get("candidates") or []:
                for part in (cand.get("content") or {}).get("parts") or []:
                    if part.get("thought") and part.get("text"):
                        yield {"type": "reasoning", "text": str(part["text"])}
                    elif part.get("text"):
                        yield {"type": "text", "text": str(part["text"])}
                    elif part.get("functionCall"):
                        fc = part["functionCall"]
                        yield {
                            "type": "tool_call",
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "name": str(fc.get("name") or ""),
                            "arguments": dict(fc.get("args") or {}),
                        }
    finally:
        net._safe_close(resp)


def _stream_anthropic(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    timeout: int = 180,
) -> Iterator[dict[str, Any]]:
    if not api_key:
        raise ValueError("Anthropic API key is required")
    sys_parts: list[str] = []
    ant_msgs: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "system":
            sys_parts.append(str(content))
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    inp = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except ValueError:
                    inp = {}
                blocks.append({"type": "tool_use", "id": tc.get("id") or f"tu_{uuid.uuid4().hex[:8]}", "name": fn.get("name") or "", "input": inp})
            ant_msgs.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif role == "tool":
            ant_msgs.append({
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": m.get("tool_call_id") or "", "content": str(content)}],
            })
        else:
            ant_msgs.append({"role": "user", "content": str(content)})

    body: dict[str, Any] = {
        "model": model,
        "messages": ant_msgs,
        "max_tokens": int(max_tokens or 4096),
        "temperature": temperature,
        "stream": True,
    }
    if sys_parts:
        body["system"] = "\n\n".join(sys_parts)
    if tools:
        body["tools"] = [
            {
                "name": (t.get("function") or {}).get("name") or "",
                "description": (t.get("function") or {}).get("description") or "",
                "input_schema": (t.get("function") or {}).get("parameters") or {"type": "object", "properties": {}},
            }
            for t in tools
        ]
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    resp = _post_stream(f"{base_url.rstrip('/')}/messages", headers, body, timeout=timeout)
    try:
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {resp.text[:400]}")
        cur_tool: Optional[dict[str, Any]] = None
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str:
                continue
            try:
                ev = json.loads(data_str)
            except ValueError:
                continue
            etype = ev.get("type")
            if etype == "content_block_start":
                cb = ev.get("content_block") or {}
                if cb.get("type") == "tool_use":
                    cur_tool = {"id": cb.get("id") or f"call_{uuid.uuid4().hex[:8]}", "name": cb.get("name") or "", "json": ""}
            elif etype == "content_block_delta":
                delta = ev.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield {"type": "text", "text": str(delta["text"])}
                elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                    yield {"type": "reasoning", "text": str(delta["thinking"])}
                elif delta.get("type") == "input_json_delta" and cur_tool is not None:
                    cur_tool["json"] += str(delta.get("partial_json") or "")
            elif etype == "content_block_stop" and cur_tool is not None:
                try:
                    args = json.loads(cur_tool["json"]) if cur_tool["json"].strip() else {}
                except ValueError:
                    args = {"_raw": cur_tool["json"]}
                yield {"type": "tool_call", "id": cur_tool["id"], "name": cur_tool["name"], "arguments": args}
                cur_tool = None
    finally:
        net._safe_close(resp)


def stream_chat(
    model_ref: str,
    messages: list[dict[str, Any]],
    *,
    mgr: Any = None,
    tools: Optional[list[dict[str, Any]]] = None,
    temperature: float = 0.2,
    max_tokens: int = 0,
) -> Iterator[dict[str, Any]]:
    """Stream normalized events ({type: text|reasoning|tool_call, ...}) from any local or cloud model."""
    provider_id, model_name = parse_model_ref(model_ref)
    if provider_id == "local":
        if mgr is not None and hasattr(mgr, "ensure"):
            mgr.ensure(model_name or None)
        port = getattr(mgr, "port", None) or config.load().get("internal_port") or 11436
        base_url = f"http://127.0.0.1:{int(port)}/v1"
        use_model = model_name or (getattr(getattr(mgr, "info", None), "name", None) or "local")
        yield from _stream_openai_compat(
            base_url, "", use_model, messages, tools=tools, temperature=temperature, max_tokens=max_tokens,
        )
        return

    prov = get_provider(provider_id, include_secrets=True)
    if not prov:
        raise ValueError(f"Unknown provider '{provider_id}'")
    if not prov.get("enabled"):
        raise ValueError(f"Provider '{prov['name']}' is disabled")
    kind = prov.get("kind") or "openai"
    if kind == "gemini":
        yield from _stream_gemini(
            prov["base_url"], prov.get("api_key") or "", model_name, messages,
            tools=tools, temperature=temperature, max_tokens=max_tokens,
        )
    elif kind == "anthropic":
        yield from _stream_anthropic(
            prov["base_url"], prov.get("api_key") or "", model_name, messages,
            tools=tools, temperature=temperature, max_tokens=max_tokens or 4096,
        )
    else:
        yield from _stream_openai_compat(
            prov["base_url"], prov.get("api_key") or "", model_name, messages,
            tools=tools, temperature=temperature, max_tokens=max_tokens,
        )
