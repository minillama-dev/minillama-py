"""Speculative decoding planner for MTP, matched draft GGUFs and n-gram modes.

Modes are intentionally benchmarkable: speculative decoding is workload-dependent
and can reduce speed when draft acceptance is poor.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from typing import Optional

from . import config, models

_help_cache: dict[str, str] = {}
NO_WINDOW = 0x08000000
_VALID_MODES = {"auto", "off", "ngram-mod", "ngram-cache", "ngram-simple"}


def server_help(exe) -> str:
    key = str(exe)
    if key not in _help_cache:
        try:
            p = subprocess.run([key, "--help"], capture_output=True, text=True, timeout=30,
                               creationflags=NO_WINDOW if os.name == "nt" else 0, errors="replace")
            _help_cache[key] = (p.stdout or "") + (p.stderr or "")
        except (OSError, subprocess.SubprocessError):
            _help_cache[key] = ""
    return _help_cache[key]


@dataclass
class Plan:
    kind: str = "none"            # none | mtp | draft | ngram-mod | ngram-cache | ngram-simple
    args: list = field(default_factory=list)
    note: str = ""
    draft: Optional[str] = None


def mode_for(model_name: str) -> str:
    cfg = config.load()
    per_model = (cfg.get("mtp_models") or {}).get(model_name)
    if per_model in ("on", "auto", "off"):
        return "auto" if per_model == "on" else per_model
    mode = str(cfg.get("speculation_mode") or "").lower()
    if mode in _VALID_MODES:
        return mode
    # Compatibility with configs created before the new speculation selector.
    legacy = str(cfg.get("mtp") or "auto").lower()
    return "off" if legacy == "off" else "auto"


def set_mode(model_name: str, mode: str) -> None:
    mode = str(mode).lower()
    # Keep the existing per-model CLI switch working (on/auto/off).
    if mode not in ("on", "auto", "off"):
        raise ValueError("per-model mode must be on, auto or off")
    cfg = config.load()
    cfg.setdefault("mtp_models", {})[model_name] = mode
    config.save(cfg)


def tokens_signature(path) -> tuple:
    """Sample tokenizer vocabulary at several points to avoid prefix-only matches."""
    f = models.read_fields(path, keys={"tokenizer.ggml.tokens"})
    toks = f.get("tokenizer.ggml.tokens") or []
    n = len(toks)
    if not n:
        return (0,)
    width = 64
    mid = n // 2
    return (n, tuple(toks[:width]), tuple(toks[max(0, mid-width//2):mid+width//2]),
            tuple(toks[-width:]))


def find_draft(info: "models.ModelInfo") -> Optional["models.ModelInfo"]:
    """Find a substantially smaller local GGUF with a sampled-identical tokenizer."""
    cands = [m for m in models.list_models()
             if m.name != info.name and m.size < info.size / 3]
    cands.sort(key=lambda m: ("draft" not in m.name.lower(), m.size))
    if not cands:
        return None
    try:
        sig = tokens_signature(info.path)
    except Exception:  # noqa: BLE001
        return None
    if not sig[0]:
        return None
    for m in cands:
        try:
            if tokens_signature(m.path) == sig:
                return m
        except Exception:  # noqa: BLE001
            continue
    return None


def _ngram_plan(kind: str, help_text: str) -> Plan:
    if "--spec-type" not in help_text or kind not in help_text:
        return Plan(note=f"{kind} is not supported by this llama.cpp build")
    args = ["--spec-type", kind]
    if kind == "ngram-mod":
        # Values mirror the upstream sample configuration; llama.cpp still verifies
        # every proposed token against the target model.
        for flag, value in (("--spec-ngram-mod-n-match", "24"),
                            ("--spec-ngram-mod-n-min", "48"),
                            ("--spec-ngram-mod-n-max", "64")):
            if flag in help_text:
                args += [flag, value]
    elif kind == "ngram-simple":
        for flag, value in (("--spec-ngram-simple-size-n", "12"),
                            ("--spec-ngram-simple-size-m", "48")):
            if flag in help_text:
                args += [flag, value]
    return Plan(kind, args, f"speculative decoding: {kind}")


def plan(exe, info: "models.ModelInfo", mode: Optional[str] = None) -> Plan:
    mode = (mode or mode_for(info.name)).lower()
    if mode not in _VALID_MODES:
        mode = "auto"
    if mode == "off":
        return Plan(note="speculative decoding off")

    h = server_help(exe)
    supports_spec = "--spec-type" in h
    if mode == "auto":
        # Prefer target-native MTP, then a locally available small draft model.
        if supports_spec and "draft-mtp" in h and info.has_mtp:
            return Plan("mtp", ["--spec-type", "draft-mtp"], "built-in MTP")
        if supports_spec and ("--spec-draft-model" in h or "--model-draft" in h):
            d = find_draft(info)
            if d:
                flag = "--spec-draft-model" if "--spec-draft-model" in h else "--model-draft"
                args = ["--spec-type", "draft-simple", flag, d.path]
                if "--spec-draft-n-max" in h:
                    args += ["--spec-draft-n-max", "8"]
                return Plan("draft", args, f"draft model {d.name}", d.path)
        # No second model download required. This often helps code/reasoning/repeated
        # patterns; the benchmark panel shows if it helps this user's actual workload.
        for kind in ("ngram-mod", "ngram-cache"):
            candidate = _ngram_plan(kind, h)
            if candidate.args:
                return candidate
        return Plan(note="no supported speculative method in this llama.cpp build")

    if mode in ("ngram-mod", "ngram-cache", "ngram-simple"):
        return _ngram_plan(mode, h)
    return Plan(note=f"unsupported speculative mode: {mode}")
