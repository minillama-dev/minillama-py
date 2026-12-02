"""Deprecated GPU layout shim.

MiniLlama deliberately does not calculate layer placement. llama.cpp's own automatic
GPU-layer selection and --fit setting place what fits in VRAM and leave the remainder
on the CPU. This module remains only for compatibility with older imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Plan:
    mode: str = "fit"
    args: list = field(default_factory=list)
    placement: dict = field(default_factory=dict)
    reason: str = "automatic llama.cpp GPU/CPU placement"


def plan(model, gpus, cfg=None) -> Plan:
    return Plan()


def detect_gpus() -> list:
    """Retained for callers that want a basic GPU inventory; no placement is computed."""
    import subprocess
    import shutil
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = []
        for line in result.stdout.splitlines():
            try:
                index, name, used, total, free = [x.strip() for x in line.split(",")]
                out.append({"index": int(index), "name": name, "backend": "CUDA",
                            "used_mb": int(used), "total_mb": int(total), "free_mb": int(free)})
            except (TypeError, ValueError):
                continue
        return out
    except (OSError, subprocess.SubprocessError):
        return []
