"""Model-aware placement for weight-shared recurrent/looped GGUF models.

Dory uses one physical recurrent block repeatedly. Its weights are shared across
all loop passes, so the correct safe policy is to keep that entire physical block
on one GPU where possible. The remaining input/output blocks continue to use
llama.cpp's normal multi-GPU layer splitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import hw, mtp


@dataclass
class Plan:
    args: list[str] = field(default_factory=list)
    note: str = "No loop-aware placement needed"
    active: bool = False
    architecture: str | None = None
    loops: int | None = None
    recurrent_layers: int | None = None
    recurrent_mb: int | None = None
    device: str | None = None
    free_mb: int | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "architecture": self.architecture,
            "loops": self.loops,
            "recurrent_layers": self.recurrent_layers,
            "recurrent_mb": self.recurrent_mb,
            "device": self.device,
            "free_mb": self.free_mb,
            "note": self.note,
            "reason": self.reason,
        }


def metadata_for(info) -> dict[str, Any] | None:
    """Return validated physical loop layout from the model's GGUF metadata."""
    arch = str(getattr(info, "arch", "") or "").lower()
    raw = (getattr(info, "extra", None) or {}).get("loop") or {}
    if arch != "dory" or raw.get("kind") != "dory":
        return None
    if not raw.get("layout_valid"):
        return {**raw, "valid": False}
    try:
        inputs = int(raw["input_layers"])
        recurrent = int(raw["recurrent_layers"])
        outputs = int(raw["output_layers"])
        physical = int(raw["physical_layers"])
        loops = int(raw.get("num_loops") or 1)
        recurrent_bytes = int(raw.get("recurrent_bytes") or 0)
    except (KeyError, TypeError, ValueError):
        return {**raw, "valid": False}
    if min(inputs, recurrent, outputs, physical, loops) < 1 or inputs + recurrent + outputs != physical:
        return {**raw, "valid": False}
    return {**raw, "valid": True, "input_layers": inputs,
            "recurrent_layers": recurrent, "output_layers": outputs,
            "physical_layers": physical, "num_loops": loops,
            "recurrent_bytes": recurrent_bytes,
            "recurrent_start": inputs, "recurrent_end": inputs + recurrent - 1}


def plan(exe, info, cfg: dict | None = None) -> Plan:
    """Pin the shared Dory recurrent weight block to the roomiest visible GPU.

    This is deliberately not random: device selection is deterministic and based
    on currently free memory. If placement flags/devices are unavailable, or the
    model's metadata cannot prove the recurrent block boundaries, ordinary
    llama.cpp multi-GPU layer splitting remains in control.
    """
    cfg = cfg or {}
    meta = metadata_for(info)
    if meta is None:
        return Plan(note="No supported loop metadata detected")
    common = dict(architecture="dory", loops=meta.get("num_loops"),
                  recurrent_layers=meta.get("recurrent_layers"),
                  recurrent_mb=(int(meta.get("recurrent_bytes") or 0) + (1024 * 1024 - 1)) // (1024 * 1024)
                  if meta.get("recurrent_bytes") else None)
    if not meta.get("valid"):
        return Plan(note="Dory detected; loop layout metadata is incomplete or inconsistent",
                    reason="No tensors were pinned because physical layer boundaries could not be verified",
                    **common)
    if not meta.get("recurrent_bytes"):
        return Plan(note="Dory detected; recurrent tensor size is unavailable, so GPU pinning was skipped",
                    reason="MiniLlama will not risk forcing an unknown-size recurrent block onto one GPU",
                    **common)
    if str(cfg.get("loop_gpu_placement", "auto") or "auto").lower() == "off":
        return Plan(note="Dory loop-aware GPU placement is disabled",
                    reason="Standard llama.cpp multi-GPU layer splitting is active", **common)
    help_text = mtp.server_help(exe)
    if "--override-tensor" not in help_text and "-ot" not in help_text:
        return Plan(note="Dory detected; this llama.cpp build cannot pin individual tensors",
                    reason="Using standard multi-GPU layer splitting", **common)
    try:
        devices = hw.list_devices(exe)
    except Exception:  # noqa: BLE001 - the ordinary backend remains usable
        devices = []
    if len(devices) < 2:
        return Plan(note="Dory detected; fewer than two llama.cpp GPU devices are available",
                    reason="Using normal automatic placement", **common)
    # Select the GPU with the most free memory; tie-break by total VRAM then ID.
    # This is not random and naturally accounts for mixed-size / mixed-load GPUs.
    devices = [d for d in devices if d.get("id") and int(d.get("free_mb", 0) or 0) > 0]
    if len(devices) < 2:
        return Plan(note="Dory detected; fewer than two usable GPU devices are available",
                    reason="Using normal automatic placement", **common)
    # Keep a 15% headroom margin for alignment, backend buffers and the runtime.
    # Do not pin if the complete recurrent block is larger than every GPU's
    # currently free memory; the standard layer split is safer in that case.
    required_mb = int(common.get("recurrent_mb") or 0)
    safe_required_mb = int(required_mb * 1.15 + 0.999)
    fitting = [d for d in devices if int(d.get("free_mb", 0) or 0) >= safe_required_mb]
    if not fitting:
        best = max(devices, key=lambda d: int(d.get("free_mb", 0) or 0))
        return Plan(note="Dory detected; the shared recurrent block does not fit on one GPU",
                    reason=(f"Needs about {safe_required_mb} MiB including headroom; the largest free GPU has "
                            f"{int(best.get('free_mb', 0))} MiB. Using standard multi-GPU layer splitting"),
                    **common)
    device = max(fitting, key=lambda d: (int(d.get("free_mb", 0)),
                                         int(d.get("total_mb", 0)), str(d.get("id"))))
    start, end = int(meta["recurrent_start"]), int(meta["recurrent_end"])
    # GGUF Dory tensors are named blk.<physical-layer>.*. Pin every tensor in
    # the one shared recurrent band; all loop passes reuse this same weight set.
    layer_ids = "|".join(str(i) for i in range(start, end + 1))
    tensor_regex = rf"blk\.({layer_ids})\..*={device['id']}"
    args = ["--override-tensor", tensor_regex]
    return Plan(args=args, note=f"Dory shared recurrent block pinned to {device['id']}",
                active=True, device=str(device["id"]), free_mb=int(device.get("free_mb", 0)),
                reason=(f"Physical recurrent layers {start}-{end} are shared across "
                        f"{meta['num_loops']} passes; all passes stay on this GPU. "
                        f"Estimated block size: {required_mb} MiB"),
                **common)
