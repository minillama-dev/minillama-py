"""Hardware detection for any OS: GPUs, VRAM, link speed, RAM and the best llama.cpp backend.

Everything here is read-only and best effort: a missing tool (nvidia-smi, rocm-smi,
system_profiler, ...) just means fewer details, never an exception.

Main entry points:
    system()          -> dict: os, arch, cpu_count, ram_mb
    detect_gpus()     -> list of GPU dicts (see _gpu())
    best_backend()    -> "cuda" | "rocm" | "vulkan" | "sycl" | "metal" | "cpu"
    cuda_max_version()-> (major, minor) the NVIDIA driver supports, or None
    list_devices(exe) -> llama.cpp's own view: [{"id": "CUDA0", "name", "total_mb", "free_mb"}]
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from typing import Any

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _run(cmd: list[str], timeout: float = 10) -> str:
    """Run a command and return stdout ('' on any failure)."""
    exe = shutil.which(cmd[0]) or (cmd[0] if os.path.isabs(cmd[0]) and os.path.exists(cmd[0]) else None)
    if not exe:
        return ""
    try:
        res = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout,
                             creationflags=_NO_WINDOW if os.name == "nt" else 0, errors="replace")
    except (OSError, subprocess.SubprocessError):
        return ""
    return (res.stdout or "") + ("" if res.returncode == 0 else "")


def os_name() -> str:
    """'windows', 'linux' or 'macos' (other platforms report sys.platform)."""
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        return "linux"
    return sys.platform


def arch() -> str:
    """'x64' or 'arm64' (llama.cpp's asset naming)."""
    raw = os.environ.get("PROCESSOR_ARCHITECTURE") if os.name == "nt" else ""
    if not raw:
        try:
            raw = platform.machine()
        except Exception:  # noqa: BLE001
            raw = "x64"
    m = raw.lower()
    if m in ("x86_64", "amd64", "x64"):
        return "x64"
    if m in ("arm64", "aarch64", "armv8", "armv8l"):
        return "arm64"
    return m


def _win32_mem_mb() -> tuple[int, int]:
    if os.name != "nt":
        return 0, 0
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys // 2**20), int(stat.ullAvailPhys // 2**20)
    except Exception:  # noqa: BLE001
        pass
    return 0, 0


def ram_mb() -> int:
    try:
        import psutil  # already an allowed dependency
        return int(psutil.virtual_memory().total // 2**20)
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        tot, _ = _win32_mem_mb()
        if tot > 0:
            return tot
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20)
        except (ValueError, OSError):
            pass
    return 0


def ram_avail_mb() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available // 2**20)
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        _, avail = _win32_mem_mb()
        if avail > 0:
            return avail
    return ram_mb()


def system() -> dict[str, Any]:
    logical = os.cpu_count() or 1
    physical = logical
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or logical
    except Exception:  # noqa: BLE001
        pass
    cpu_name = os.environ.get("PROCESSOR_IDENTIFIER") or ""
    if not cpu_name and os.name != "nt":
        try:
            cpu_name = platform.processor() or ""
        except Exception:  # noqa: BLE001
            cpu_name = ""
    if not cpu_name:
        cpu_name = arch()
    return {"os": os_name(), "arch": arch(), "cpu_count": logical,
            "physical_cores": physical, "ram_mb": ram_mb(), "ram_avail_mb": ram_avail_mb(),
            "cpu_name": cpu_name,
            "python": sys.version.split()[0]}


def _gpu(**kw) -> dict[str, Any]:
    g = {"index": 0, "vendor": "unknown", "name": "", "vram_mb": 0, "free_mb": None, "used_mb": None,
         "backend": "vulkan", "compute_cap": None, "driver": None, "pcie_gen": None, "pcie_width": None,
         "unified_memory": False}
    g.update(kw)
    return g


def link_score(g: dict[str, Any]) -> float:
    """Rough PCIe bandwidth in GB/s (gen x width); None-safe. Higher is better."""
    per_lane = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.97, 5: 3.94, 6: 7.56}
    gen, width = g.get("pcie_gen"), g.get("pcie_width")
    if not gen or not width:
        return 0.0
    return per_lane.get(int(gen), 1.0) * int(width)


# ------------------------------------------------------------------ NVIDIA
def _int(v: str):
    v = (v or "").strip()
    try:
        return int(float(v))
    except ValueError:
        return None


def _nvidia() -> list[dict[str, Any]]:
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,memory.used,compute_cap,"
                "driver_version,pcie.link.gen.max,pcie.link.width.current", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 9 or _int(p[0]) is None:
            continue
        gpus.append(_gpu(index=_int(p[0]), vendor="nvidia", name=p[1], vram_mb=_int(p[2]) or 0,
                         free_mb=_int(p[3]), used_mb=_int(p[4]), compute_cap=p[5] or None,
                         driver=p[6] or None, pcie_gen=_int(p[7]), pcie_width=_int(p[8]), backend="cuda"))
    return gpus


@lru_cache(maxsize=1)
def cuda_max_version() -> tuple[int, int] | None:
    """Highest CUDA version the installed NVIDIA driver supports (from nvidia-smi's header)."""
    m = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)\.(\d+)", _run(["nvidia-smi"]))
    return (int(m.group(1)), int(m.group(2))) if m else None


# ------------------------------------------------------------------ AMD (ROCm, Linux)
def _amd_rocm() -> list[dict[str, Any]]:
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--csv"])
    gpus: dict[int, dict] = {}
    lines = [l for l in out.splitlines() if l.strip()]
    if len(lines) < 2:
        return []
    head = [h.strip().lower() for h in lines[0].split(",")]
    for line in lines[1:]:
        p = [x.strip() for x in line.split(",")]
        row = dict(zip(head, p))
        m = re.search(r"(\d+)", row.get("device", ""))
        if not m:
            continue
        i = int(m.group(1))
        total = _int(row.get("vram total memory (b)", "")) or 0
        used = _int(row.get("vram total used memory (b)", "")) or 0
        name = row.get("card series") or row.get("card model") or "AMD GPU"
        gpus[i] = _gpu(index=i, vendor="amd", name=name, vram_mb=total // 2**20,
                       used_mb=used // 2**20, free_mb=(total - used) // 2**20, backend="rocm")
    return [gpus[k] for k in sorted(gpus)]


# ------------------------------------------------------------------ Windows (any vendor)
def _windows_video() -> list[dict[str, Any]]:
    """All display adapters via PowerShell/CIM. VRAM from the registry (AdapterRAM caps at 4 GB)."""
    ps = (r"$r=@{};Get-ItemProperty 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' "
          r"-ErrorAction SilentlyContinue|%{ if($_.'HardwareInformation.qwMemorySize'){$r[$_.DriverDesc]=$_.'HardwareInformation.qwMemorySize'} };"
          r"Get-CimInstance Win32_VideoController|%{ $m=$r[$_.Name]; if(-not $m){$m=$_.AdapterRAM}; \"$($_.Name)|$m|$($_.DriverVersion)\" }")
    out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=20)
    gpus = []
    for i, line in enumerate(l for l in out.splitlines() if "|" in l):
        name, mem, drv = (line.split("|") + ["", "", ""])[:3]
        low = name.lower()
        if any(s in low for s in ("microsoft basic", "remote", "virtual", "parsec", "meta")):
            continue
        vendor = ("nvidia" if "nvidia" in low else "amd" if ("amd" in low or "radeon" in low)
                  else "intel" if "intel" in low else "unknown")
        backend = {"nvidia": "cuda", "amd": "vulkan", "intel": "vulkan"}.get(vendor, "vulkan")
        gpus.append(_gpu(index=len(gpus), vendor=vendor, name=name.strip(),
                         vram_mb=(_int(mem) or 0) // 2**20, driver=drv.strip() or None, backend=backend))
    return gpus


# ------------------------------------------------------------------ Linux (any vendor, via lspci)
def _linux_lspci() -> list[dict[str, Any]]:
    out = _run(["lspci", "-mm"])
    gpus = []
    for line in out.splitlines():
        if not re.search(r'"(VGA compatible controller|3D controller|Display controller)"', line):
            continue
        low = line.lower()
        vendor = ("nvidia" if "nvidia" in low else "amd" if ("amd" in low or "ati" in low)
                  else "intel" if "intel" in low else "unknown")
        name = re.findall(r'"([^"]*)"', line)
        gpus.append(_gpu(index=len(gpus), vendor=vendor, name=" ".join(name[1:3]) if len(name) > 2 else line,
                         backend={"nvidia": "cuda", "amd": "rocm"}.get(vendor, "vulkan")))
    return gpus


# ------------------------------------------------------------------ macOS
def _apple() -> list[dict[str, Any]]:
    if os_name() != "macos":
        return []
    ram = ram_mb()
    if arch() == "arm64":
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or "Apple Silicon"
        # Metal can use about 2/3 of RAM on <=36 GB Macs, ~3/4 above that.
        usable = int(ram * (0.75 if ram > 36 * 1024 else 0.66))
        return [_gpu(index=0, vendor="apple", name=chip, vram_mb=usable, free_mb=usable,
                     backend="metal", unified_memory=True)]
    out = _run(["system_profiler", "SPDisplaysDataType"], timeout=20)
    gpus = []
    for m in re.finditer(r"Chipset Model:\s*(.+?)\n(?:.*\n)*?\s*VRAM.*?:\s*(\d+)\s*(GB|MB)", out):
        mb = int(m.group(2)) * (1024 if m.group(3) == "GB" else 1)
        gpus.append(_gpu(index=len(gpus), vendor="amd" if "amd" in m.group(1).lower() else "intel",
                         name=m.group(1).strip(), vram_mb=mb, backend="metal"))
    return gpus


_GPU_TTL = 5.0  # seconds; one model load asks several times, nvidia-smi + CIM take ~0.6 s each
_gpu_cache: tuple[float, list] | None = None


def detect_gpus(fresh: bool = False) -> list[dict[str, Any]]:
    """Every usable GPU, NVIDIA first (best detail), then others. Empty list = CPU only.

    Cached for a few seconds so one load doesn't re-run nvidia-smi/CIM each time;
    fresh=True forces a new read. Not cached under pytest (tests swap the probes)."""
    global _gpu_cache
    import copy
    import time
    if not fresh and _gpu_cache and not os.environ.get("PYTEST_CURRENT_TEST") \
            and time.monotonic() - _gpu_cache[0] < _GPU_TTL:
        return copy.deepcopy(_gpu_cache[1])
    gpus = _detect_gpus()
    _gpu_cache = (time.monotonic(), copy.deepcopy(gpus))
    return gpus


def _detect_gpus() -> list[dict[str, Any]]:
    osn = os_name()
    if osn == "macos":
        return _apple()
    gpus = _nvidia()
    have = {g["name"] for g in gpus}
    if osn == "linux":
        others = _amd_rocm() or [g for g in _linux_lspci() if g["vendor"] != "nvidia"]
    elif osn == "windows":
        others = [g for g in _windows_video() if g["vendor"] != "nvidia"]
    else:
        others = []
    if not gpus and osn == "linux":
        # NVIDIA card without a working driver/nvidia-smi still shows up in lspci.
        others = others + [g for g in _linux_lspci() if g["vendor"] == "nvidia"]
    for g in others:
        if g["name"] not in have:
            g["index"] = len(gpus)
            gpus.append(g)
    return gpus


def best_backend(gpus: list[dict[str, Any]] | None = None) -> str:
    """Pick the llama.cpp build flavour for this machine.

    NVIDIA with a working driver -> cuda; Apple -> metal; AMD on Linux with ROCm -> rocm;
    any other GPU (AMD/Intel on Windows, Intel on Linux, NVIDIA without driver) -> vulkan; none -> cpu.
    """
    gpus = detect_gpus() if gpus is None else gpus
    if not gpus:
        return "cpu"
    kinds = {g["backend"] for g in gpus}
    if os_name() == "macos":
        return "metal"
    if "cuda" in kinds and cuda_max_version() is not None:
        return "cuda"
    if "rocm" in kinds and os_name() == "linux" and shutil.which("rocm-smi"):
        return "rocm"
    return "vulkan"


_DEV_RE = re.compile(r"^\s*(\w+\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)", re.M)


def list_devices(exe) -> list[dict[str, Any]]:
    """Ask llama-server itself which devices it can use (`--list-devices`)."""
    out = _run([str(exe), "--list-devices"], timeout=30)
    return [{"id": m.group(1), "name": m.group(2), "total_mb": int(m.group(3)), "free_mb": int(m.group(4))}
            for m in _DEV_RE.finditer(out)]


def summarize_gpus(gpus: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Aggregate single- and multi-GPU VRAM totals and compute-capable GPU count."""
    gpus = detect_gpus() if gpus is None else list(gpus)
    discrete = [g for g in gpus if int(g.get("vram_mb") or 0) >= 1024]
    compute = discrete if discrete else [g for g in gpus if int(g.get("vram_mb") or 0) > 0]
    total_mb = sum(int(g.get("vram_mb") or 0) for g in compute)
    avail_mb = sum(
        int(g["free_mb"]) if g.get("free_mb") is not None else int(g.get("vram_mb") or 0)
        for g in compute
    )
    used_mb = sum(
        max(0, int(g.get("vram_mb") or 0) - (int(g["free_mb"]) if g.get("free_mb") is not None else int(g.get("vram_mb") or 0)))
        for g in compute
    )
    return {
        "gpu_count": len(compute),
        "multi_gpu": len(compute) > 1,
        "vram_total_mb": total_mb,
        "vram_free_mb": avail_mb,
        "vram_used_mb": used_mb,
    }


def summary(fresh: bool = False) -> dict[str, Any]:
    gpus = detect_gpus(fresh=fresh)
    sys_info = system()
    gpu_sum = summarize_gpus(gpus)
    return {
        **sys_info,
        "ram_total_mb": sys_info.get("ram_mb", 0),
        "gpus": gpus,
        **gpu_sum,
        "backend": best_backend(gpus),
        "recommended_backend": best_backend(gpus),
        "cuda_max": cuda_max_version(),
    }


if __name__ == "__main__":  # python -m minillama.hw
    import json
    print(json.dumps(summary(), indent=2))
