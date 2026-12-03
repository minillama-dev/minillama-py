"""Performance profiles, llama.cpp telemetry and reproducible local benchmarks.

The user's GGUF context is never altered here. Turbo uses llama.cpp's normal GPU
KV-cache offload; RAM-safe is the explicit no-KV-offload fallback. Optional flags
are emitted only when the installed llama-server advertises them in --help.
"""
from __future__ import annotations

import http.client
import json
import math
import re
import time
import threading
from pathlib import Path
from typing import Any

from . import config, hw

_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE_AT = 0.0
_GPU_CACHE: list[dict[str, Any]] = []
_GPU_CACHE_TTL = 15.0

PROFILES = {
    "turbo": {
        "label": "Turbo",
        "description": "GPU KV cache, Flash Attention, llama.cpp prompt-prefix caching and automatic device fitting.",
        "cache_type": "f16",
        "kv_offload": True,
    },
    "balanced": {
        "label": "Balanced",
        "description": "GPU KV cache with compact Q8 cache values for a lighter VRAM footprint.",
        "cache_type": "q8_0",
        "kv_offload": True,
    },
    "ram_safe": {
        "label": "RAM-safe",
        "description": "KV cache stays in host RAM. Use this when GPU memory is too tight.",
        "cache_type": "q4_0",
        "kv_offload": False,
    },
}


def selected_profile(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or config.load()
    name = str(cfg.get("performance_profile") or "turbo").lower()
    return name if name in PROFILES else "turbo"


def profile_args(cfg: dict[str, Any], help_text: str, profile: str | None = None) -> list[str]:
    """Build safe optional performance args supported by this llama-server build."""
    name = profile if profile in PROFILES else selected_profile(cfg)
    spec = PROFILES[name]
    args: list[str] = []

    def supports(flag: str) -> bool:
        # Match an actual option token, not a coincidental substring such as
        # ``-t`` inside ``--timeout``.
        return bool(re.search(r"(?<![A-Za-z0-9_-])" + re.escape(flag) +
                              r"(?=$|[ ,=\[\]\t])", help_text))

    # Explicitly request offload only if the option exists. The default is on in
    # current llama.cpp, so old releases retain their own default behavior.
    if spec["kv_offload"]:
        if supports("--kv-offload"):
            args.append("--kv-offload")
    else:
        # no-kv-offload was previously required by MiniLlama and remains a
        # supported compatibility flag across the retained engine versions.
        args.append("--no-kv-offload")

    # Ignore legacy saved defaults unless the user explicitly changed cache_type
    # through MiniLlama config. Older configs commonly contain q4_0 as an old
    # default; letting that leak into Turbo would silently blunt the new profile.
    custom_cache = bool(cfg.get("cache_type_custom"))
    cache = str(cfg.get("cache_type") if custom_cache else spec["cache_type"])
    if name == "ram_safe":
        cache = "q4_0"
    elif name == "balanced":
        cache = "q8_0"
    # These KV type flags are long-standing llama.cpp server options and were
    # already used by earlier MiniLlama releases.
    args += ["--cache-type-k", cache, "--cache-type-v", cache]

    # Perf counters are queried by MiniLlama's own local dashboard only.
    if supports("--metrics"):
        args.append("--metrics")
    if supports("--perf"):
        args.append("--perf")

    # Backend sampling keeps supported sampler work on the accelerator. It is
    # experimental in llama.cpp and remains opt-in because sampler coverage and
    # benefits depend on the selected backend/model.
    if bool(cfg.get("backend_sampling")) and supports("--backend-sampling"):
        args.append("--backend-sampling")

    # A modest priority boost can help when other desktop processes compete for
    # CPU time. Do not use realtime priority: it can make the rest of the system
    # unresponsive. Normal remains the default.
    priority = str(cfg.get("process_priority") or "normal").lower()
    if priority == "high":
        if supports("--prio"):
            args += ["--prio", "2"]
        if supports("--prio-batch"):
            args += ["--prio-batch", "1"]

    # Only opt into NUMA placement when explicitly requested. The best policy is
    # machine-specific and the upstream docs warn that it can affect page cache.
    numa = str(cfg.get("numa_mode") or "auto").lower()
    if numa in ("distribute", "isolate") and supports("--numa"):
        args += ["--numa", numa]

    # Keep prefix caching enabled for repeated chat turns. This is distinct from
    # cache-reuse shifting, which stays optional because its benefit is workload-specific.
    if supports("--cache-prompt"):
        args.append("--cache-prompt")

    # Prompt cache reuse is useful for repeated long system prompts/conversations.
    # Leave it off by default: it is workload dependent and never affects context.
    reuse = int(cfg.get("cache_reuse", 0) or 0)
    if reuse > 0:
        if not 32 <= reuse <= 4096:
            raise ValueError("cache_reuse must be 0 or between 32 and 4096")
        if supports("--cache-reuse"):
            args += ["--cache-reuse", str(reuse)]

    # Manual overrides are optional; omitted values leave llama.cpp's own tuning
    # intact. This avoids pretending one CPU-thread count is optimal everywhere.
    for key, flag, low, high in (
        ("threads", "-t", 1, 256),
        ("threads_batch", "-tb", 1, 256),
        ("batch_size", "-b", 32, 32768),
        ("ubatch_size", "-ub", 16, 8192),
    ):
        value = cfg.get(key)
        if value in (None, "", 0, "0"):
            continue
        n = int(value)
        if not low <= n <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
        if supports(flag):
            args += [flag, str(n)]
    return args


def _parse_prometheus(text: str) -> dict[str, float]:
    wanted = {
        "llamacpp:prompt_tokens_seconds": "prompt_tps",
        "llamacpp:predicted_tokens_seconds": "generation_tps",
        "llamacpp:requests_processing": "requests_processing",
        "llamacpp:requests_deferred": "requests_deferred",
        "llamacpp:spec_decode_num_draft_tokens_total": "spec_draft_tokens",
        "llamacpp:spec_decode_num_accepted_tokens_total": "spec_accepted_tokens",
    }
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.match(r"([^\s{]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)", line)
        if not match or match.group(1) not in wanted:
            continue
        try:
            value = float(match.group(2))
            if math.isfinite(value):
                out[wanted[match.group(1)]] = value
        except ValueError:
            continue
    return out


def _request(port: int, path: str, method: str = "GET", body: dict | None = None,
             timeout: float = 8.0) -> tuple[int, bytes, str]:
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    try:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        return response.status, raw, response.getheader("Content-Type", "")
    finally:
        conn.close()


def _gpu_telemetry() -> list[dict[str, Any]]:
    """Cache slow OS/hardware probes so frequent dashboard refreshes stay cheap."""
    global _GPU_CACHE_AT, _GPU_CACHE
    now = time.monotonic()
    with _GPU_CACHE_LOCK:
        if now - _GPU_CACHE_AT < _GPU_CACHE_TTL:
            return [dict(item) for item in _GPU_CACHE]
        detected = []
        try:
            for gpu in hw.detect_gpus():
                total = int(gpu.get("vram_mb") or 0)
                used = gpu.get("used_mb")
                free = gpu.get("free_mb")
                if used is None and free is not None:
                    used = max(0, total - int(free))
                detected.append({
                    "index": gpu.get("index"), "name": gpu.get("name") or "GPU",
                    "vendor": gpu.get("vendor"), "backend": gpu.get("backend"),
                    "total_mb": total, "used_mb": int(used) if used is not None else None,
                    "free_mb": int(free) if free is not None else None,
                })
        except Exception:  # noqa: BLE001 - hardware readings are best effort
            detected = []
        _GPU_CACHE = detected
        _GPU_CACHE_AT = now
        return [dict(item) for item in detected]


def telemetry(port: int | None = None) -> dict[str, Any]:
    """Return best-effort host + llama.cpp metrics, without failing the dashboard."""
    system = hw.system()
    host: dict[str, Any] = {
        "cpu_percent": None,
        "ram_total_mb": system.get("ram_mb", 0),
        "ram_used_mb": None,
        "ram_percent": None,
        "cpu_count": system.get("cpu_count", 1),
        "physical_cores": system.get("physical_cores"),
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        host.update(cpu_percent=psutil.cpu_percent(interval=None),
                    ram_total_mb=int(vm.total // 2**20),
                    ram_used_mb=int(vm.used // 2**20), ram_percent=float(vm.percent))
    except Exception:  # noqa: BLE001
        tot_mb = int(system.get("ram_mb") or 0)
        av_mb = int(system.get("ram_avail_mb") or 0)
        if tot_mb > 0 and 0 <= av_mb <= tot_mb:
            used_mb = max(0, tot_mb - av_mb)
            host.update(
                ram_total_mb=tot_mb,
                ram_used_mb=used_mb,
                ram_percent=round((used_mb / tot_mb) * 100.0, 1),
            )

    llama: dict[str, Any] = {}
    if port:
        try:
            status, raw, _ = _request(port, "/metrics", timeout=2.5)
            if status == 200:
                llama = _parse_prometheus(raw.decode("utf-8", "replace"))
        except (OSError, http.client.HTTPException, TimeoutError):
            pass
    gpus = _gpu_telemetry()
    gpu_sum = hw.summarize_gpus(
        [
            {
                "vram_mb": g.get("total_mb") or 0,
                "free_mb": g.get("free_mb"),
                "used_mb": g.get("used_mb"),
            }
            for g in gpus
        ]
    )
    cfg = config.load()
    tuning = {key: cfg.get(key) for key in
              ("threads", "threads_batch", "batch_size", "ubatch_size", "cache_reuse",
               "speculation_mode", "backend_sampling", "process_priority", "numa_mode")}
    return {"host": host, "llama": llama, "gpus": gpus, **gpu_sum, "tuning": tuning,
            "profile": selected_profile(cfg),
            "profiles": {k: {"label": v["label"], "description": v["description"]}
                         for k, v in PROFILES.items()}}


def _history_path() -> Path:
    return Path(config.data_dir()) / "performance_history.json"


def read_history() -> list[dict[str, Any]]:
    try:
        data = json.loads(_history_path().read_text("utf-8"))
        return data[-20:] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def write_history(result: dict[str, Any]) -> None:
    history = read_history()
    history.append(result)
    history = history[-20:]
    path = _history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(history, indent=2), "utf-8")
    tmp.replace(path)


def benchmark(port: int, model: str, profile: str, n_predict: int = 128,
              workload: str = "general") -> dict[str, Any]:
    """Run a local deterministic benchmark for a named workload.

    Separate workloads prevent n-gram-friendly repetitive output from becoming
    the only performance signal shown to users.
    """
    prompts = {
        "general": (
            "Write a clear, technically accurate explanation of how a modern "
            "operating system schedules processes, manages virtual memory, handles "
            "file I/O, and responds to hardware interrupts. Use connected prose, "
            "include practical examples, and avoid lists unless needed."
        ),
        "code": (
            "Write a complete Python implementation of a streaming JSON Lines "
            "reader. It should handle UTF-8, blank lines, malformed records with "
            "line numbers, and large files without loading the whole file into "
            "memory. Include type hints and a small usage example."
        ),
        "repetitive": (
            "Continue this sequence with as many comma-separated integers as "
            "possible. Do not add explanations or markdown. "
            "Sequence: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"
        ),
    }
    workload = str(workload or "general").lower()
    if workload not in prompts:
        raise ValueError("workload must be general, code or repetitive")
    prompt = prompts[workload]
    request = {
        "prompt": prompt,
        "n_predict": min(256, max(32, int(n_predict))),
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "timings_per_token": True,
        "stream": False,
    }
    start = time.perf_counter()
    status, raw, _ = _request(port, "/completion", "POST", request, timeout=900)
    elapsed = max(0.001, time.perf_counter() - start)
    try:
        data = json.loads(raw)
    except ValueError:
        data = {"error": raw.decode("utf-8", "replace")[:1000]}
    if status != 200:
        message = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else None
        raise RuntimeError(message or data.get("error") or f"benchmark request failed ({status})")
    timings = data.get("timings") or {}
    n = int(timings.get("predicted_n") or len(data.get("tokens") or []))
    pred_ms = float(timings.get("predicted_ms") or 0)
    prompt_n = int(timings.get("prompt_n") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0)
    generation_tps = timings.get("predicted_per_second")
    prompt_tps = timings.get("prompt_per_second")
    if generation_tps is None and pred_ms > 0:
        generation_tps = n * 1000.0 / pred_ms
    if prompt_tps is None and prompt_ms > 0:
        prompt_tps = prompt_n * 1000.0 / prompt_ms
    result = {
        "timestamp": time.time(), "model": model, "profile": profile, "workload": workload,
        "generation_tps": round(float(generation_tps), 2) if generation_tps is not None else None,
        "prompt_tps": round(float(prompt_tps), 2) if prompt_tps is not None else None,
        "generated_tokens": n, "prompt_tokens": prompt_n,
        "generation_ms": round(pred_ms, 2), "prompt_ms": round(prompt_ms, 2),
        "elapsed_seconds": round(elapsed, 3),
        "speculative": bool(data.get("timings", {}).get("draft_n", 0)),
    }
    write_history(result)
    return result
