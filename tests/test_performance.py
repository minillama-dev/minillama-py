from __future__ import annotations

import json

from minillama import performance


def test_profiles_select_correct_kv_cache_and_memory_placement():
    help_text = "-kvo, --kv-offload -nkvo, --no-kv-offload -ctk, --cache-type-k -ctv, --cache-type-v --metrics --perf --cache-prompt"
    turbo = performance.profile_args({"cache_type": "q4_0"}, help_text, "turbo")
    balanced = performance.profile_args({}, help_text, "balanced")
    ram_safe = performance.profile_args({}, help_text, "ram_safe")

    assert turbo[turbo.index("--cache-type-k") + 1] == "f16"
    assert "--kv-offload" in turbo
    assert "--no-kv-offload" not in turbo
    assert "--metrics" in turbo and "--perf" in turbo
    assert "--cache-prompt" in turbo

    assert balanced[balanced.index("--cache-type-k") + 1] == "q8_0"
    assert "--kv-offload" in balanced

    assert ram_safe[ram_safe.index("--cache-type-k") + 1] == "q4_0"
    assert "--no-kv-offload" in ram_safe


def test_explicit_custom_cache_and_optional_tuning_flags():
    help_text = "-t, --threads -tb, --threads-batch -b, --batch-size -ub, --ubatch-size --cache-reuse"
    cfg = {
        "cache_type": "q5_0", "cache_type_custom": True,
        "threads": 12, "threads_batch": 8, "batch_size": 2048,
        "ubatch_size": 512, "cache_reuse": 128,
    }
    args = performance.profile_args(cfg, help_text, "turbo")
    assert args[args.index("--cache-type-k") + 1] == "q5_0"
    for flag, value in (("-t", "12"), ("-tb", "8"), ("-b", "2048"), ("-ub", "512"), ("--cache-reuse", "128")):
        assert args[args.index(flag) + 1] == value


def test_backend_sampling_priority_and_numa_are_opt_in_and_capability_checked():
    cfg = {"backend_sampling": True, "process_priority": "high", "numa_mode": "distribute"}
    help_text = "--backend-sampling --prio N --prio-batch N --numa TYPE"
    args = performance.profile_args(cfg, help_text, "turbo")
    assert "--backend-sampling" in args
    assert args[args.index("--prio") + 1] == "2"
    assert args[args.index("--prio-batch") + 1] == "1"
    assert args[args.index("--numa") + 1] == "distribute"

    old_build = performance.profile_args(cfg, "--timeout N", "turbo")
    assert "--backend-sampling" not in old_build
    assert "--prio" not in old_build
    assert "--numa" not in old_build


def test_optional_flag_detection_does_not_match_substrings():
    # The -t alias must not be inferred from the unrelated --timeout option.
    args = performance.profile_args({"threads": 8}, "--timeout N --metrics", "turbo")
    assert "-t" not in args
    assert "--metrics" in args


def test_out_of_range_manual_tuning_is_rejected():
    try:
        performance.profile_args({"threads": 257}, "-t, --threads", "turbo")
    except ValueError as exc:
        assert "threads must be between 1 and 256" in str(exc)
    else:
        raise AssertionError("invalid thread count should be rejected")


def test_prometheus_metric_parser_reads_throughput_and_spec_decode():
    data = """# HELP llamacpp:prompt_tokens_seconds Prompt throughput
llamacpp:prompt_tokens_seconds 123.5
llamacpp:predicted_tokens_seconds{model=\"m\"} 47.25
llamacpp:spec_decode_num_draft_tokens_total 100
llamacpp:spec_decode_num_accepted_tokens_total 72
"""
    assert performance._parse_prometheus(data) == {
        "prompt_tps": 123.5,
        "generation_tps": 47.25,
        "spec_draft_tokens": 100.0,
        "spec_accepted_tokens": 72.0,
    }


def test_benchmark_persists_measured_tokens_per_second(tmp_path, monkeypatch):
    monkeypatch.setattr(performance.config, "data_dir", lambda: tmp_path)
    captured = {}

    def fake_request(port, path, method, body, timeout):
        captured.update(port=port, path=path, method=method, body=body, timeout=timeout)
        payload = {
            "timings": {
                "prompt_n": 80, "prompt_ms": 200, "prompt_per_second": 400.0,
                "predicted_n": 128, "predicted_ms": 1000, "predicted_per_second": 128.0,
            }
        }
        return 200, json.dumps(payload).encode(), "application/json"

    monkeypatch.setattr(performance, "_request", fake_request)
    result = performance.benchmark(12345, "test-model", "turbo", 128, "code")
    assert captured["path"] == "/completion"
    assert captured["method"] == "POST"
    assert captured["body"]["n_predict"] == 128
    assert captured["body"]["temperature"] == 0
    assert captured["body"]["timings_per_token"] is True
    assert "JSON Lines" in captured["body"]["prompt"]
    assert result["generation_tps"] == 128.0
    assert result["prompt_tps"] == 400.0
    history = json.loads((tmp_path / "performance_history.json").read_text("utf-8"))
    assert history[-1]["model"] == "test-model"
    assert history[-1]["profile"] == "turbo"
    assert history[-1]["workload"] == "code"


def test_benchmark_rejects_unknown_workload_before_network_call(monkeypatch):
    monkeypatch.setattr(performance, "_request", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    try:
        performance.benchmark(12345, "model", "turbo", workload="mystery")
    except ValueError as exc:
        assert "workload must be" in str(exc)
    else:
        raise AssertionError("unknown benchmark workload should be rejected")


def test_workload_prompts_are_distinct_and_repetitive_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(performance.config, "data_dir", lambda: tmp_path)
    prompts = []

    def fake_request(port, path, method, body, timeout):
        prompts.append(body["prompt"])
        payload = {"timings": {"prompt_n": 10, "prompt_ms": 20, "predicted_n": 32,
                               "predicted_ms": 100, "predicted_per_second": 320.0}}
        return 200, json.dumps(payload).encode(), "application/json"

    monkeypatch.setattr(performance, "_request", fake_request)
    for workload in ("general", "code", "repetitive"):
        performance.benchmark(1, "model", "turbo", 32, workload)
    assert len(set(prompts)) == 3
    assert "operating system" in prompts[0]
    assert "JSON Lines" in prompts[1]
    assert "comma-separated integers" in prompts[2]
