from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from minillama import loopgpu, models, server


def _dory_info(recurrent_mb: int = 900):
    return SimpleNamespace(
        arch="dory",
        extra={
            "loop": {
                "kind": "dory",
                "shared_weights": True,
                "layout_valid": True,
                "input_layers": 2,
                "recurrent_layers": 3,
                "output_layers": 2,
                "physical_layers": 7,
                "num_loops": 2,
                "recurrent_bytes": recurrent_mb * 1024 * 1024,
            }
        },
    )


def test_detects_dory_physical_shared_block_and_loop_count():
    meta = loopgpu.metadata_for(_dory_info())
    assert meta["valid"] is True
    assert meta["shared_weights"] is True
    assert meta["num_loops"] == 2
    assert (meta["recurrent_start"], meta["recurrent_end"]) == (2, 4)


def test_pins_entire_shared_recurrent_block_to_gpu_with_most_free_vram(monkeypatch):
    monkeypatch.setattr(loopgpu.mtp, "server_help", lambda _exe: "--override-tensor PATTERN=BUFFER")
    monkeypatch.setattr(loopgpu.hw, "list_devices", lambda _exe: [
        {"id": "CUDA0", "name": "GPU A", "total_mb": 8192, "free_mb": 4096},
        {"id": "CUDA1", "name": "GPU B", "total_mb": 16384, "free_mb": 12288},
    ])

    plan = loopgpu.plan("llama-server", _dory_info(), {"loop_gpu_placement": "auto"})

    assert plan.active is True
    assert plan.device == "CUDA1"
    assert plan.loops == 2
    assert plan.recurrent_layers == 3
    assert plan.recurrent_mb == 900
    assert plan.args == ["--override-tensor", r"blk\.(2|3|4)\..*=CUDA1"]
    assert "all passes stay on this GPU" in plan.reason


def test_skips_pin_if_no_gpu_can_fit_whole_recurrent_block(monkeypatch):
    monkeypatch.setattr(loopgpu.mtp, "server_help", lambda _exe: "--override-tensor PATTERN=BUFFER")
    monkeypatch.setattr(loopgpu.hw, "list_devices", lambda _exe: [
        {"id": "CUDA0", "total_mb": 8192, "free_mb": 1000},
        {"id": "CUDA1", "total_mb": 8192, "free_mb": 800},
    ])
    plan = loopgpu.plan("llama-server", _dory_info(1200), {"loop_gpu_placement": "auto"})
    assert not plan.active
    assert not plan.args
    assert "does not fit on one GPU" in plan.note
    assert "standard multi-GPU layer splitting" in plan.reason


def test_skips_pin_when_metadata_is_inconsistent(monkeypatch):
    info = _dory_info()
    info.extra["loop"]["output_layers"] = 99
    monkeypatch.setattr(loopgpu.mtp, "server_help", lambda _exe: "--override-tensor")
    monkeypatch.setattr(loopgpu.hw, "list_devices", lambda _exe: [
        {"id": "CUDA0", "free_mb": 8192}, {"id": "CUDA1", "free_mb": 8192},
    ])
    plan = loopgpu.plan("llama-server", info, {})
    assert not plan.active and not plan.args
    assert "incomplete or inconsistent" in plan.note


def test_off_switch_never_queries_or_pins_devices(monkeypatch):
    monkeypatch.setattr(loopgpu.mtp, "server_help", lambda _exe: "--override-tensor")
    monkeypatch.setattr(loopgpu.hw, "list_devices", lambda _exe: (_ for _ in ()).throw(AssertionError("must not probe")))
    plan = loopgpu.plan("llama-server", _dory_info(), {"loop_gpu_placement": "off"})
    assert not plan.active and not plan.args
    assert "disabled" in plan.note


def test_model_reader_extracts_dory_metadata_and_recurrent_tensor_bytes(tmp_path, monkeypatch):
    model_path = tmp_path / "dory.gguf"
    model_path.write_bytes(b"GGUF" + b"test")
    monkeypatch.setattr(models.config, "data_dir", lambda: tmp_path)

    def fake_read_fields(_path, keys=None, prefixes=None):
        if keys:
            return {
                "general.architecture": "dory",
                "__block_tensor_bytes__": {"0": 10, "1": 20, "2": 100, "3": 200, "4": 300, "5": 20, "6": 10},
            }
        return {
            "dory.block_count": 7,
            "dory.context_length": 32768,
            "dory.input_layer_count": 2,
            "dory.recurrent_layer_count": 3,
            "dory.output_layer_count": 2,
            "dory.num_loops": 2,
            "dory.recurrent_kv_cache_mode": "per_loop",
        }

    monkeypatch.setattr(models, "read_fields", fake_read_fields)
    meta = models.read_meta(model_path)
    loop = meta["extra"]["loop"]
    assert meta["arch"] == "dory"
    assert loop["kind"] == "dory"
    assert loop["shared_weights"] is True
    assert loop["layout_valid"] is True
    assert loop["num_loops"] == 2
    assert loop["kv_cache_mode"] == "per_loop"
    assert loop["recurrent_bytes"] == 600


def test_server_args_accept_internal_loop_tensor_override_without_changing_context(monkeypatch, tmp_path):
    monkeypatch.setattr(server.mtp, "server_help", lambda _exe: "--override-tensor PATTERN=BUFFER -fa")
    info = SimpleNamespace(path=str(tmp_path / "model.gguf"), name="dory", mmproj=None, arch="dory")
    args = server.build_args(
        "llama-server", info, 32768,
        {"internal_port": 12345, "parallel": 1, "fa": True, "webui": True},
        layout=["--override-tensor", r"blk\.(2|3|4)\..*=CUDA1"],
        profile="turbo",
    )
    assert args[args.index("-c") + 1] == "32768"
    assert args[args.index("--override-tensor") + 1] == r"blk\.(2|3|4)\..*=CUDA1"


def test_manager_falls_back_from_failed_pin_to_standard_split_without_false_success(monkeypatch, tmp_path):
    seen = []

    class FakeProc:
        serial = 0

        def __init__(self, args, port, log_path, track=False):
            self.args = args
            self.port = port
            self.serial = FakeProc.serial
            FakeProc.serial += 1
            self.proc = SimpleNamespace(pid=1000 + self.serial)
            self.stopped = False
            seen.append(self)

        def start(self):
            if "--override-tensor" in self.args:
                raise server.LoadError("failed to apply recurrent tensor override")

        def wait_ready(self):
            return None

        def stop(self):
            self.stopped = True

        def log_text(self):
            return "n_ctx = 32768"

        def alive(self):
            return not self.stopped

    info = SimpleNamespace(name="dory", path=str(tmp_path / "dory.gguf"), size=1,
                            arch="dory", max_ctx=32768, mmproj=None, is_moe=False)
    monkeypatch.setattr(server, "_engine_exe", lambda: "llama-server")
    monkeypatch.setattr(server, "_cfg", lambda: {"logs": "off", "internal_port": 12345,
                                                  "parallel": 1, "fa": True, "webui": True,
                                                  "performance_profile": "turbo"})
    monkeypatch.setattr(server, "initial_ctx", lambda _info, _cfg: 32768)
    monkeypatch.setattr(server, "internal_port", lambda _cfg=None: 12345)
    monkeypatch.setattr(server, "port_open", lambda *_a, **_k: False)
    monkeypatch.setattr(server, "mtp", SimpleNamespace(
        Plan=server.mtp.Plan,
        plan=lambda *_a, **_k: server.mtp.Plan(note="plain"),
        server_help=lambda _exe: "--override-tensor PATTERN=BUFFER",
    ))
    monkeypatch.setattr(server, "loopgpu", SimpleNamespace(
        Plan=loopgpu.Plan,
        plan=lambda *_a, **_k: loopgpu.Plan(args=["--override-tensor", r"blk\.(2|3|4)\..*=CUDA1"],
                                             note="pinned", active=True, architecture="dory", loops=2,
                                             recurrent_layers=3, recurrent_mb=900, device="CUDA1"),
    ))
    monkeypatch.setattr(server, "LlamaProc", FakeProc)

    manager = server.Manager()
    manager._start(info, None)

    assert len(seen) == 2
    assert "--override-tensor" in seen[0].args
    assert "--override-tensor" not in seen[1].args
    assert seen[0].stopped is True
    assert manager.lp is seen[1]
    assert manager.ctx == 32768
    assert manager.loop_plan.active is False
    assert "pin attempt failed" in manager.loop_plan.note


def test_split_dory_gguf_estimates_recurrent_tensor_bytes_across_all_shards(tmp_path, monkeypatch):
    first = tmp_path / "dory-00001-of-00002.gguf"
    second = tmp_path / "dory-00002-of-00002.gguf"
    first.write_bytes(b"GGUFfirst")
    second.write_bytes(b"GGUFsecond")
    monkeypatch.setattr(models.config, "data_dir", lambda: tmp_path)

    def fake_read_fields(path, keys=None, prefixes=None):
        path = Path(path)
        if keys:
            return {"general.architecture": "dory",
                    "__block_tensor_bytes__": {"2": 100, "3": 50}}
        if prefixes:
            return {
                "dory.block_count": 7,
                "dory.context_length": 32768,
                "dory.input_layer_count": 2,
                "dory.recurrent_layer_count": 3,
                "dory.output_layer_count": 2,
                "dory.num_loops": 2,
                "__block_tensor_bytes__": {"2": 100, "3": 50},
            }
        assert path == second
        return {"__block_tensor_bytes__": {"2": 25, "3": 150, "4": 300}}

    monkeypatch.setattr(models, "read_fields", fake_read_fields)
    meta = models.read_meta(first)
    assert meta["extra"]["loop"]["recurrent_bytes"] == 625
