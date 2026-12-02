from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from minillama import config, performance, server


def test_autotune_benchmarks_candidates_and_keeps_original_context(monkeypatch):
    cfg = {"performance_profile": "balanced", "speculation_mode": "auto"}
    monkeypatch.setattr(server.config, "load", lambda: dict(cfg))
    monkeypatch.setattr(server.config, "update", lambda **changes: cfg.update(changes) or cfg)

    info = SimpleNamespace(name="target")

    class FakeManager:
        def __init__(self):
            self.info = info
            self.ctx = 65537
            self.port = 12345
            self.performance_profile = "balanced"
            self.plan = SimpleNamespace(note="initial")
            self.running = True
            self.done = threading.Event()
            self.contexts = []

        def _alive(self):
            return self.running

        def _begin(self, state):
            self.state = state

        def _end(self):
            self.done.set()

        def _stop_proc(self):
            self.running = False
            self.info = None

        def _start(self, model, ctx):
            assert model is info
            assert ctx == 65537
            self.contexts.append(ctx)
            self.info = model
            self.ctx = ctx
            self.running = True
            self.performance_profile = cfg["performance_profile"]
            self.plan = SimpleNamespace(note=cfg["speculation_mode"])

    manager = FakeManager()
    measured = []

    def fake_benchmark(port, model_name, profile, tokens, workload):
        measured.append((profile, cfg["speculation_mode"], workload))
        scores = {
            ("turbo", "auto", "general"): 80,
            ("turbo", "auto", "code"): 100,
            ("turbo", "off", "general"): 120,
            ("turbo", "off", "code"): 80,
            ("turbo", "ngram-cache", "general"): 115,
            ("turbo", "ngram-cache", "code"): 95,
            ("balanced", "auto", "general"): 90,
            ("balanced", "auto", "code"): 90,
        }
        return {"generation_tps": scores[(profile, cfg["speculation_mode"], workload)]}

    monkeypatch.setattr(server.performance, "benchmark", fake_benchmark)
    monkeypatch.setattr(server, "_AUTOTUNE_THREAD", None)
    monkeypatch.setattr(server, "_AUTOTUNE_STATUS", {
        "state": "idle", "current": 0, "total": 4, "message": "Not run yet",
        "results": [], "winner": None, "error": None,
    })

    started = server._start_autotune(manager)
    assert started["state"] == "starting"
    assert manager.done.wait(5), "autotune worker did not finish"
    status = server._autotune_status()

    assert status["state"] == "complete"
    assert status["winner"]["speculation_mode"] == "ngram-cache"
    assert cfg == {"performance_profile": "turbo", "speculation_mode": "ngram-cache"}
    assert len(measured) == 8
    assert len(manager.contexts) == 5  # four test reloads plus restore of the winner
    assert set(manager.contexts) == {65537}
    assert manager.running is True


def test_performance_control_saves_advanced_acceleration_settings(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config, "config_path", lambda: path)
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path / "data")
    config.save(config.default_config())

    manager = SimpleNamespace(
        performance_profile="turbo",
        _alive=lambda: False,
        ps=lambda: {"running": False, "state": "idle"},
    )
    response = {}
    handler = SimpleNamespace(
        mgr=manager,
        _send=lambda code, obj: response.update(code=code, data=obj),
    )
    server.Handler._control(handler, "/minillama/performance", {
        "profile": "turbo", "speculation_mode": "ngram-mod",
        "backend_sampling": True, "process_priority": "high", "numa_mode": "distribute",
    })
    saved = config.load()
    assert saved["speculation_mode"] == "ngram-mod"
    assert saved["backend_sampling"] is True
    assert saved["process_priority"] == "high"
    assert saved["numa_mode"] == "distribute"
    assert response["code"] == 200


def test_performance_control_rejects_invalid_speculation_mode(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config, "config_path", lambda: path)
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path / "data")
    config.save(config.default_config())
    handler = SimpleNamespace(mgr=SimpleNamespace(), _send=lambda *_: None)
    with pytest.raises(ValueError, match="speculation_mode"):
        server.Handler._control(handler, "/minillama/performance", {
            "profile": "turbo", "speculation_mode": "download-free-energy"
        })
