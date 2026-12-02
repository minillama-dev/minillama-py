"""Dev 2: hw.detect_gpus short cache."""
from minillama import hw


def test_detect_gpus_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(hw, "_detect_gpus", lambda: calls.append(1) or [{"name": "g", "vram_mb": 1}])
    monkeypatch.setattr(hw, "_gpu_cache", None)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    a = hw.detect_gpus()
    a[0]["name"] = "changed"  # callers can't corrupt the cache
    assert hw.detect_gpus()[0]["name"] == "g" and len(calls) == 1
    hw.detect_gpus(fresh=True)
    assert len(calls) == 2
    monkeypatch.setattr(hw, "_gpu_cache", (hw._gpu_cache[0] - 60, hw._gpu_cache[1]))
    hw.detect_gpus()
    assert len(calls) == 3
