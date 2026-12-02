"""The legacy layout module is intentionally a no-op compatibility shim."""
from minillama import layout


def test_planner_delegates_gpu_and_cpu_placement_to_llama_cpp():
    plan = layout.plan({"n_layer": 32, "size": 99_000_000_000}, [{"index": 0, "free_mb": 100}])
    assert plan.mode == "fit"
    assert plan.args == []
    assert plan.placement == {}
    assert "automatic" in plan.reason


def test_planner_is_consistent_without_gpu_inventory():
    model = {"n_layer": 24, "size": 12_000}
    assert layout.plan(model, []).mode == layout.plan(model, [{"index": 0}]).mode == "fit"
