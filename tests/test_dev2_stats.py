"""Dev 2: stats.py (peak tokens/s per model)."""
import json

import pytest


@pytest.fixture
def st(tmp_path, monkeypatch):
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    from minillama import stats
    monkeypatch.setattr(stats, "_data", None)
    return stats


T = lambda tps, n=100, ptps=500: {"predicted_per_second": tps, "predicted_n": n, "prompt_per_second": ptps, "prompt_n": 50}


def test_peak_and_last(st):
    assert st.record("m", T(40)) is True
    assert st.record("m", T(30)) is False
    assert st.record("m", T(55), engine="ik_llama") is True
    p = st.peak("m")
    assert p["gen_tps"] == 55 and p["last_tps"] == 55 and p["engine"] == "ik_llama" and p["runs"] == 3


def test_short_replies_ignored(st):
    assert st.record("m", T(999, n=3)) is False
    assert st.peak("m") is None


def test_ms_fallback_and_manual(st):
    st.record("m", {"predicted_n": 100, "predicted_ms": 2000})
    assert st.peak("m")["gen_tps"] == 50
    st.record("x", tokens=60, seconds=2)
    assert st.peak("x")["gen_tps"] == 30


def test_bad_values(st):
    assert st.record("m", {"predicted_per_second": "nan", "predicted_n": 100}) is False
    assert st.record("", T(10)) is False


def test_persisted_and_reset(st, monkeypatch):
    st.record("m", T(42))
    f = st.config.data_dir() / "stats.json"
    assert json.loads(f.read_text())["m"]["gen_tps"] == 42
    monkeypatch.setattr(st, "_data", None)
    assert st.peaks()["m"]["gen_tps"] == 42
    st.reset("m")
    assert st.peaks() == {}


def test_fmt(st):
    assert st.fmt(58.34) == "58.3 tok/s" and st.fmt(None) == "–"
