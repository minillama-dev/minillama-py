"""Dev 3: boot progress, notifications, toasts/boot_splash config and the
/minillama/boot, /minillama/stats and /minillama/notices endpoints."""
import pytest

from ml_helpers import iso  # noqa: F401
from minillama import boot, config, server, stats
from test_server import CTL, req, srv  # noqa: F401  (fixture reuse)


@pytest.fixture(autouse=True)
def fresh_boot(monkeypatch):
    monkeypatch.setattr(boot, "_BOOT", {"percent": 0, "step": "Starting…", "ready": False})
    monkeypatch.setattr(boot, "_NOTICES", [])
    monkeypatch.setattr(boot, "_NOTIFIER", None)
    yield


# ------------------------------------------------------------ boot progress
def test_set_boot_clamps_and_marks_ready_at_100():
    boot.set_boot(-5, "a")
    assert boot.snapshot() == {"percent": 0, "step": "a", "ready": False}
    boot.set_boot(250, "b")
    assert boot.snapshot() == {"percent": 100, "step": "b", "ready": True}


def test_ready_flag_forces_100_percent():
    boot.set_boot(40, "Ready", ready=True)
    assert boot.snapshot()["percent"] == 100 and boot.is_ready()


def test_snapshot_is_a_copy():
    s = boot.snapshot()
    s["percent"] = 99
    assert boot.snapshot()["percent"] == 0


def test_emoji_bar_and_progress_text():
    assert boot.bar(0) == "⬜" * 10
    assert boot.bar(100) == "🟩" * 10
    assert boot.bar(70) == "🟩" * 7 + "⬜" * 3
    assert boot.bar(150) == "🟩" * 10 and boot.bar(-1) == "⬜" * 10
    assert boot.progress_text(70, "Reading models") == "🟩" * 7 + "⬜" * 3 + " 70% Reading models"


def test_splash_never_opens_under_pytest(iso):
    config.update(boot_splash=True)
    assert boot.splash_enabled() is False
    boot.show_splash_until_ready(timeout=0.1)   # must return at once, no window


# ------------------------------------------------------------ notices/toasts
def test_notice_log_skips_blank_truncates_and_caps():
    boot.append_notice("   ")
    assert boot.notices() == []
    boot.append_notice("x" * 1000, "warn")
    n = boot.notices()[0]
    assert len(n["text"]) == 400 and n["level"] == "warn" and n["t"] > 0
    for i in range(60):
        boot.append_notice(f"n{i}")
    assert len(boot.notices(limit=100)) == boot._MAX_NOTICES
    assert boot.notices(limit=100)[-1]["text"] == "n59"
    assert len(boot.notices()) == 20


def test_announce_toasts_when_enabled(iso):
    got = []
    boot.set_notifier(got.append)
    boot.announce("Model loaded", "ok")
    assert got == ["Model loaded"]
    assert boot.notices()[-1]["text"] == "Model loaded"


def test_toasts_off_mutes_tray_but_keeps_log(iso):
    got = []
    boot.set_notifier(got.append)
    config.update(toasts=False)
    assert boot.toasts_enabled() is False
    boot.announce("Load failed")
    assert got == [] and boot.notices()[-1]["text"] == "Load failed"
    config.update(toasts=True)
    boot.announce("Ready")
    assert got == ["Ready"]


def test_broken_notifier_does_not_raise(iso):
    def boom(_):
        raise RuntimeError("tray gone")
    boot.set_notifier(boom)
    boot.announce("still fine")
    assert boot.notices()[-1]["text"] == "still fine"


# ------------------------------------------------------------ endpoints
@pytest.mark.parametrize("path", ["/minillama/boot", "/minillama/stats", "/minillama/notices"])
def test_new_endpoints_need_control_header(srv, path):
    _, port, _ = srv
    st, _ = req(port, "GET", path)
    assert st == 403


def test_boot_endpoint_reports_progress(srv):
    _, port, _ = srv
    boot.set_boot(48, "Detecting GPUs")
    st, b = req(port, "GET", "/minillama/boot", headers=CTL)
    assert st == 200 and b == {"percent": 48, "step": "Detecting GPUs", "ready": False}


def test_notices_endpoint_includes_manager_messages(srv):
    mgr, port, _ = srv
    mgr._say("Engine installed")
    st, b = req(port, "GET", "/minillama/notices", headers=CTL)
    assert st == 200 and [n["text"] for n in b["notices"]][-1] == "Engine installed"


def test_stats_endpoint_shows_peaks(srv):
    _, port, _ = srv
    stats.reset()
    assert stats.record("m", {"predicted_n": 100, "predicted_per_second": 42.5}) is True
    st, b = req(port, "GET", "/minillama/stats?model=m", headers=CTL)
    assert st == 200
    assert b["current"]["gen_tps"] == pytest.approx(42.5)
    assert "m" in b["peaks"]
    st, b = req(port, "GET", "/minillama/stats", headers=CTL)   # no model loaded
    assert st == 200 and b["current"] is None and "m" in b["peaks"]


def test_new_peak_is_announced(srv):
    mgr, port, _ = srv
    stats.reset()
    got = []
    boot.set_notifier(got.append)
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    server._record_reply_stats(mgr, {"predicted_n": 64, "predicted_per_second": 30.0})
    server._record_reply_stats(mgr, {"predicted_n": 64, "predicted_per_second": 20.0})   # not a record
    texts = [n["text"] for n in boot.notices()]
    assert sum("New record for m" in t for t in texts) == 1
    assert len(got) == 1 and "New record for m" in got[0]