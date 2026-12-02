from __future__ import annotations

from minillama import mtp


class Model:
    name = "target"
    path = "target.gguf"
    size = 10_000
    has_mtp = False


def test_auto_prefers_native_mtp_when_target_contains_heads(monkeypatch):
    model = Model()
    model.has_mtp = True
    monkeypatch.setattr(mtp, "server_help", lambda _exe: "--spec-type none,draft-mtp,ngram-mod")
    plan = mtp.plan("llama-server", model, "auto")
    assert plan.kind == "mtp"
    assert plan.args == ["--spec-type", "draft-mtp"]


def test_auto_uses_ngram_mod_when_no_mtp_or_compatible_draft(monkeypatch):
    monkeypatch.setattr(mtp, "server_help", lambda _exe: "--spec-type none,ngram-mod --spec-ngram-mod-n-match N --spec-ngram-mod-n-min N --spec-ngram-mod-n-max N")
    monkeypatch.setattr(mtp, "find_draft", lambda _info: None)
    plan = mtp.plan("llama-server", Model(), "auto")
    assert plan.kind == "ngram-mod"
    assert plan.args[:2] == ["--spec-type", "ngram-mod"]
    assert plan.args[plan.args.index("--spec-ngram-mod-n-max") + 1] == "64"


def test_manual_ngram_modes_and_off(monkeypatch):
    monkeypatch.setattr(mtp, "server_help", lambda _exe: "--spec-type ngram-cache ngram-simple --spec-ngram-simple-size-n N --spec-ngram-simple-size-m M")
    cache = mtp.plan("llama-server", Model(), "ngram-cache")
    simple = mtp.plan("llama-server", Model(), "ngram-simple")
    off = mtp.plan("llama-server", Model(), "off")
    assert cache.args == ["--spec-type", "ngram-cache"]
    assert simple.args == ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "48"]
    assert off.args == []


def test_manual_mode_degrades_cleanly_when_engine_does_not_support_it(monkeypatch):
    monkeypatch.setattr(mtp, "server_help", lambda _exe: "--threads N")
    plan = mtp.plan("old-llama-server", Model(), "ngram-mod")
    assert not plan.args
    assert "not supported" in plan.note


def test_per_model_legacy_mtp_switch_maps_on_to_auto(monkeypatch):
    monkeypatch.setattr(mtp.config, "load", lambda: {"mtp_models": {"target": "on"}, "speculation_mode": "off"})
    assert mtp.mode_for("target") == "auto"
    assert mtp.mode_for("another") == "off"
