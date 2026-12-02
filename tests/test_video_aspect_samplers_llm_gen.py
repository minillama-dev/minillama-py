"""Tests for custom video aspect sizing (max 780p), full image samplers/schedulers, and consented LLM batch generation."""
from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import pytest
import requests
from PIL import Image

from minillama import comfy, media, prompts, server


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "minillama_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr("minillama.config.data_dir", lambda: data_dir)
    out_dir = data_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(comfy, "output_dir", lambda: out_dir)
    monkeypatch.setattr(comfy, "home", lambda: tmp_path / "no_comfy")
    monkeypatch.setattr(comfy, "running", lambda: False)
    with media._JOB_LOCK:
        media._JOBS.clear()
        media._BATCHES.clear()
    return tmp_path, data_dir, out_dir


def _fake_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bio = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 40, 90)).save(bio, format="PNG")
    path.write_bytes(bio.getvalue())
    return path


def test_video_any_aspect_and_780p_cap(monkeypatch):
    # Default 720p Wan 5B stays 1280x704
    assert comfy.size_for("wan5b", "auto") == (1280, 704)

    # Arbitrary aspect ratios supported and snapped to 32px, with short side <= 768 (max 780p)
    for asp in ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "5:4", "18:9", "2.39:1"):
        w, h = comfy.size_for("wan5b", asp)
        assert w % 32 == 0 and h % 32 == 0
        assert min(w, h) <= 780
        assert max(w, h) <= 1376

    # Square video aspect cannot exceed 768x768
    sw, sh = comfy.size_for("wan5b", "1:1")
    assert sw == sh == 768

    # Direct clamp on oversized custom pixel dimensions
    assert comfy.clamp_video_size(1920, 1080) == (1376, 768)
    assert comfy.clamp_video_size(1080, 1920) == (768, 1376)
    assert comfy.clamp_video_size(1200, 1200) == (768, 768)

    # Workflow applies clamp + custom aspect without overriding with 1280x704
    monkeypatch.setattr(comfy, "_pick", lambda folder, *needles, **kw: "dummy.safetensors")
    video_model = {"name": "wan2.2", "file": "wan2.2.safetensors", "dir": "diffusion_models", "path": "w", "family": "wan5b", "kind": "video", "gb": 9.0}
    wf_custom = comfy.build_workflow(video_model, "waves", aspect="5:4", width=2000, height=1600, seed=1)
    lat = next(n for n in wf_custom.values() if n["class_type"] == "Wan22ImageToVideoLatent")
    assert min(lat["inputs"]["width"], lat["inputs"]["height"]) <= 780
    assert lat["inputs"]["width"] > lat["inputs"]["height"]


def test_all_samplers_and_schedulers_and_workflow_override(monkeypatch):
    assert len(comfy.SAMPLERS) == 45
    assert len(comfy.SCHEDULERS) == 9
    assert "dpmpp_2m_sde_gpu" in comfy.SAMPLERS
    assert "res_multistep" in comfy.SAMPLERS
    assert "kl_optimal" in comfy.SCHEDULERS
    assert "beta" in comfy.SCHEDULERS

    monkeypatch.setattr(comfy, "running", lambda: False)
    samplers, schedulers = comfy.samplers_and_schedulers()
    assert samplers == list(comfy.SAMPLERS)
    assert schedulers == list(comfy.SCHEDULERS)

    img_model = {"name": "sdxl", "file": "sdxl.safetensors", "dir": "checkpoints", "path": "s", "family": "sdxl", "kind": "image", "gb": 6.5}
    wf = comfy.build_workflow(img_model, "castle", sampler="dpmpp_3m_sde_gpu", scheduler="beta", seed=42)
    ks = next(n for n in wf.values() if n["class_type"] == "KSampler")
    assert ks["inputs"]["sampler_name"] == "dpmpp_3m_sde_gpu"
    assert ks["inputs"]["scheduler"] == "beta"


def test_llm_batch_requires_consent_unloads_llm_and_runs_multiple(isolated_env, monkeypatch):
    _, _, out_dir = isolated_env

    events: list[str] = []

    class FakeMgr:
        def __init__(self):
            self.info = type("Info", (), {"name": "qwen3-8b"})()
            self.port = None
            self.loaded = True

        def _alive(self):
            return self.loaded

        def unload(self):
            self.loaded = False
            events.append("mgr.unload")
            return {"stopped": True}

        def load(self, model, ctx=None):
            self.loaded = True
            events.append(f"mgr.load:{model}")
            return {"running": True, "model": model}

        def ps(self):
            return {"running": self.loaded, "state": "running" if self.loaded else "idle", "model": "qwen3-8b" if self.loaded else None}

    mgr = FakeMgr()

    # Must fail without consent=True
    with pytest.raises(ValueError, match="consent"):
        media.start_batch(mgr, {"items": [{"type": "image", "prompt": "cat"}]})
    with pytest.raises(ValueError, match="consent"):
        media.start_batch(mgr, {"consent": False, "items": [{"type": "image", "prompt": "cat"}]})

    monkeypatch.setattr(comfy, "installed", lambda: True)
    monkeypatch.setattr(comfy, "stop", lambda: events.append("comfy.stop"))
    monkeypatch.setattr(media, "default_image_model", lambda: "sdxl_mock")
    monkeypatch.setattr(media, "default_video_model", lambda: "wan_mock")

    def fake_unload_for_load(m, incoming="llm"):
        events.append(f"unload_for_load:{incoming}")
        if hasattr(m, "unload") and m.loaded:
            m.unload()

    monkeypatch.setattr(server, "unload_for_load", fake_unload_for_load)

    def fake_gen(model, prompt, **kw):
        events.append(f"gen:{model}:{prompt}")
        if model == "wan_mock":
            vid = out_dir / "minillama" / "clip.mp4"
            vid.parent.mkdir(parents=True, exist_ok=True)
            vid.write_bytes(b"mp4data")
            return [vid]
        p = _fake_png(out_dir / "minillama" / f"{prompt[:6].strip()}.png")
        return [p]

    monkeypatch.setattr(comfy, "generate", fake_gen)

    port = server.free_port()
    srv = server.make_server(mgr, "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # HTTP 400 when consent missing
        bad = requests.post(
            f"{base}/api/media/batch",
            headers={"X-MiniLlama": "1"},
            json={"items": [{"type": "image", "prompt": "cat"}]},
            timeout=5,
        )
        assert bad.status_code == 400

        # HTTP 202 when consent=True with mixed multi-item batch + reload_llm
        ok = requests.post(
            f"{base}/api/media/batch",
            headers={"X-MiniLlama": "1"},
            json={
                "consent": True,
                "reload_llm": True,
                "items": [
                    {"type": "image", "prompt": "fox in snow", "sampler": "euler_ancestral", "scheduler": "karras"},
                    {"type": "video", "prompt": "fox running in snow", "aspect": "9:16"},
                ],
            },
            timeout=5,
        )
        assert ok.status_code == 202
        bid = ok.json()["id"]

        final = None
        for _ in range(60):
            cur = requests.get(f"{base}/api/media/batches/{bid}", timeout=5).json()
            if cur["status"] in ("done", "error"):
                final = cur
                break
            time.sleep(0.05)

        assert final is not None and final["status"] == "done"
        assert final["llm_unloaded"] is True
        assert final["completed"] == 2
        assert len(final["items"]) == 2
        assert final["items"][0]["status"] == "done"
        assert final["items"][1]["status"] == "done"

        # LLM was unloaded strictly BEFORE any comfy.generate call, and reloaded after
        unload_idx = events.index("mgr.unload")
        first_gen_idx = next(i for i, e in enumerate(events) if e.startswith("gen:"))
        reload_idx = events.index("mgr.load:qwen3-8b")
        assert unload_idx < first_gen_idx < reload_idx

        # Generated batch file is downloadable over HTTP and image has SD metadata
        file_url = final["items"][0]["files"][0]["url"]
        dl = requests.get(f"{base}{file_url}", timeout=5)
        assert dl.status_code == 200
        ext = prompts.extract_image_prompt(dl.content)
        assert ext["found"] is True
        assert ext["source"] == "a1111"
        assert ext["prompt"] == "fox in snow"
        assert ext["params"]["sampler"] == "euler_ancestral"

        # /api/media/models includes samplers and schedulers
        mp = requests.get(f"{base}/api/media/models", timeout=5).json()
        assert len(mp["samplers"]) >= 45
        assert len(mp["schedulers"]) >= 9
    finally:
        srv.shutdown()
        srv.server_close()


def test_dashboard_has_video_aspect_samplers_and_llm_consent_ui():
    html = (Path(__file__).resolve().parent.parent / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for needle in (
        'id="video-aspect-chips"',
        'id="video-custom-aspect"',
        'id="video-width"',
        'id="video-height"',
        'id="image-sampler"',
        'id="image-scheduler"',
        'id="chat-media-tools-btn"',
        'minillama-generate',
        '/api/media/batch',
        'Consent Required',
    ):
        assert needle in html
