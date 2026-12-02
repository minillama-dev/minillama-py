"""Tests for prompt saver, last-prompt tracking, and Stable Diffusion/ComfyUI image metadata."""
from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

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
    with media._JOB_LOCK:
        media._JOBS.clear()
    return tmp_path, data_dir, out_dir


def _make_png_bytes(info_chunks: dict[str, str] | None = None, size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, color=(30, 80, 140))
    pnginfo = PngImagePlugin.PngInfo()
    for k, v in (info_chunks or {}).items():
        try:
            v.encode("latin-1")
            pnginfo.add_text(k, v)
        except UnicodeEncodeError:
            pnginfo.add_itxt(k, v)
    bio = io.BytesIO()
    img.save(bio, format="PNG", pnginfo=pnginfo)
    return bio.getvalue()


def test_prompt_store_crud_and_last_prompt(isolated_env):
    saved_img = prompts.save_prompt({
        "kind": "image",
        "name": "Cyberpunk rain",
        "prompt": "neon alley in rain, cinematic lighting",
        "negative": "blurry, watermark",
        "model": "sdxl_base.safetensors",
        "params": {"steps": 28, "cfg": 6.0, "aspect": "16:9"},
    })
    saved_vid = prompts.save_prompt({
        "kind": "video",
        "prompt": "waves crashing at sunset with slow drone pan",
        "model": "wan2.2_ti2v_5B_fp16",
    })
    prompts.record_last("image", {
        "prompt": "golden retriever in sunlight",
        "negative": "low quality",
        "model": "sdxl_base",
        "params": {"steps": 24, "seed": 99},
    })

    all_data = prompts.list_prompts()
    assert len(all_data["items"]) == 2
    assert all_data["last"]["image"]["prompt"] == "golden retriever in sunlight"
    assert all_data["last"]["video"] is None

    img_only = prompts.list_prompts("image")
    assert [it["id"] for it in img_only["items"]] == [saved_img["id"]]
    assert img_only["last"]["params"]["seed"] == 99

    # Update in place by passing same id
    updated = prompts.save_prompt({
        "id": saved_img["id"],
        "kind": "image",
        "name": "Cyberpunk v2",
        "prompt": "updated neon alley",
    })
    assert updated["id"] == saved_img["id"]
    assert updated["name"] == "Cyberpunk v2"

    assert prompts.delete_prompt(saved_vid["id"]) == {"deleted": True, "id": saved_vid["id"]}
    with pytest.raises(KeyError):
        prompts.delete_prompt("missing_id")


def test_sd_metadata_embed_and_extract_png_roundtrip(tmp_path):
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(_make_png_bytes({
        "prompt": json.dumps({"1": {"class_type": "KSampler", "inputs": {"steps": 12}}}),
        "workflow": '{"nodes": []}',
    }, size=(832, 1216)))

    txt = prompts.format_a1111_parameters(
        "misty forest waterfall, Studio Ghibli vibe, 日本語プロンプト",
        "blurry, bad hands, watermark",
        steps=28,
        sampler="euler_ancestral",
        scheduler="normal",
        cfg=6.5,
        seed=424242,
        width=832,
        height=1216,
        model="illustriousXL.safetensors",
        denoise=0.65,
        loras=[("detail_tweaker.safetensors", 0.8)],
        upscale_to=1080,
    )
    assert prompts.embed_sd_metadata(img_path, txt) is True

    # Verify both A1111 parameters AND ComfyUI workflow chunks are preserved.
    with Image.open(img_path) as im:
        assert "parameters" in im.info
        assert "workflow" in im.info
        assert "prompt" in im.info

    parsed = prompts.extract_image_prompt(img_path)
    assert parsed["found"] is True
    assert parsed["source"] == "a1111"
    assert "日本語プロンプト" in parsed["prompt"]
    assert parsed["negative"] == "blurry, bad hands, watermark"
    assert parsed["model"] == "illustriousXL"
    assert parsed["params"]["steps"] == 28
    assert parsed["params"]["sampler"] == "euler_ancestral"
    assert parsed["params"]["sampler_label"] == "Euler a"
    assert parsed["params"]["scheduler"] == "normal"
    assert parsed["params"]["cfg"] == 6.5
    assert parsed["params"]["seed"] == 424242
    assert parsed["params"]["width"] == 832
    assert parsed["params"]["height"] == 1216
    assert parsed["params"]["denoise"] == 0.65
    assert parsed["params"]["upscale_to"] == 1080
    assert parsed["params"]["loras"] == [{"name": "detail_tweaker", "strength": 0.8}]


def test_parse_a1111_multiline_lora_and_jpeg_exif(tmp_path):
    raw_a1111 = (
        "masterpiece, best quality,\n"
        "portrait of an astronaut <lora:space_suit:0.75>\n"
        "Negative prompt: bad anatomy,\n"
        "lowres, text\n"
        'Steps: 30, Sampler: DPM++ 2M Karras, Schedule type: Karras, CFG scale: 7, Seed: 123456789, Size: 1024x1024, Model hash: deadbeef, Model: epicRealism, Lora hashes: "film_grain: abc123"'
    )
    parsed = prompts.parse_a1111_parameters(raw_a1111)
    assert parsed["found"] is True
    assert "portrait of an astronaut <lora:space_suit:0.75>" in parsed["prompt"]
    assert parsed["negative"] == "bad anatomy,\nlowres, text"
    assert parsed["model"] == "epicRealism"
    assert parsed["params"]["steps"] == 30
    assert parsed["params"]["cfg"] == 7.0
    assert parsed["params"]["seed"] == 123456789
    assert parsed["params"]["width"] == 1024
    assert parsed["params"]["height"] == 1024
    assert {"name": "space_suit", "strength": 0.75} in parsed["params"]["loras"]
    assert {"name": "film_grain", "strength": 1.0} in parsed["params"]["loras"]

    jpg_path = tmp_path / "sd_photo.jpg"
    Image.new("RGB", (64, 64), color=(200, 100, 50)).save(jpg_path, format="JPEG")
    assert prompts.embed_sd_metadata(jpg_path, raw_a1111) is True

    extracted = prompts.extract_image_prompt(jpg_path)
    assert extracted["found"] is True
    assert extracted["source"] == "a1111"
    assert extracted["params"]["seed"] == 123456789
    assert extracted["model"] == "epicRealism"


def test_extract_comfyui_workflow_png_fallback():
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "dreamshaper_8.safetensors"}},
        "2": {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": "add_detail.safetensors", "strength_model": 0.6}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": "aurora over snowy mountains"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": "blurry, deformed"}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 768, "height": 512, "batch_size": 1}},
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["5", 0],
                "seed": 777,
                "steps": 25,
                "cfg": 5.5,
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "denoise": 1.0,
            },
        },
    }
    raw_png = _make_png_bytes({"prompt": json.dumps(wf)})
    res = prompts.extract_image_prompt(raw_png)
    assert res["found"] is True
    assert res["source"] == "comfyui"
    assert res["prompt"] == "aurora over snowy mountains"
    assert res["negative"] == "blurry, deformed"
    assert res["model"] == "dreamshaper_8"
    assert res["params"]["steps"] == 25
    assert res["params"]["cfg"] == 5.5
    assert res["params"]["seed"] == 777
    assert res["params"]["sampler"] == "dpmpp_2m"
    assert res["params"]["loras"] == [{"name": "add_detail.safetensors", "strength": 0.6}]


def test_comfy_generate_embeds_sd_parameters(isolated_env, monkeypatch):
    _, _, out_dir = isolated_env
    out_file = out_dir / "minillama" / "image_00001_.png"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(_make_png_bytes({}, size=(832, 1216)))

    monkeypatch.setattr(comfy, "start", lambda progress=None: None)
    monkeypatch.setattr(comfy, "list_models", lambda: [
        {"name": "sdxl_test", "kind": "image", "family": "sdxl", "dir": "checkpoints", "file": "sdxl_test.safetensors", "path": "x", "gb": 6.0},
    ])
    monkeypatch.setattr(comfy, "gpu_count", lambda: 1)

    class _Resp:
        status_code = 200
        text = "{}"
        def __init__(self, payload):
            self._payload = payload
        def raise_for_status(self):
            pass
        def json(self):
            return self._payload

    pid = "p123"
    monkeypatch.setattr(comfy.requests, "post", lambda u, **kw: _Resp({"prompt_id": pid}))
    monkeypatch.setattr(comfy.requests, "get", lambda u, **kw: _Resp({
        pid: {
            "status": {"completed": True, "status_str": "success"},
            "outputs": {"9": {"images": [{"filename": out_file.name, "subfolder": "minillama"}]}},
        }
    }))

    files = comfy.generate("sdxl_test", "cosmic lighthouse", negative="foggy", seed=9876, steps=22, cfg=5.0)
    assert files == [out_file]

    info = prompts.extract_image_prompt(out_file)
    assert info["found"] is True
    assert info["source"] == "a1111"
    assert info["prompt"] == "cosmic lighthouse"
    assert info["negative"] == "foggy"
    assert info["model"] == "sdxl_test"
    assert info["params"]["seed"] == 9876
    assert info["params"]["steps"] == 22
    assert info["params"]["cfg"] == 5.0
    assert info["params"]["width"] == 832
    assert info["params"]["height"] == 1216


def _start_test_server(tmp_path):
    class FakeMgr:
        def __init__(self):
            self.info = None
            self.port = None
        def _alive(self):
            return False
        def ps(self):
            return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}"


def test_http_prompt_and_extract_endpoints(isolated_env, monkeypatch):
    import requests

    _, _, out_dir = isolated_env
    srv, base = _start_test_server(out_dir)
    try:
        hdr = {"X-MiniLlama": "1"}

        # Empty initial state
        r0 = requests.get(f"{base}/api/media/prompts", timeout=5)
        assert r0.status_code == 200
        assert r0.json()["items"] == []

        # Save prompt
        r1 = requests.post(
            f"{base}/api/media/prompts",
            headers=hdr,
            json={
                "kind": "image",
                "name": "Desert temple",
                "prompt": "ancient sandstone temple at twilight",
                "negative": "cartoon",
                "model": "sdxl_base",
                "params": {"steps": 28, "aspect": "16:9"},
            },
            timeout=5,
        )
        assert r1.status_code == 201
        pid = r1.json()["id"]

        r2 = requests.get(f"{base}/api/media/prompts?kind=image", timeout=5)
        assert r2.status_code == 200
        assert len(r2.json()["items"]) == 1
        assert r2.json()["items"][0]["name"] == "Desert temple"

        # Extract from multipart upload
        png_bytes = _make_png_bytes({
            "parameters": "red sports car on wet asphalt\nNegative prompt: blurry\nSteps: 20, Sampler: Euler, CFG scale: 6, Seed: 111, Size: 512x512, Model: testSD"
        })
        r3 = requests.post(
            f"{base}/api/media/extract-prompt",
            files={"image": ("car.png", png_bytes, "image/png")},
            timeout=5,
        )
        assert r3.status_code == 200
        ext = r3.json()
        assert ext["found"] is True
        assert ext["prompt"] == "red sports car on wet asphalt"
        assert ext["params"]["seed"] == 111
        assert ext["model"] == "testSD"

        # Extract from gallery item
        g_file = out_dir / "gallery_shot.png"
        g_file.write_bytes(png_bytes)
        gal = requests.get(f"{base}/api/media/gallery?kind=image", timeout=5).json()["items"]
        assert len(gal) == 1
        r4 = requests.post(
            f"{base}/api/media/extract-prompt",
            json={"gallery_id": gal[0]["id"]},
            timeout=5,
        )
        assert r4.status_code == 200
        assert r4.json()["prompt"] == "red sports car on wet asphalt"

        # Start a mocked generation and verify last prompt is recorded
        monkeypatch.setattr(media, "default_image_model", lambda: "sdxl_mock")
        monkeypatch.setattr(comfy, "installed", lambda: True)
        monkeypatch.setattr(comfy, "generate", lambda *a, **kw: [g_file])
        r_gen = requests.post(
            f"{base}/api/media/generate",
            json={"type": "image", "model": "sdxl_mock", "prompt": "luminous jellyfish", "negative": "noise", "params": {"steps": 18}},
            timeout=5,
        )
        assert r_gen.status_code == 202
        time.sleep(0.15)
        last = requests.get(f"{base}/api/media/prompts?kind=image", timeout=5).json()["last"]
        assert last["prompt"] == "luminous jellyfish"
        assert last["params"]["steps"] == 18

        # Delete saved prompt
        r5 = requests.delete(f"{base}/api/media/prompts/{pid}", headers=hdr, timeout=5)
        assert r5.status_code == 200
        assert r5.json()["deleted"] is True
        assert requests.get(f"{base}/api/media/prompts?kind=image", timeout=5).json()["items"] == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_dashboard_has_prompt_tools_and_extract_ui():
    html = (Path(__file__).resolve().parent.parent / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for needle in (
        'id="image-prompt-last"',
        'id="image-prompt-save"',
        'id="image-extract-file"',
        'id="image-saved-prompts"',
        'id="image-extracted-info"',
        'id="video-prompt-last"',
        'id="video-prompt-save"',
        'id="music-prompt-last"',
        'id="music-prompt-save"',
        '/api/media/prompts',
        '/api/media/extract-prompt',
    ):
        assert needle in html
