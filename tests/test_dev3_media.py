"""Dev 3: ComfyUI / media gaps not already covered by test_dev2_comfy.py.

No ComfyUI process, no GPU, no downloads, no real HTTP: workflows are built
in memory and generate()/free()/stop() are exercised with mocks.
"""
from __future__ import annotations

import json
import struct
import types
from pathlib import Path

import pytest


@pytest.fixture
def comfy(tmp_path, monkeypatch):
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    from minillama import comfy as c
    md = tmp_path / "models"
    for d in ("checkpoints", "diffusion_models", "unet", "loras", "vae", "text_encoders", "clip", "upscale_models", "audio_encoders"):
        (md / d).mkdir(parents=True)
    monkeypatch.setattr(c, "models_dir", lambda: md)
    for f in ("text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
              "vae/wan2.2_vae.safetensors", "vae/wan_2.1_vae.safetensors"):
        (md / f).write_bytes(b"x")
    c._lora_cache.clear()
    return c


def st(path: Path, keys: dict, pad: int = 0):
    h = {k: {"dtype": "F16", "shape": s, "data_offsets": [0, 0]} for k, s in keys.items()}
    b = json.dumps(h).encode()
    path.write_bytes(struct.pack("<Q", len(b)) + b + b"\0" * pad)
    return path


SDXL = {"conditioner.embedders.1.model.x": [1], "model.diffusion_model.input_blocks.0.weight": [1]}
SD15 = {"cond_stage_model.transformer.x": [1], "model.diffusion_model.input_blocks.0.weight": [1]}
FLUX = {"double_blocks.0.x": [1], "single_blocks.0.x": [1]}
SD3 = {"joint_blocks.0.x": [1]}
WAN5 = {"patch_embedding.weight": [3072, 48, 1, 2, 2], "blocks.0.cross_attn.q.weight": [1]}
WAN14 = {"patch_embedding.weight": [5120, 16, 1, 2, 2], "blocks.0.cross_attn.q.weight": [1]}
WAN5_LORA = {"diffusion_model.blocks.0.cross_attn.k.lora_A.weight": [16, 3072],
             "diffusion_model.blocks.0.cross_attn.k.lora_B.weight": [3072, 16]}
SDXL_LORA = {"lora_unet_input_blocks_4_1_proj_in.lora_down.weight": [16, 640],
             "lora_te1_text_model_encoder_layers_0_mlp_fc1.alpha": []}


def _model(comfy, sub, name, keys):
    st(comfy.models_dir() / sub / name, keys, pad=50_000_001)


def _types(wf):
    return {n["class_type"] for n in wf.values()}


def _lora_names(wf):
    return [v["inputs"]["lora_name"] for v in wf.values() if "Lora" in v["class_type"]]


# --------------------------------------------------------------------------- family graphs


def test_sd15_workflow_uses_checkpoint_and_empty_latent(comfy):
    _model(comfy, "checkpoints", "v15.safetensors", SD15)
    wf = comfy.build_workflow("v15", "a cat", loras=(), seed=2)
    t = _types(wf)
    assert {"CheckpointLoaderSimple", "EmptyLatentImage", "KSampler", "SaveImage"} <= t
    assert "EmptySD3LatentImage" not in t and "FluxGuidance" not in t
    latent = next(v for v in wf.values() if v["class_type"] == "EmptyLatentImage")["inputs"]
    assert (latent["width"], latent["height"]) == (comfy.DEFAULTS["sd15"][0], comfy.DEFAULTS["sd15"][1])
    ck = next(v for v in wf.values() if v["class_type"] == "CheckpointLoaderSimple")
    assert ck["inputs"]["ckpt_name"] == "v15.safetensors"


def test_sd3_and_flux_use_family_loaders(comfy):
    _model(comfy, "diffusion_models", "sd3.safetensors", SD3)
    _model(comfy, "diffusion_models", "flux.safetensors", FLUX)
    sd3 = comfy.build_workflow("sd3", "x", loras=())
    flux = comfy.build_workflow("flux", "x", loras=())
    assert {"UNETLoader", "TripleCLIPLoader", "EmptySD3LatentImage", "SaveImage"} <= _types(sd3)
    assert {"UNETLoader", "DualCLIPLoader", "FluxGuidance", "EmptySD3LatentImage", "SaveImage"} <= _types(flux)
    assert "CheckpointLoaderSimple" not in _types(sd3) | _types(flux)
    assert "FluxGuidance" not in _types(sd3)


def test_several_loras_chain_in_order(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    wf = comfy.build_workflow("xl", "x", loras=["one.safetensors", ("two.safetensors", 0.4)])
    loaders = [v for v in wf.values() if v["class_type"] == "LoraLoader"]
    assert [v["inputs"]["lora_name"] for v in loaders] == ["one.safetensors", "two.safetensors"]
    assert loaders[0]["inputs"]["strength_model"] == 1.0
    assert loaders[1]["inputs"]["strength_model"] == 0.4
    assert loaders[1]["inputs"]["model"][0]  # second LoRA is stacked on the first


def test_wan_default_loras_helper_and_empty_tuple(comfy):
    from minillama import config
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    st(comfy.models_dir() / "loras" / "wan22_5b_cinematic_v2.safetensors", WAN5_LORA)
    st(comfy.models_dir() / "loras" / "xl_style.safetensors", SDXL_LORA)
    # Unset config defaults to empty
    assert comfy.default_loras("wan5b") == []
    assert _lora_names(comfy.build_workflow("wan5b", "x", loras=None)) == []
    # Configured in config.json
    config.update(default_loras={"wan5b": ["cinematic"]})
    assert comfy.default_loras("wan5b") == ["wan22_5b_cinematic_v2.safetensors"]
    assert comfy.default_loras("sdxl") == []
    assert _lora_names(comfy.build_workflow("wan5b", "x", loras=None)) == ["wan22_5b_cinematic_v2.safetensors"]
    assert _lora_names(comfy.build_workflow("wan5b", "x", loras=())) == []


# --------------------------------------------------------------------------- extra paths / wan22 loras / no-copy


def test_wan22_loras_folder_is_found_via_extra_paths(comfy, tmp_path, monkeypatch):
    wan = tmp_path / "AI" / "model_staging" / "wan22"
    (wan / "loras").mkdir(parents=True)
    (wan / "diffusion_models").mkdir(parents=True)
    st(wan / "loras" / "wan22_5b_cinematic_v2.safetensors", WAN5_LORA)
    st(wan / "diffusion_models" / "wan2.2_ti2v_5B.safetensors", WAN5, pad=50_000_001)
    cu = tmp_path / "ComfyUI_windows_portable"
    (cu / "ComfyUI").mkdir(parents=True)
    (cu / "ComfyUI" / "extra_model_paths.yaml").write_text(
        "wan22:\n"
        f"    base_path: {wan}\n"
        "    diffusion_models: diffusion_models\n"
        "    loras: loras\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(comfy, "home", lambda: cu)
    extras = comfy._extra_dirs()
    assert wan / "loras" in extras.get("loras", [])
    assert wan / "diffusion_models" in extras.get("diffusion_models", [])
    # Paths stay at the original staging folder, not a copy under ComfyUI.
    for group in extras.values():
        for p in group:
            assert Path(cu) not in Path(p).parents and p != cu
            assert "model_staging" in str(p) or str(p).startswith(str(wan))
    assert "wan22_5b_cinematic_v2.safetensors" in comfy.loras("wan5b")
    assert any(m["name"] == "wan2.2_ti2v_5B" for m in comfy.list_models())


def test_extra_paths_point_at_forge_originals_not_copies(comfy, tmp_path, monkeypatch):
    forge = tmp_path / "AI" / "SD_WebUI_Engine"
    (forge / "models" / "Stable-diffusion").mkdir(parents=True)
    st(forge / "models" / "Stable-diffusion" / "pony.safetensors", SDXL, pad=50_000_001)
    cu = tmp_path / "engines" / "ComfyUI_windows_portable"
    (cu / "ComfyUI").mkdir(parents=True)
    (cu / "ComfyUI" / "extra_model_paths.yaml").write_text(
        "forge:\n"
        f"    base_path: {forge}\n"
        "    checkpoints: models/Stable-diffusion\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(comfy, "home", lambda: cu)
    ckpts = comfy._extra_dirs().get("checkpoints", [])
    assert forge / "models" / "Stable-diffusion" in ckpts
    listed = comfy.list_models()
    assert listed and Path(listed[0]["path"]) == forge / "models" / "Stable-diffusion" / "pony.safetensors"


# --------------------------------------------------------------------------- device placement / free / stop / generate


def test_generate_helper_gpu_only_when_two_gpus(comfy, monkeypatch):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    sent = []
    monkeypatch.setattr(comfy, "start", lambda p=None: None)

    class R:
        status_code = 200

        def json(self):
            return {"prompt_id": "p"}

    def post(url, json=None, timeout=0, **k):
        sent.append(json["prompt"])
        return R()

    def get(url, timeout=0, **k):
        return types.SimpleNamespace(json=lambda: {"p": {"status": {"completed": True}, "outputs": {}}})

    monkeypatch.setattr(comfy.requests, "post", post)
    monkeypatch.setattr(comfy.requests, "get", get)
    monkeypatch.setattr(comfy, "gpu_count", lambda: 1)
    comfy.generate("xl", "x", helper_gpu=True)
    assert "SelectCLIPDevice" not in _types(sent[0])
    monkeypatch.setattr(comfy, "gpu_count", lambda: 2)
    comfy.generate("xl", "x", helper_gpu=True)
    assert "SelectCLIPDevice" in _types(sent[1])
    # Main diffusion loader is not wrapped onto gpu:1.
    wf = sent[1]
    for node in wf.values():
        if node["class_type"] == "CheckpointLoaderSimple":
            assert "device" not in node["inputs"]


def test_generate_passes_upscale_and_image(comfy, monkeypatch, tmp_path):
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    st(comfy.models_dir() / "diffusion_models" / "seedvr2_3b_fp16.safetensors", {"x": [1]}, pad=50_000_001)
    (comfy.models_dir() / "vae" / "seedvr2_ema_vae_fp16.safetensors").write_bytes(b"x")
    start = tmp_path / "start.png"
    start.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    sent = []
    monkeypatch.setattr(comfy, "start", lambda p=None: None)
    monkeypatch.setattr(comfy, "_upload", lambda image: "start.png")

    class R:
        status_code = 200

        def json(self):
            return {"prompt_id": "p"}

    def post(url, json=None, timeout=0, **k):
        sent.append(json["prompt"])
        return R()

    def get(url, timeout=0, **k):
        return types.SimpleNamespace(json=lambda: {"p": {"status": {"completed": True}, "outputs": {}}})

    monkeypatch.setattr(comfy.requests, "post", post)
    monkeypatch.setattr(comfy.requests, "get", get)
    comfy.generate("wan5b", "a fox", image=start, loras=(), upscale_to=1080)
    wf = sent[0]
    assert "LoadImage" in _types(wf) and "SeedVR2Preprocess" in _types(wf)
    latent = next(v for v in wf.values() if v["class_type"] == "Wan22ImageToVideoLatent")
    assert "start_image" in latent["inputs"]
    comfy.generate("wan5b", "a fox", loras=(), upscale_to=1080)
    wf2 = sent[1]
    assert "LoadImage" not in _types(wf2)
    assert "SeedVR2Preprocess" in _types(wf2)
    latent2 = next(v for v in wf.values() if v["class_type"] == "Wan22ImageToVideoLatent")
    # first graph still has the start image; t2v graph must not
    latent_t2v = next(v for v in wf2.values() if v["class_type"] == "Wan22ImageToVideoLatent")
    assert "start_image" not in latent_t2v["inputs"]
    assert latent2 is not None


def test_image_workflow_upscale_to_seedvr2_and_upscale_model(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    # Without any upscaler, build_workflow raises a clear error
    assert not comfy.has_image_upscaler()
    with pytest.raises(RuntimeError, match="upscale_models"):
        comfy.build_workflow("xl", "x", loras=(), upscale_to=1440)

    # With a single-image upscale model in models/upscale_models
    (comfy.models_dir() / "upscale_models" / "4x-UltraSharp.pth").write_bytes(b"u")
    assert comfy.has_image_upscaler()
    wf_esr = comfy.build_workflow("xl", "x", loras=(), upscale_to=1440)
    assert {"UpscaleModelLoader", "ImageUpscaleWithModel", "ImageScale", "SaveImage"} <= _types(wf_esr)
    save_in = next(v for v in wf_esr.values() if v["class_type"] == "SaveImage")["inputs"]["images"]
    assert wf_esr[save_in[0]]["class_type"] == "ImageScale"

    # With SeedVR2 installed, SeedVR2 chain runs on image upscale_to too
    st(comfy.models_dir() / "diffusion_models" / "seedvr2_3b_fp16.safetensors", {"x": [1]}, pad=50_000_001)
    (comfy.models_dir() / "vae" / "seedvr2_ema_vae_fp16.safetensors").write_bytes(b"x")
    wf_sv = comfy.build_workflow("xl", "x", loras=(), upscale_to=1440)
    assert {"SeedVR2Preprocess", "SeedVR2PostProcessing", "SaveImage"} <= _types(wf_sv)
    save_sv = next(v for v in wf_sv.values() if v["class_type"] == "SaveImage")["inputs"]["images"]
    assert wf_sv[save_sv[0]]["class_type"] == "SeedVR2PostProcessing"


def test_seedvr2_prefers_3b_fp16_and_stays_hidden(comfy):
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    st(comfy.models_dir() / "diffusion_models" / "seedvr2_7b_fp16.safetensors", {"x": [1]}, pad=50_000_001)
    st(comfy.models_dir() / "diffusion_models" / "seedvr2_3b_fp16.safetensors", {"x": [1]}, pad=50_000_001)
    (comfy.models_dir() / "vae" / "seedvr2_ema_vae_fp16.safetensors").write_bytes(b"x")
    model, vae = comfy.upscale_models()
    assert model and "3b_fp16" in model.lower()
    names = [m["name"].lower() for m in comfy.list_models()]
    assert names == ["wan5b"]
    assert not any("seedvr" in n for n in names)
    assert vae and "seedvr2" in vae.lower()


def test_free_skips_http_when_not_running(comfy, monkeypatch):
    monkeypatch.setattr(comfy, "running", lambda: False)
    monkeypatch.setattr(comfy.requests, "post", lambda *a, **k: pytest.fail("free() must not POST when not running"))
    comfy.free()


def test_stop_kills_owned_process_and_does_not_free(comfy, monkeypatch):
    calls = []

    class P:
        pid = 4242

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def run(cmd, **kw):
        calls.append(list(cmd))
        return types.SimpleNamespace(stdout="", returncode=0)

    monkeypatch.setattr(comfy, "_proc", P())
    real_os = comfy.os
    class _NtOs:
        name = "nt"
        def __getattr__(self, k):
            return getattr(real_os, k)
    monkeypatch.setattr(comfy, "os", _NtOs())
    monkeypatch.setattr(comfy.subprocess, "run", run)
    monkeypatch.setattr(comfy, "running", lambda: True)
    monkeypatch.setattr(comfy, "_kill_by_port", lambda: calls.append(["kill-port"]))
    monkeypatch.setattr(comfy.requests, "post", lambda *a, **k: calls.append(["free"]) or types.SimpleNamespace(status_code=200))
    comfy.stop()
    assert comfy._proc is None
    assert any(c and c[0] == "taskkill" and "4242" in c for c in calls)
    assert ["free"] not in calls
    assert ["kill-port"] not in calls  # owned process: taskkill, not the leftover-port path


# --------------------------------------------------------------------------- media upload


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "mlhome"
    home.mkdir()
    monkeypatch.setenv("MINILLAMA_HOME", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    return home


def _png():
    import zlib
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw = zlib.compress(b"\x00\xff\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def test_upload_path_traversal_stays_in_uploads_dir(isolated_home):
    from minillama import media
    png = _png()
    for name in (r"..\secret.png", r"..\..\Windows\secret.png", r"C:\Windows\system32\evil.png",
                 "/tmp/evil.png", r"foo/../bar.png"):
        info = media.save_upload_bytes(png, name)
        dest = Path(info["path"])
        assert dest.resolve().parent == media.uploads_dir().resolve()
        assert dest.name.startswith(info["id"])
        # Stored name is the basename only, never a parent or absolute path.
        assert ".." not in info["filename"]
        assert "\\" not in info["filename"] and "/" not in info["filename"]
        assert not Path(info["filename"]).is_absolute()


def test_upload_size_limit_is_25mb(isolated_home):
    from minillama import media
    assert media.MAX_UPLOAD == 25 * 1024 * 1024
    with pytest.raises(ValueError, match="25"):
        media.save_upload_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * (media.MAX_UPLOAD + 1), "big.png")
    ok = media.save_upload_bytes(_png(), "dot.png")
    assert ok["id"] and ok["bytes"] == len(_png())


def _jpeg():
    # Minimal JPEG SOI + padding; type is decided by magic bytes only.
    return b"\xff\xd8\xff\xe0" + b"\x00" * 24


def _webp():
    payload = b"WEBP" + b"\x00" * 16
    return b"RIFF" + (len(payload)).to_bytes(4, "little") + payload


def test_upload_png_jpg_webp_accepted(isolated_home):
    from minillama import media
    cases = [("dot.png", _png(), ".png"), ("shot.jpg", _jpeg(), ".jpg"), ("clip.webp", _webp(), ".webp")]
    for name, data, ext in cases:
        info = media.save_upload_bytes(data, name)
        dest = Path(info["path"])
        assert dest.is_file()
        assert dest.suffix == ext
        assert dest.resolve().parent == media.uploads_dir().resolve()
        assert dest.read_bytes() == data
        assert info["bytes"] == len(data)


def test_upload_rejects_exe_even_when_renamed_png(isolated_home):
    from minillama import media
    with pytest.raises(media.UnsupportedImage, match="only PNG, JPEG, and WebP"):
        media.save_upload_bytes(b"MZ" + b"\x00" * 40, "payload.png")


def test_upload_rejects_text_file(isolated_home):
    from minillama import media
    with pytest.raises(media.UnsupportedImage, match="only PNG, JPEG, and WebP"):
        media.save_upload_bytes(b"hello world this is not an image!!", "note.txt")


def test_upload_non_image_types_are_rejected(isolated_home):
    from minillama import media
    with pytest.raises(media.UnsupportedImage, match="only PNG, JPEG, and WebP"):
        media.save_upload_bytes(b"MZ" + b"\x00" * 40, "payload.exe")


def test_get_upload_rejects_traversal_ids(isolated_home):
    from minillama import media
    media.save_upload_bytes(_png(), "dot.png")
    for uid in (r"..\secret", r"../secret", "foo/bar", r"C:\x"):
        with pytest.raises(KeyError):
            media.get_upload(uid)


def test_start_job_unloads_llm_before_generate(isolated_home, monkeypatch, tmp_path):
    from minillama import media, server
    order = []
    out = tmp_path / "clip.mp4"
    out.write_bytes(b"x")

    class FakeComfy:
        def installed(self):
            return True

        def running(self):
            return True

        def generate(self, *a, **k):
            order.append(("generate", k.get("upscale_to"), k.get("loras")))
            return [out]

        def loras(self, family=None):
            return []

        def list_models(self):
            return []

        def build_workflow(self, *a, **k):
            return {}

    monkeypatch.setattr(media, "_comfy", lambda: FakeComfy())
    monkeypatch.setattr(server, "unload_for_load", lambda mgr, incoming=None, **kw: order.append(("unload", incoming)) or {})
    media._JOBS.clear()
    job = media.start_job(None, {"type": "video", "prompt": "a fox", "model": "wan5b", "resolution": "1080"})
    # Worker is a background thread; wait briefly without calling ComfyUI.
    import time
    for _ in range(50):
        got = media.get_job(job["id"])
        if got and got.get("status") in ("done", "error"):
            break
        time.sleep(0.05)
    got = media.get_job(job["id"])
    assert got and got["status"] == "done", got
    assert [s[0] for s in order] == ["unload", "generate"]
    assert order[0][1] == "video"
    assert order[1][1] == 1080

def test_video_lora_picker_marks_defaults_by_family(isolated_home, monkeypatch):
    from minillama import media

    class FakeComfy:
        def loras(self, family=None):
            if family == "wan5b":
                return ["wan22_5b_cinematic_v2.safetensors", "other_wan.safetensors"]
            if family == "wan14b":
                return ["wan14_style.safetensors"]
            if family in ("sdxl", "image"):
                return ["xl_style.safetensors"]
            return ["wan22_5b_cinematic_v2.safetensors", "other_wan.safetensors", "wan14_style.safetensors", "xl_style.safetensors"]

        def default_loras(self, family):
            return ["wan22_5b_cinematic_v2.safetensors"] if family == "wan5b" else []

        def list_models(self):
            return [
                {"name": "wan5b", "family": "wan5b", "kind": "video"},
                {"name": "wan14", "family": "wan14b", "kind": "video"},
                {"name": "xl", "family": "sdxl", "kind": "image"},
            ]

        def generate(self, model, prompt, loras=None, **kw):
            return []

        def build_workflow(self, model, prompt, loras=None, **kw):
            return {}

    monkeypatch.setattr(media, "_comfy", lambda: FakeComfy())
    rows = {r["name"]: r for r in media.list_video_loras(family="wan5b")}
    assert rows["wan22_5b_cinematic_v2.safetensors"]["default"] is True
    assert rows["other_wan.safetensors"]["default"] is False
    assert media.default_video_loras(family="wan5b") == ["wan22_5b_cinematic_v2.safetensors"]
    assert media.default_video_loras(family="wan14b") == []
    pack = media.video_loras_by_family()
    assert pack["wan5b"]["defaults"] == ["wan22_5b_cinematic_v2.safetensors"]
    assert [r["name"] for r in pack["wan14b"]["loras"]] == ["wan14_style.safetensors"]
    # image_loras helper & models_payload inclusion
    img_rows = media.list_image_loras()
    assert [r["name"] for r in img_rows] == ["xl_style.safetensors"]
    payload = media.models_payload()
    assert [r["name"] for r in payload["image_loras"]] == ["xl_style.safetensors"]
    # Unspecified loras on video => comfy defaults (None). An empty list means off.
    assert media._resolve_loras("video", {}, {}, model="wan5b") == (None, None)
    assert media._resolve_loras("video", {"loras": []}, {}, model="wan5b") == ((), None)
    chosen, warn = media._resolve_loras("video", {"loras": ["other_wan.safetensors"]}, {}, model="wan5b")
    assert chosen == ("other_wan.safetensors",) and warn is None


def test_image_job_upscale_warns_cleanly_when_no_upscaler(isolated_home, monkeypatch, tmp_path):
    from minillama import media, server
    import time
    out = tmp_path / "img.png"
    out.write_bytes(_png())
    seen = []

    class FakeComfy:
        def installed(self):
            return True

        def running(self):
            return True

        def has_image_upscaler(self):
            return False

        def loras(self, family=None):
            return []

        def list_models(self):
            return [{"name": "xl", "family": "sdxl", "kind": "image"}]

        def build_workflow(self, model, prompt, upscale_to=0, loras=None, **kw):
            return {}

        def generate(self, model, prompt, **kw):
            seen.append(kw)
            return [out]

    monkeypatch.setattr(media, "_comfy", lambda: FakeComfy())
    monkeypatch.setattr(server, "unload_for_load", lambda mgr, incoming=None, **kw: {})
    media._JOBS.clear()
    job = media.start_job(None, {"type": "image", "prompt": "sunset", "model": "xl", "upscale_to": 2048})
    for _ in range(50):
        got = media.get_job(job["id"])
        if got and got["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    got = media.get_job(job["id"])
    assert got and got["status"] == "done"
    assert "upscale_to" not in seen[0]
    assert "upscale" in (got.get("warning") or "").lower()


def test_persistent_gallery_scan_serve_delete_and_traversal_safety(isolated_home, monkeypatch, tmp_path):
    import base64
    import os
    from minillama import comfy as c, media

    out_dir = tmp_path / "outputs"
    comfy_home = tmp_path / "comfy_portable"
    comfy_out = comfy_home / "ComfyUI" / "output"
    (out_dir / "minillama").mkdir(parents=True)
    (comfy_out / "sub").mkdir(parents=True)

    f_img = out_dir / "minillama" / "pic.png"
    f_vid = out_dir / "minillama" / "clip.mp4"
    f_mus = comfy_out / "sub" / "song.mp3"
    f_txt = out_dir / "minillama" / "secret.txt"
    outside = tmp_path / "outside.png"

    f_img.write_bytes(_png())
    f_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16)
    f_mus.write_bytes(b"ID3" + b"\x00" * 32)
    f_txt.write_text("not media", encoding="utf-8")
    outside.write_bytes(_png())

    os.utime(f_img, (1000, 1000))
    os.utime(f_vid, (2000, 2000))
    os.utime(f_mus, (3000, 3000))

    monkeypatch.setattr(c, "output_dir", lambda: out_dir)
    monkeypatch.setattr(c, "home", lambda: comfy_home)

    items = media.list_gallery()
    assert [it["name"] for it in items] == ["song.mp3", "clip.mp4", "pic.png"]
    assert [it["kind"] for it in items] == ["music", "video", "image"]
    for it in items:
        assert set(it.keys()) == {"id", "name", "kind", "rel", "root", "size", "mtime", "url"}
        assert it["url"] == f"/api/media/gallery/{it['id']}"
        assert media.gallery_file(it["id"]).is_file()

    assert [it["name"] for it in media.list_gallery(kind="music")] == ["song.mp3"]
    assert [it["name"] for it in media.list_gallery(kind="video")] == ["clip.mp4"]
    assert [it["name"] for it in media.list_gallery(kind="image")] == ["pic.png"]
    assert len(media.list_gallery(limit=2)) == 2

    # Strict path-traversal & disallowed-file rejection
    def _tok(s: str) -> str:
        return base64.urlsafe_b64encode(s.encode("utf-8")).decode("ascii").rstrip("=")

    bad_tokens = [
        "",
        "../outside.png",
        "not!valid!token",
        _tok("outputs:../outside.png"),
        _tok("outputs:minillama/../../outside.png"),
        _tok("outputs:..\\outside.png"),
        _tok("outputs:/etc/passwd"),
        _tok("outputs:C:/Windows/win.ini"),
        _tok("outputs:minillama/secret.txt"),
        _tok("evilroot:minillama/pic.png"),
        _tok("outputs:minillama/pic.png\x00.png"),
    ]
    for bad in bad_tokens:
        with pytest.raises(KeyError):
            media.gallery_file(bad)
        with pytest.raises(KeyError):
            media.delete_gallery_file(bad)

    # Delete removes the verified file and leaves everything else intact
    pic_id = next(it["id"] for it in items if it["name"] == "pic.png")
    res = media.delete_gallery_file(pic_id)
    assert res == {"deleted": True, "id": pic_id, "name": "pic.png"}
    assert not f_img.exists()
    assert outside.exists()
    with pytest.raises(KeyError):
        media.gallery_file(pic_id)
