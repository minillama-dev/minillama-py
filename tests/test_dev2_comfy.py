"""Dev 2: comfy.py unit tests (no ComfyUI needed)."""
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
    for d in ("checkpoints", "diffusion_models", "unet", "loras", "vae", "text_encoders", "clip", "audio_encoders", "upscale_models"):
        (md / d).mkdir(parents=True)
    monkeypatch.setattr(c, "models_dir", lambda: md)
    for f in ("text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders/t5xxl_fp8_e4m3fn.safetensors",
              "vae/wan2.2_vae.safetensors", "vae/wan_2.1_vae.safetensors", "vae/ltxv_vae.safetensors"):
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
LTXV = {"adaln_single.emb.timestep_embedder.linear_1.bias": [2048], "transformer_blocks.0.attn2.to_k.weight": [2048, 4096]}
ACESTEP10 = {"genre_embedder.weight": [128, 2560]}
ACESTEP15 = {"encoder.lyric_encoder.layers.0.input_layernorm.weight": [1024], "decoder.layers.0.self_attn_norm.weight": [1024]}


@pytest.mark.parametrize("keys,fam", [(SDXL, "sdxl"), (SD15, "sd15"), (FLUX, "flux"), (SD3, "sd3"),
                                      (WAN5, "wan5b"), (WAN14, "wan14b"), (LTXV, "ltxv"),
                                      (ACESTEP10, "acestep"), (ACESTEP15, "acestep")])
def test_detect_family(comfy, tmp_path, keys, fam):
    assert comfy.detect_family(st(tmp_path / "m.safetensors", keys)) == fam


def test_detect_family_bad_file(comfy, tmp_path):
    p = tmp_path / "junk.safetensors"
    p.write_bytes(b"nope")
    assert comfy.detect_family(p) is None


def _model(comfy, sub, name, keys):
    st(comfy.models_dir() / sub / name, keys, pad=50_000_001)


def test_list_models_kinds(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    _model(comfy, "diffusion_models", "wan2.2_ti2v_5B.safetensors", WAN5)
    st(comfy.models_dir() / "checkpoints" / "tiny.safetensors", SDXL)  # under 50 MB: ignored
    ms = {m["name"]: m for m in comfy.list_models()}
    assert set(ms) == {"xl", "wan2.2_ti2v_5B"}
    assert ms["xl"]["kind"] == "image" and ms["wan2.2_ti2v_5B"]["kind"] == "video"


def test_loras_lists_small_and_big(comfy):
    st(comfy.models_dir() / "loras" / "a.safetensors", {"x": [1]})
    (comfy.models_dir() / "loras" / "notes.txt").write_text("x")
    assert comfy.loras() == ["a.safetensors"]


def _types(wf):
    return {n["class_type"] for n in wf.values()}


def test_sdxl_workflow_txt2img_and_no_loras(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    wf = comfy.build_workflow("xl", "a fox", loras=None, seed=1)
    t = _types(wf)
    assert {"CheckpointLoaderSimple", "KSampler", "SaveImage", "EmptyLatentImage"} <= t
    assert "LoraLoader" not in t
    ks = next(n for n in wf.values() if n["class_type"] == "KSampler")["inputs"]
    assert ks["seed"] == 1 and ks["steps"] == comfy.DEFAULTS["sdxl"][2]


def test_sdxl_img2img_and_lora(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    wf = comfy.build_workflow("xl", "a fox", image="in.png", loras=[("l.safetensors", 0.7)])
    t = _types(wf)
    assert {"LoadImage", "VAEEncode", "LoraLoader"} <= t and "EmptyLatentImage" not in t


def test_wan5b_t2v_and_i2v(comfy):
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    t2v = comfy.build_workflow("wan5b", "a cat walking")
    i2v = comfy.build_workflow("wan5b", "a cat walking", image="cat.png")
    assert {"UNETLoader", "Wan22ImageToVideoLatent", "SaveVideo"} <= _types(t2v)
    assert "LoadImage" not in _types(t2v) and "LoadImage" in _types(i2v)


def test_wan14b_uses_right_latent(comfy):
    _model(comfy, "diffusion_models", "wan14.safetensors", WAN14)
    assert "EmptyHunyuanLatentVideo" in _types(comfy.build_workflow("wan14", "x"))
    assert "WanImageToVideo" in _types(comfy.build_workflow("wan14", "x", image="a.png"))


def test_workflow_links_point_to_existing_nodes(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    for m, img in (("xl", None), ("xl", "a.png"), ("wan5b", None), ("wan5b", "a.png")):
        wf = comfy.build_workflow(m, "x", image=img)
        for n in wf.values():
            for v in n["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                    assert str(v[0]) in wf


def test_unknown_model_raises(comfy):
    with pytest.raises(ValueError):
        comfy.build_workflow("nope", "x")


def test_kill_by_port_german_netstat(comfy, monkeypatch):
    out = ("  TCP    127.0.0.1:8188         0.0.0.0:0              ABH\ufffdREN         6988\n"
           "  TCP    127.0.0.1:58932        127.0.0.1:8188         WARTEND         0\n"
           "  TCP    127.0.0.1:8189         0.0.0.0:0              ABH\ufffdREN         1234\n")
    killed = []

    def run(cmd, **kw):
        if cmd[0] == "netstat":
            return types.SimpleNamespace(stdout=out)
        killed.append(cmd[2])
        return types.SimpleNamespace(stdout="")
    real_os = comfy.os
    class _NtOs:
        name = "nt"
        def __getattr__(self, k):
            return getattr(real_os, k)
    monkeypatch.setattr(comfy, "os", _NtOs())
    monkeypatch.setattr(comfy.subprocess, "run", run)
    comfy._kill_by_port()
    assert killed == ["6988"]


def test_stop_noop_when_not_running(comfy, monkeypatch):
    monkeypatch.setattr(comfy, "_proc", None)
    monkeypatch.setattr(comfy, "running", lambda: False)
    monkeypatch.setattr(comfy, "_kill_by_port", lambda: pytest.fail("should not kill"))
    comfy.stop()


def test_free_posts_unload(comfy, monkeypatch):
    calls = []
    monkeypatch.setattr(comfy, "running", lambda: True)
    monkeypatch.setattr(comfy.requests, "post",
                        lambda u, json=None, timeout=None, **k: calls.append((u, json)) or types.SimpleNamespace(status_code=200))
    comfy.free()
    assert calls and calls[0][0].endswith("/free")
    assert calls[0][1].get("unload_models") is True and calls[0][1].get("free_memory") is True


def test_extra_model_paths_are_scanned(comfy, tmp_path, monkeypatch):
    forge = tmp_path / "forge"
    (forge / "models" / "Stable-diffusion").mkdir(parents=True)
    (forge / "models" / "Lora").mkdir(parents=True)
    wan = tmp_path / "wan22"
    (wan / "diffusion_models").mkdir(parents=True)
    st(forge / "models" / "Stable-diffusion" / "fx.safetensors", SDXL, pad=50_000_001)
    st(forge / "models" / "Lora" / "style.safetensors", {"x": [1]})
    st(forge / "models" / "Lora" / "a.safetensors", {"x": [1]})
    st(comfy.models_dir() / "loras" / "a.safetensors", {"x": [1]})  # same name: listed once
    st(wan / "diffusion_models" / "wan2.2_ti2v_5B.safetensors", WAN5, pad=50_000_001)
    cu = tmp_path / "cu"
    (cu / "ComfyUI").mkdir(parents=True)
    (cu / "ComfyUI" / "extra_model_paths.yaml").write_text(
        "# test\n"
        f"forge:\n    base_path: {forge}\n    checkpoints: models/Stable-diffusion\n"
        "    loras: |\n        models/Lora\n"
        f"wan22:\n    base_path: '{wan}'\n    diffusion_models: diffusion_models\n", encoding="utf-8")
    monkeypatch.setattr(comfy, "home", lambda: cu)
    fams = {m["name"]: m["family"] for m in comfy.list_models()}
    assert fams == {"fx": "sdxl", "wan2.2_ti2v_5B": "wan5b"}
    assert sorted(comfy.loras()) == ["a.safetensors", "style.safetensors"]
    wf = comfy.build_workflow("fx", "x")
    ck = next(n for n in wf.values() if n["class_type"] == "CheckpointLoaderSimple")
    assert ck["inputs"]["ckpt_name"] == "fx.safetensors"


def test_no_extra_paths_file(comfy, tmp_path, monkeypatch):
    monkeypatch.setattr(comfy, "home", lambda: tmp_path / "none")
    assert comfy._extra_dirs() == {}


def test_place_on_helper_moves_clip_and_vae(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    for m in ("xl", "wan5b"):
        wf = comfy.place_on_helper(comfy.build_workflow(m, "x", loras=[("l.safetensors", 1.0)]), vae=True)
        sel = {k: v for k, v in wf.items() if v["class_type"] in ("SelectCLIPDevice", "SelectVAEDevice")}
        assert {v["class_type"] for v in sel.values()} == {"SelectCLIPDevice", "SelectVAEDevice"}
        assert all(v["inputs"]["device"] == "gpu:1" for v in sel.values())
        loaders = {k for k, v in wf.items() if "Loader" in v["class_type"] and v["class_type"] != "LoraLoader"
                   and v["class_type"] != "LoraLoaderModelOnly"}
        for k, v in wf.items():
            if k in sel:
                continue
            for name, val in v["inputs"].items():
                if name in ("clip", "vae") and isinstance(val, list):
                    assert val[0] not in loaders, (m, k, name)  # everything goes through a selector
        for n in wf.values():  # no dangling links
            for val in n["inputs"].values():
                if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int):
                    assert str(val[0]) in wf


def test_start_uses_both_gpus(comfy, monkeypatch, tmp_path):
    seen = {}

    class P:
        pid = 1
        def poll(self):
            return None
    monkeypatch.setattr(comfy, "_proc", None)
    monkeypatch.setattr(comfy, "installed", lambda: True)
    monkeypatch.setattr(comfy, "_nvidia_count", lambda: 2)
    state = {"n": 0}
    def running():
        state["n"] += 1
        return state["n"] > 1
    monkeypatch.setattr(comfy, "running", running)
    monkeypatch.setattr(comfy, "output_dir", lambda: tmp_path / "out")
    monkeypatch.setattr(comfy.config, "logs_dir", lambda: tmp_path)
    monkeypatch.setattr(comfy.subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, env=kw["env"]) or P())
    comfy.start()
    assert seen["cmd"][-2:] == ["--cuda-device", "all"] and "--listen" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("--listen") + 1] == "127.0.0.1"
    assert seen["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


WAN5_LORA = {"diffusion_model.blocks.0.cross_attn.k.lora_A.weight": [16, 3072],
             "diffusion_model.blocks.0.cross_attn.k.lora_B.weight": [3072, 16]}
WAN14_LORA = {"diffusion_model.blocks.0.cross_attn.k.lora_A.weight": [16, 5120],
              "diffusion_model.blocks.0.cross_attn.k.lora_B.weight": [5120, 16]}
SDXL_LORA = {"lora_unet_input_blocks_4_1_proj_in.lora_down.weight": [16, 640],
             "lora_te1_text_model_encoder_layers_0_mlp_fc1.alpha": []}


def test_lora_family_and_filter(comfy):
    d = comfy.models_dir() / "loras"
    st(d / "wan22_5b_cinematic_v2.safetensors", WAN5_LORA)
    st(d / "wan14_style.safetensors", WAN14_LORA)
    st(d / "xl_style.safetensors", SDXL_LORA)
    assert comfy.lora_family(d / "wan22_5b_cinematic_v2.safetensors") == "wan5b"
    assert comfy.lora_family(d / "wan14_style.safetensors") == "wan14b"
    assert comfy.lora_family(d / "xl_style.safetensors") == "image"
    assert comfy.loras("wan5b") == ["wan22_5b_cinematic_v2.safetensors"]
    assert comfy.loras("sdxl") == ["xl_style.safetensors"]
    assert len(comfy.loras()) == 3


def test_wan_default_lora_from_config_unless_turned_off(comfy):
    from minillama import config
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    st(comfy.models_dir() / "loras" / "wan22_5b_cinematic_v2.safetensors", WAN5_LORA)
    st(comfy.models_dir() / "loras" / "xl_style.safetensors", SDXL_LORA)
    names = lambda wf: [v["inputs"]["lora_name"] for v in wf.values() if "Lora" in v["class_type"]]
    assert comfy.DEFAULT_LORAS == {}
    assert names(comfy.build_workflow("wan5b", "x")) == []
    config.update(default_loras={"wan5b": ["cinematic"]})
    assert names(comfy.build_workflow("wan5b", "x")) == ["wan22_5b_cinematic_v2.safetensors"]
    assert names(comfy.build_workflow("wan5b", "x", loras=())) == []
    assert names(comfy.build_workflow("xl", "x")) == []  # Wan LoRA never lands on SDXL


def test_ltxv_t2v_and_i2v_workflows(comfy):
    _model(comfy, "diffusion_models", "ltxv_2b.safetensors", LTXV)
    ms = {m["name"]: m for m in comfy.list_models()}
    assert ms["ltxv_2b"]["family"] == "ltxv" and ms["ltxv_2b"]["kind"] == "video"
    t2v = comfy.build_workflow("ltxv_2b", "ocean waves at sunset", frames=50, fps=25, seed=7)
    i2v = comfy.build_workflow("ltxv_2b", "ocean waves at sunset", image="start.png", frames=50, fps=25, seed=7)
    assert {"UNETLoader", "CLIPLoader", "VAELoader", "ModelSamplingLTXV", "LTXVConditioning",
            "EmptyLTXVLatentVideo", "KSampler", "VAEDecode", "CreateVideo", "SaveVideo"} <= _types(t2v)
    assert "LoadImage" not in _types(t2v)
    assert {"LoadImage", "LTXVImgToVideo", "LTXVConditioning", "SaveVideo"} <= _types(i2v)
    assert "EmptyLTXVLatentVideo" not in _types(i2v)
    lat = next(v for v in t2v.values() if v["class_type"] == "EmptyLTXVLatentVideo")["inputs"]
    assert (lat["length"] - 1) % 8 == 0
    for wf in (t2v, i2v):
        for n in wf.values():
            for v in n["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                    assert str(v[0]) in wf


def test_place_on_helper_clip_only_by_default(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    wf = comfy.place_on_helper(comfy.build_workflow("xl", "x"))
    t = [v["class_type"] for v in wf.values()]
    assert "SelectCLIPDevice" in t and "SelectVAEDevice" not in t


def test_upscale_size_keeps_aspect_and_even():
    from minillama import comfy as c
    assert c.upscale_size(1280, 704, 1080) == (1964, 1080)
    assert c.upscale_size(704, 1280, 1080) == (1080, 1964)
    assert c.upscale_size(960, 960, 1080) == (1080, 1080)


def _seedvr2_files(comfy):
    st(comfy.models_dir() / "diffusion_models" / "seedvr2_3b_fp16.safetensors", {"x": [1]}, pad=50_000_001)
    (comfy.models_dir() / "vae" / "seedvr2_ema_vae_fp16.safetensors").write_bytes(b"x")


def test_wan_upscale_to_1080_adds_seedvr2(comfy):
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    _seedvr2_files(comfy)
    assert [m["name"] for m in comfy.list_models()] == ["wan5b"]  # the upscaler is not a generator
    plain = comfy.build_workflow("wan5b", "x", loras=())
    assert "SeedVR2Preprocess" not in _types(plain)
    wf = comfy.build_workflow("wan5b", "x", loras=(), upscale_to=1080)
    t = _types(wf)
    for n in ("SeedVR2Preprocess", "SeedVR2Conditioning", "SeedVR2TemporalChunk", "SeedVR2TemporalMerge",
              "SeedVR2PostProcessing", "VAEEncodeTiled", "VAEDecodeTiled"):
        assert n in t
    sc = next(v for v in wf.values() if v["class_type"] == "ImageScale")["inputs"]
    assert (sc["width"], sc["height"]) == (1964, 1080)
    vid = next(v for v in wf.values() if v["class_type"] == "CreateVideo")["inputs"]
    assert wf[vid["images"][0]]["class_type"] == "SeedVR2PostProcessing"
    unets = [v["inputs"]["unet_name"] for v in wf.values() if v["class_type"] == "UNETLoader"]
    assert unets == ["wan5b.safetensors", "seedvr2_3b_fp16.safetensors"]
    for v in wf.values():
        for x in v["inputs"].values():
            if isinstance(x, list) and len(x) == 2 and isinstance(x[0], str):
                assert x[0] in wf


def test_upscale_without_seedvr2_model_says_what_to_run(comfy):
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    with pytest.raises(RuntimeError, match="SeedVR2 model and VAE"):
        comfy.build_workflow("wan5b", "x", loras=(), upscale_to=1080)


def test_generate_stays_on_main_gpu_by_default(comfy, monkeypatch):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    sent = []
    monkeypatch.setattr(comfy, "start", lambda p=None: None)
    monkeypatch.setattr(comfy, "gpu_count", lambda: 2)

    class R:
        status_code = 200
        def json(self):
            return {"prompt_id": "p"}
    def post(url, json=None, timeout=0):
        sent.append(json["prompt"])
        return R()
    def get(url, timeout=0):
        return types.SimpleNamespace(json=lambda: {"p": {"status": {"completed": True}, "outputs": {}}})
    monkeypatch.setattr(comfy.requests, "post", post)
    monkeypatch.setattr(comfy.requests, "get", get)
    comfy.generate("xl", "x")
    assert "SelectCLIPDevice" not in _types(sent[0])
    comfy.generate("xl", "x", helper_gpu=True)
    assert "SelectCLIPDevice" in _types(sent[1])


@pytest.mark.parametrize("fam,aspect,size", [
    ("wan5b", "16:9", (1280, 704)), ("wan5b", "9:16", (704, 1280)), ("wan5b", "1:1", (768, 768)),
    ("sdxl", "1:1", (1024, 1024)), ("sdxl", "16:9", (1344, 768)), ("sdxl", "auto", (832, 1216)),
])
def test_size_for_presets(fam, aspect, size):
    from minillama import comfy as c
    assert c.size_for(fam, aspect) == size


def test_size_for_auto_follows_image_and_rejects_junk():
    from minillama import comfy as c
    assert c.size_for("wan5b", "auto", (1080, 1920)) == (704, 1280)  # phone portrait photo
    w, h = c.size_for("sdxl", "auto", (4000, 3000))
    assert w % 64 == 0 and h % 64 == 0 and abs(w / h - 4 / 3) < 0.1
    w21, h21 = c.size_for("sdxl", "21:9")
    assert w21 % 64 == 0 and h21 % 64 == 0 and w21 > h21
    with pytest.raises(ValueError):
        c.size_for("sdxl", "not-an-aspect")


def test_wan_i2v_auto_aspect_from_uploaded_image(comfy, monkeypatch, tmp_path):
    from PIL import Image
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    pic = tmp_path / "portrait.png"
    Image.new("RGB", (720, 1280)).save(pic)
    sent = []
    monkeypatch.setattr(comfy, "start", lambda p=None: None)
    monkeypatch.setattr(comfy, "gpu_count", lambda: 1)
    monkeypatch.setattr(comfy, "_upload", lambda p: "portrait.png")
    monkeypatch.setattr(comfy.requests, "post", lambda url, json=None, timeout=0: (
        sent.append(json["prompt"]), types.SimpleNamespace(status_code=200, json=lambda: {"prompt_id": "p"}))[1])
    monkeypatch.setattr(comfy.requests, "get", lambda url, timeout=0: types.SimpleNamespace(
        json=lambda: {"p": {"status": {"completed": True}, "outputs": {}}}))
    comfy.generate("wan5b", "x", image=pic, loras=())
    lat = next(v for v in sent[0].values() if v["class_type"] == "Wan22ImageToVideoLatent")["inputs"]
    assert (lat["width"], lat["height"]) == (704, 1280)
    comfy.generate("wan5b", "x", image=pic, loras=(), aspect="16:9")
    lat = next(v for v in sent[1].values() if v["class_type"] == "Wan22ImageToVideoLatent")["inputs"]
    assert (lat["width"], lat["height"]) == (1280, 704)


def test_custom_sizes_any_value_snaps_to_latent_grid(comfy):
    _model(comfy, "checkpoints", "xl.safetensors", SDXL)
    _model(comfy, "diffusion_models", "wan5b.safetensors", WAN5)
    lat = lambda wf, cls: next(v for v in wf.values() if v["class_type"] == cls)["inputs"]
    l = lat(comfy.build_workflow("xl", "x", width=1000, height=1501), "EmptyLatentImage")
    assert (l["width"], l["height"]) == (1000, 1504)
    l = lat(comfy.build_workflow("wan5b", "x", loras=(), width=1000, height=563), "Wan22ImageToVideoLatent")
    assert (l["width"], l["height"]) == (992, 576)
