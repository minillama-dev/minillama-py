"""Tests for YuE2 music generation, HTTP Range media serving, and revamped dashboard UI."""
from __future__ import annotations

import http.client
import json
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from minillama import comfy, media, server


def _write_fake_safetensors(path: Path, tensors: dict, metadata: dict | None = None) -> Path:
    header = dict(tensors)
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 64)
    return path


def test_detect_family_and_build_workflow_yue2(tmp_path):
    ckpt = _write_fake_safetensors(
        tmp_path / "yue2_3b_bf16.safetensors",
        {"vae.decoder.layers.0.bias": {"shape": [1]}},
        {"yue2_format": "1", "source": "m-a-p/YuE2-3B"},
    )
    assert comfy.detect_family(ckpt) == "yue2"

    model_entry = {
        "name": "yue2_3b_bf16",
        "file": "yue2_3b_bf16.safetensors",
        "dir": "checkpoints",
        "path": str(ckpt),
        "family": "yue2",
        "kind": "music",
        "gb": 7.8,
    }
    wf = comfy.build_workflow(
        model_entry,
        "English, indie pop, warm female vocal, 96 BPM",
        lyrics="[Verse]\nHello world",
        planning="full",
        duration=90,
        steps=24,
        seed=42,
        audio_format="mp3",
    )
    types = [n["class_type"] for n in wf.values()]
    assert types == [
        "CheckpointLoaderSimple",
        "YuE2GenerateABC",
        "YuE2GenerateMusic",
        "ConditioningZeroOut",
        "EmptyYuE2LatentAudio",
        "KSampler",
        "VAEDecodeAudio",
        "SaveAudioMP3",
    ]
    ks = next(n for n in wf.values() if n["class_type"] == "KSampler")
    assert ks["inputs"]["steps"] == 24
    assert ks["inputs"]["sampler_name"] == "dpm_2"
    assert ks["inputs"]["scheduler"] == "sgm_uniform"

    # Direct mode (planning="off") skips YuE2GenerateABC and supports FLAC
    wf_off = comfy.build_workflow(
        model_entry,
        "Instrumental, synthwave",
        planning="off",
        audio_format="flac",
        seed=7,
    )
    types_off = [n["class_type"] for n in wf_off.values()]
    assert "YuE2GenerateABC" not in types_off
    assert "SaveAudio" in types_off


def test_yue2_music_cover_workflow_and_upload_audio(tmp_path, monkeypatch):
    import pytest
    md = tmp_path / "models"
    (md / "audio_encoders").mkdir(parents=True)
    monkeypatch.setattr(comfy, "models_dir", lambda: md)
    monkeypatch.setattr(comfy, "_extra_dirs", lambda: {})

    ckpt = _write_fake_safetensors(
        tmp_path / "yue2_3b_bf16.safetensors",
        {"vae.decoder.layers.0.bias": {"shape": [1]}},
        {"yue2_format": "1", "source": "m-a-p/YuE2-3B"},
    )
    model_entry = {
        "name": "yue2_3b_bf16",
        "file": "yue2_3b_bf16.safetensors",
        "dir": "checkpoints",
        "path": str(ckpt),
        "family": "yue2",
        "kind": "music",
        "gb": 7.8,
    }

    # Missing SheetSage2 encoder raises a clear error
    with pytest.raises(RuntimeError, match="SheetSage2"):
        comfy.build_workflow(model_entry, "Jazz cover", audio="orig.mp3", seed=9)

    (md / "audio_encoders" / "sheetsage2_bf16.safetensors").write_bytes(b"x")
    wf = comfy.build_workflow(
        model_entry,
        "Acoustic jazz cover, upright bass, brushed drums",
        lyrics="[Verse]\nSinging along",
        audio="orig.mp3",
        duration=180,
        seed=9,
    )
    types = [n["class_type"] for n in wf.values()]
    assert types == [
        "CheckpointLoaderSimple",
        "LoadAudio",
        "AudioEncoderLoader",
        "SheetSage2AudioToABC",
        "YuE2GenerateMusic",
        "ConditioningZeroOut",
        "EmptyYuE2LatentAudio",
        "KSampler",
        "VAEDecodeAudio",
        "SaveAudioMP3",
    ]
    assert "YuE2GenerateABC" not in types
    la = next(n for n in wf.values() if n["class_type"] == "LoadAudio")
    ae = next(n for n in wf.values() if n["class_type"] == "AudioEncoderLoader")
    ss = next(n for n in wf.values() if n["class_type"] == "SheetSage2AudioToABC")
    gen = next(n for n in wf.values() if n["class_type"] == "YuE2GenerateMusic")
    assert la["inputs"]["audio"] == "orig.mp3"
    assert ae["inputs"]["audio_encoder_name"] == "sheetsage2_bf16.safetensors"
    assert ss["inputs"]["mode"] == "melody"
    assert gen["inputs"]["mode"] == "melody"
    assert isinstance(gen["inputs"]["abc"], list) and wf[gen["inputs"]["abc"][0]]["class_type"] == "SheetSage2AudioToABC"
    for n in wf.values():
        for v in n["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                assert str(v[0]) in wf

    # Verify _upload_audio posts to ComfyUI /upload/image and generate() passes audio
    ref_audio = tmp_path / "song.mp3"
    ref_audio.write_bytes(b"ID3" + b"\x00" * 32)
    uploaded_urls = []
    sent_prompts = []

    class Resp:
        status_code = 200
        def raise_for_status(self):
            return None
        def json(self):
            return {"name": "song.mp3", "subfolder": ""}

    def fake_post(u, files=None, data=None, json=None, timeout=0):
        if u.endswith("/upload/image"):
            uploaded_urls.append(u)
            return Resp()
        sent_prompts.append(json["prompt"])
        return SimpleNamespace(status_code=200, json=lambda: {"prompt_id": "p1"})

    monkeypatch.setattr(comfy, "start", lambda p=None: None)
    monkeypatch.setattr(comfy, "_find", lambda name: model_entry)
    monkeypatch.setattr(comfy.requests, "post", fake_post)
    monkeypatch.setattr(comfy.requests, "get", lambda u, timeout=0: SimpleNamespace(
        json=lambda: {"p1": {"status": {"completed": True}, "outputs": {}}}
    ))
    comfy.generate("yue2_3b_bf16", "Jazz cover", audio=ref_audio)
    assert len(uploaded_urls) == 1 and uploaded_urls[0].endswith("/upload/image")
    assert any(n["class_type"] == "SheetSage2AudioToABC" for n in sent_prompts[0].values())


def test_acestep_10_and_15_workflows(tmp_path, monkeypatch):
    md = tmp_path / "models"
    for d in ("checkpoints", "diffusion_models", "text_encoders", "vae"):
        (md / d).mkdir(parents=True)
    monkeypatch.setattr(comfy, "models_dir", lambda: md)
    monkeypatch.setattr(comfy, "_extra_dirs", lambda: {})

    ace10 = _write_fake_safetensors(
        md / "checkpoints" / "ace_step_v1.safetensors",
        {"genre_embedder.weight": {"shape": [128, 2560]}},
    )
    ace15 = _write_fake_safetensors(
        md / "diffusion_models" / "acestep_v1.5_turbo.safetensors",
        {"encoder.lyric_encoder.layers.0.input_layernorm.weight": {"shape": [1024]}},
    )
    assert comfy.detect_family(ace10) == "acestep"
    assert comfy.detect_family(ace15) == "acestep"

    wf10 = comfy.build_workflow(
        {"name": "ace_step_v1", "file": "ace_step_v1.safetensors", "dir": "checkpoints", "path": str(ace10), "family": "acestep", "kind": "music"},
        "synth pop, upbeat",
        lyrics="[Chorus]\nDancing all night",
        duration=60,
        seed=5,
    )
    t10 = {n["class_type"] for n in wf10.values()}
    assert {"CheckpointLoaderSimple", "TextEncodeAceStepAudio", "EmptyAceStepLatentAudio", "KSampler", "VAEDecodeAudio", "SaveAudioMP3"} <= t10

    wf15 = comfy.build_workflow(
        {"name": "acestep_v1.5_turbo", "file": "acestep_v1.5_turbo.safetensors", "dir": "diffusion_models", "path": str(ace15), "family": "acestep", "kind": "music"},
        "rock anthem, electric guitar",
        lyrics="[Verse]\nRise up",
        audio="ref.mp3",
        duration=90,
        bpm=140,
        seed=11,
    )
    t15 = {n["class_type"] for n in wf15.values()}
    assert {"UNETLoader", "DualCLIPLoader", "VAELoader", "ModelSamplingAuraFlow",
            "TextEncodeAceStepAudio1.5", "LoadAudio", "VAEEncodeAudio", "ReferenceTimbreAudio",
            "EmptyAceStep1.5LatentAudio", "KSampler", "VAEDecodeAudio", "SaveAudioMP3"} <= t15
    ks15 = next(n for n in wf15.values() if n["class_type"] == "KSampler")["inputs"]
    assert ks15["steps"] == 8
    for wf in (wf10, wf15):
        for n in wf.values():
            for v in n["inputs"].values():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                    assert str(v[0]) in wf


def test_audio_upload_and_music_cover_job(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    samples = [
        ("track.mp3", b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 16, ".mp3"),
        ("loop.wav", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16, ".wav"),
        ("lossless.flac", b"fLaC\x00\x00\x00\x22" + b"\x00" * 16, ".flac"),
        ("vorbis.ogg", b"OggS\x00\x02" + b"\x00" * 20, ".ogg"),
        ("voice.opus", b"OggS\x00\x02" + b"\x00" * 20 + b"OpusHead", ".opus"),
        ("apple.m4a", b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 16, ".m4a"),
        ("clip.webm", b"\x1a\x45\xdf\xa3" + b"\x00" * 20, ".webm"),
    ]
    uploaded_id = None
    for fname, raw, ext in samples:
        info = media.save_audio_upload_bytes(raw, r"..\..\evil\\" + fname)
        dest = media.get_upload(info["id"])
        assert dest.is_file() and dest.suffix == ext
        assert dest.resolve().parent == media.uploads_dir().resolve()
        assert ".." not in info["filename"] and "\\" not in info["filename"] and "/" not in info["filename"]
        if ext == ".mp3":
            uploaded_id = info["id"]

    with pytest.raises(media.UnsupportedAudio):
        media.save_audio_upload_bytes(b"MZ" + b"\x00" * 40, "evil.mp3")
    with pytest.raises(ValueError, match="50 MB"):
        media.save_audio_upload_bytes(b"ID3" + b"\x00" * (media.MAX_AUDIO_UPLOAD + 1), "huge.mp3")

    # Music cover job passes resolved audio path to comfy.generate
    seen = []
    out_mp3 = tmp_path / "cover.mp3"
    out_mp3.write_bytes(b"ID3" + b"\x00" * 32)
    monkeypatch.setattr(server, "unload_for_load", lambda mgr, *, incoming, llm_lock_held=False: {})
    fake_comfy = SimpleNamespace(
        installed=lambda: True,
        running=lambda: True,
        list_models=lambda: [{"name": "yue2_3b_bf16", "file": "yue2_3b_bf16.safetensors", "family": "yue2", "kind": "music", "gb": 7.8}],
        loras=lambda family=None: [],
        default_loras=lambda family: [],
        build_workflow=comfy.build_workflow,
        generate=lambda model, prompt, **kw: seen.append(kw) or [out_mp3],
    )
    monkeypatch.setattr(media, "_comfy", lambda: fake_comfy)

    job = media.start_job(None, {
        "type": "music",
        "mode": "cover",
        "prompt": "Lo-fi acoustic cover",
        "audio_id": uploaded_id,
    })
    assert job["cover"] is True
    deadline = time.time() + 5
    while time.time() < deadline:
        cur = media.get_job(job["id"])
        if cur and cur["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    cur = media.get_job(job["id"])
    assert cur and cur["status"] == "done", cur
    assert seen and Path(seen[0]["audio"]) == media.get_upload(uploaded_id)


def test_music_job_and_range_audio_serving(tmp_path, monkeypatch):
    audio_file = tmp_path / "track.mp3"
    payload_bytes = b"ID3" + bytes(range(256)) * 4
    audio_file.write_bytes(payload_bytes)

    unloaded = []
    monkeypatch.setattr(server, "unload_for_load", lambda mgr, *, incoming, llm_lock_held=False: unloaded.append(incoming) or {})

    fake_comfy = SimpleNamespace(
        installed=lambda: True,
        running=lambda: True,
        list_models=lambda: [{"name": "yue2_3b_bf16", "file": "yue2_3b_bf16.safetensors", "family": "yue2", "kind": "music", "gb": 7.8}],
        loras=lambda family=None: [],
        default_loras=lambda family: [],
        build_workflow=comfy.build_workflow,
        generate=lambda model, prompt, **kw: [audio_file],
    )
    monkeypatch.setattr(media, "_comfy", lambda: fake_comfy)

    job = media.start_job(None, {
        "type": "music",
        "prompt": "Lo-fi chill beat",
        "lyrics": "",
        "planning": "full",
        "duration": 60,
    })
    deadline = time.time() + 5
    while time.time() < deadline:
        cur = media.get_job(job["id"])
        if cur and cur["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    cur = media.get_job(job["id"])
    assert cur is not None and cur["status"] == "done"
    assert unloaded == ["music"]

    # Serve via HTTP and verify audio MIME type + HTTP Range (206) for mobile playback
    class StubMgr:
        def ps(self):
            return {"running": False, "state": "idle", "model": None}

    port = server.free_port()
    httpd = server.make_server(StubMgr(), "127.0.0.1", port)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", f"/api/media/jobs/{job['id']}/files/0")
        res = conn.getresponse()
        body = res.read()
        assert res.status == 200
        assert res.getheader("Content-Type") == "audio/mpeg"
        assert res.getheader("Accept-Ranges") == "bytes"
        assert body == payload_bytes
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", f"/api/media/jobs/{job['id']}/files/0", headers={"Range": "bytes=0-15"})
        res = conn.getresponse()
        part = res.read()
        assert res.status == 206
        assert res.getheader("Content-Range") == f"bytes 0-15/{len(payload_bytes)}"
        assert part == payload_bytes[:16]
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_dashboard_includes_music_studio_and_chat_features():
    html = (Path(__file__).parents[1] / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for needle in (
        "view-music",
        "music-generate",
        "music-lyrics",
        "music-duration",
        "model-picker",
        "chat-history",
        "renderMarkdown",
        "splitThinking",
        "theme-toggle",
        "await api('/healthz')",
        "await api('/minillama/ps')",
        "Promise.allSettled",
        "Connected ·",
        "refreshAll",
    ):
        assert needle in html, f"missing {needle} in dashboard.html"


def _start_stub_server():
    class StubMgr:
        info = None

        def ps(self):
            return {"running": False, "state": "idle", "model": None}

    port = server.free_port()
    httpd = server.make_server(StubMgr(), "127.0.0.1", port)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def _http_req(port: int, method: str, path: str, body=None, headers: dict | None = None):
    hdrs = dict(headers or {})
    raw = None
    if isinstance(body, (dict, list)):
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=raw, headers=hdrs)
        res = conn.getresponse()
        data = res.read()
        return res.status, dict(res.getheaders()), data
    finally:
        conn.close()


def test_pwa_routes_and_lan_pairing_flow(tmp_path, monkeypatch):
    import email
    from minillama import config, lan

    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setattr(lan, "firewall_apply", lambda port=None: {"ok": True, "present": True, "error": None})
    monkeypatch.setattr(lan, "firewall_remove", lambda: {"ok": True, "present": False, "error": None})
    monkeypatch.setattr(lan, "firewall_present", lambda: False)
    monkeypatch.setattr(lan, "lan_ipv4", lambda: "192.168.1.50")
    lan._reset_pairing_state()
    config.save(config.default_config())

    # Non-loopback _authorize checks: LAN off -> 403 even on PWA/pair; LAN on -> PWA/pair allowed, / needs token.
    def _stub_handler(path: str, command: str = "GET", ip: str = "192.168.1.20"):
        h = object.__new__(server.Handler)
        h.path = path
        h.command = command
        msg = email.message.Message()
        msg["Host"] = "192.168.1.50:11434"
        h.headers = msg
        h.client_address = (ip, 12345)
        h._set_cookie = None
        h.errs = []
        h._err = lambda code, m: h.errs.append((code, m))
        return h

    for path, cmd in (("/manifest.json", "GET"), ("/sw.js", "GET"), ("/minillama/lan/pair", "POST")):
        h = _stub_handler(path, cmd)
        assert server.Handler._authorize(h) is False
        assert h.errs[0][0] == 403

    httpd, port = _start_stub_server()
    try:
        # Enable LAN via control endpoint
        st, _, raw = _http_req(port, "POST", "/minillama/lan", {"enabled": True}, headers={"X-MiniLlama": "1"})
        assert st == 200
        lan_info = json.loads(raw)
        assert lan_info["enabled"] is True

        for path, cmd in (
            ("/manifest.json", "GET"),
            ("/sw.js", "GET"),
            ("/assets/minillama.png", "GET"),
            ("/healthz", "GET"),
            ("/minillama/lan/pair", "POST"),
        ):
            h = _stub_handler(path, cmd)
            assert server.Handler._authorize(h) is True

        h_root = _stub_handler("/", "GET")
        assert server.Handler._authorize(h_root) is False
        assert h_root.errs[0][0] == 401

        # PWA assets
        st, hdrs, raw = _http_req(port, "GET", "/manifest.json")
        assert st == 200
        assert hdrs.get("Content-Type") == "application/manifest+json"
        assert json.loads(raw)["short_name"] == "MiniLlama"

        st, hdrs, raw = _http_req(port, "GET", "/sw.js")
        assert st == 200
        assert hdrs.get("Content-Type") == "application/javascript"
        assert hdrs.get("Service-Worker-Allowed") == "/"
        assert b"minillama-shell" in raw

        # Get pairing code (control-guarded), fail bad code, succeed good code, rotate mode
        st, _, raw = _http_req(port, "GET", "/minillama/lan/code?refresh=1", headers={"X-MiniLlama": "1"})
        assert st == 200
        code = json.loads(raw)["code"]
        assert len(code) == 6 and code.isdigit()

        st, _, raw = _http_req(port, "POST", "/minillama/lan/pair", {"code": "000000"})
        assert st == 401
        err_obj = json.loads(raw)
        assert err_obj["message"] == "Invalid or expired pairing code"
        assert err_obj["error"]["message"] == "Invalid or expired pairing code"

        st, hdrs, raw = _http_req(port, "POST", "/minillama/lan/pair", {"code": code})
        assert st == 200
        pair_res = json.loads(raw)
        assert pair_res["ok"] is True
        assert pair_res["rotation"] == "daily"
        assert lan.COOKIE_NAME in (hdrs.get("Set-Cookie") or "")

        # Update rotation mode standalone
        st, _, raw = _http_req(port, "POST", "/minillama/lan", {"rotation": "manual"}, headers={"X-MiniLlama": "1"})
        assert st == 200
        assert json.loads(raw)["rotation"] == "manual"
        assert json.loads(raw)["token_expires_at"] is None
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_audio_upload_and_gallery_http_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    out_dir = tmp_path / "outputs"
    out_dir.mkdir(parents=True)
    img_path = out_dir / "pic.png"
    vid_path = out_dir / "clip.mp4"
    mus_path = out_dir / "song.mp3"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
    mus_path.write_bytes(b"ID3" + b"\x00" * 32)

    monkeypatch.setattr(comfy, "output_dir", lambda: out_dir)
    monkeypatch.setattr(comfy, "home", lambda: tmp_path / "missing_comfy")

    httpd, port = _start_stub_server()
    try:
        # Multipart upload audio
        boundary = "----MiniLlamaAudioBoundary"
        mp3_bytes = b"ID3\x03\x00" + b"\x11" * 48
        multipart_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="vocal.mp3"\r\n'
            f"Content-Type: audio/mpeg\r\n\r\n"
        ).encode("utf-8") + mp3_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        st, _, raw = _http_req(
            port,
            "POST",
            "/api/media/upload-audio",
            body=multipart_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert st == 201
        uploaded = json.loads(raw)
        assert uploaded["kind"] == "audio"

        st, hdrs, raw = _http_req(port, "GET", uploaded["url"])
        assert st == 200
        assert hdrs.get("Content-Type") == "audio/mpeg"
        assert hdrs.get("Accept-Ranges") == "bytes"
        assert raw == mp3_bytes

        # Gallery list & filter
        st, _, raw = _http_req(port, "GET", "/api/media/gallery")
        assert st == 200
        items = json.loads(raw)["items"]
        assert {it["name"] for it in items} == {"pic.png", "clip.mp4", "song.mp3"}

        st, _, raw = _http_req(port, "GET", "/api/media/gallery?kind=music")
        assert st == 200
        music_items = json.loads(raw)["items"]
        assert len(music_items) == 1 and music_items[0]["name"] == "song.mp3"

        # Serve gallery file
        song_id = music_items[0]["id"]
        st, hdrs, raw = _http_req(port, "GET", f"/api/media/gallery/{song_id}")
        assert st == 200
        assert hdrs.get("Content-Type") == "audio/mpeg"
        assert raw == mus_path.read_bytes()

        # Delete gallery file (control-guarded)
        st, _, raw = _http_req(port, "DELETE", f"/api/media/gallery/{song_id}", headers={"X-MiniLlama": "1"})
        assert st == 200
        assert json.loads(raw)["deleted"] is True
        assert not mus_path.exists()

        st, _, _ = _http_req(port, "GET", f"/api/media/gallery/{song_id}")
        assert st == 404

        st, _, _ = _http_req(port, "DELETE", "/api/media", headers={"X-MiniLlama": "1"})
        assert st == 405
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_engines_all_puller_websearch_and_openai_images(tmp_path, monkeypatch):
    from minillama import engines, puller, websearch

    monkeypatch.setattr(
        engines,
        "all_status",
        lambda online=False: [{"id": "comfyui", "installed": True, "online": online}],
    )
    monkeypatch.setattr(engines, "auto_update_mode", lambda: "check")
    monkeypatch.setattr(engines, "set_auto_update", lambda mode: mode)
    monkeypatch.setattr(engines, "start_update", lambda eid: {"state": "running", "current_engine": eid, "progress": 0})
    monkeypatch.setattr(engines, "update_state", lambda: {"state": "done", "progress": 100})

    monkeypatch.setattr(puller, "start_pull", lambda spec, mmproj=True: {"state": "running", "spec": spec, "mmproj": mmproj})
    monkeypatch.setattr(puller, "pull_status", lambda: {"state": "done", "spec": "org/repo:Q4_K_M", "progress": 100})

    sample_ddg_html = """
    <html><body>
      <div class="result">
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example &amp; Docs</a>
        <a class="result__snippet">Fast <b>local</b> inference guide.</a>
      </div>
    </body></html>
    """
    monkeypatch.setattr(
        websearch.requests,
        "post",
        lambda url, data=None, headers=None, timeout=0: SimpleNamespace(
            text=sample_ddg_html,
            raise_for_status=lambda: None,
        ),
    )

    out_png = tmp_path / "gen.png"
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\xab" * 40
    out_png.write_bytes(png_bytes)

    seen_bodies = []

    def fake_start_job(mgr, body):
        seen_bodies.append(body)
        return {"id": "job123", "status": "queued", "files": []}

    monkeypatch.setattr(media, "start_job", fake_start_job)
    monkeypatch.setattr(
        media,
        "get_job",
        lambda jid: {"id": jid, "status": "done", "files": [str(out_png)]},
    )

    httpd, port = _start_stub_server()
    try:
        # Engines all + update + auto-update
        st, _, raw = _http_req(port, "GET", "/minillama/engines/all?online=1", headers={"X-MiniLlama": "1"})
        assert st == 200
        eng_payload = json.loads(raw)
        assert eng_payload["engines"][0]["online"] is True
        assert eng_payload["auto_update"] == "check"
        assert eng_payload["update"]["state"] == "done"

        st, _, raw = _http_req(port, "POST", "/minillama/engines/update", {"engine": "all"}, headers={"X-MiniLlama": "1"})
        assert st == 202
        assert json.loads(raw)["current_engine"] == "all"

        st, _, raw = _http_req(port, "GET", "/minillama/engines/update-status", headers={"X-MiniLlama": "1"})
        assert st == 200 and json.loads(raw)["state"] == "done"

        st, _, raw = _http_req(port, "POST", "/minillama/engines/auto-update", {"mode": "auto"}, headers={"X-MiniLlama": "1"})
        assert st == 200 and json.loads(raw)["mode"] == "auto"

        # Model puller
        st, _, raw = _http_req(
            port,
            "POST",
            "/minillama/models/pull",
            {"spec": "org/repo:Q4_K_M", "mmproj": False},
            headers={"X-MiniLlama": "1"},
        )
        assert st == 202
        assert json.loads(raw) == {"state": "running", "spec": "org/repo:Q4_K_M", "mmproj": False}

        st, _, raw = _http_req(port, "GET", "/minillama/models/pull-status", headers={"X-MiniLlama": "1"})
        assert st == 200 and json.loads(raw)["state"] == "done"

        # Web search
        st, _, _ = _http_req(port, "POST", "/minillama/web-search", {"query": "   "}, headers={"X-MiniLlama": "1"})
        assert st == 400

        st, _, raw = _http_req(
            port,
            "POST",
            "/minillama/web-search",
            {"query": "minillama local ai", "max_results": 3},
            headers={"X-MiniLlama": "1"},
        )
        assert st == 200
        ws_data = json.loads(raw)
        assert ws_data["query"] == "minillama local ai"
        assert ws_data["results"] == [{
            "title": "Example & Docs",
            "url": "https://example.com/docs",
            "snippet": "Fast local inference guide.",
        }]

        # OpenAI /v1/images/generations
        st, _, raw = _http_req(
            port,
            "POST",
            "/v1/images/generations",
            {"prompt": "sunset over mountains", "size": "512x512", "response_format": "b64_json"},
        )
        assert st == 200
        import base64
        img_res = json.loads(raw)
        assert isinstance(img_res["created"], int)
        assert base64.b64decode(img_res["data"][0]["b64_json"]) == png_bytes
        assert seen_bodies[0]["params"] == {"width": 512, "height": 512}

        st, _, raw = _http_req(
            port,
            "POST",
            "/v1/images/generations",
            {"prompt": "sunset over mountains", "response_format": "url"},
        )
        assert st == 200
        assert json.loads(raw)["data"] == [{"url": "/api/media/jobs/job123/files/0"}]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_pwa_cross_browser_installability():
    from PIL import Image

    assets = Path(__file__).parents[1] / "minillama" / "assets"
    manifest = json.loads((assets / "manifest.json").read_text("utf-8"))
    assert manifest["id"] == "/"
    assert manifest["display"] == "standalone"
    assert manifest["start_url"].startswith("/")
    icons = manifest["icons"]
    assert any(i["sizes"] == "192x192" and i["purpose"] == "any" for i in icons)
    assert any(i["sizes"] == "512x512" and i["purpose"] == "any" for i in icons)
    assert any(i["sizes"] == "512x512" and i["purpose"] == "maskable" for i in icons)
    for icon in icons:
        fname = icon["src"].rsplit("/", 1)[-1]
        im = Image.open(assets / fname)
        w, h = map(int, icon["sizes"].split("x"))
        assert im.size == (w, h), f"{fname} size {im.size} != {w}x{h}"

    apple = Image.open(assets / "apple-touch-icon.png")
    assert apple.size == (180, 180) and apple.mode == "RGB"

    html = (assets / "dashboard.html").read_text("utf-8")
    for needle in ("apple-touch-icon", "apple-mobile-web-app-capable", "beforeinstallprompt", "pwa-install-btn"):
        assert needle in html

    class StubMgr:
        def ps(self):
            return {"running": False, "state": "idle", "model": None}

    port = server.free_port()
    httpd = server.make_server(StubMgr(), "127.0.0.1", port)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        for path, expected_ct in (
            ("/manifest.json", "application/manifest+json"),
            ("/sw.js", "application/javascript"),
            ("/favicon.ico", "image/x-icon"),
            ("/apple-touch-icon.png", "image/png"),
            ("/assets/icon-192.png", "image/png"),
            ("/assets/icon-512.png", "image/png"),
            ("/assets/icon-maskable-512.png", "image/png"),
            ("/api/recommendations?vram_gb=8", "application/json"),
        ):
            st, hdrs, body = _http_req(port, "GET", path)
            assert st == 200, f"{path} returned {st}"
            assert expected_ct in (hdrs.get("Content-Type") or "")
            assert len(body) > 50
            if path in ("/manifest.json", "/sw.js"):
                assert "no-cache" in (hdrs.get("Cache-Control") or "")
            if path == "/sw.js":
                assert hdrs.get("Service-Worker-Allowed") == "/"
            if path.startswith("/api/recommendations"):
                rec = json.loads(body)
                assert rec["ok"] is True
                assert rec["hardware"]["budget_gb"] == 8.0
                assert all(item["est_gb"] <= 8.0 for item in rec["llm"])
                assert len(rec["image"]) >= 1 and len(rec["music"]) >= 1 and len(rec["video"]) >= 1
    finally:
        httpd.shutdown()
        httpd.server_close()

    for wizard_marker in ("onboarding-modal", "ob-user-name-input", "ob-llm-grid", "ob-media-grid", "sb-more-popover", "chat-plus-popover", "ob-rec-target-seg", "requestPhoneRecommendations"):
        assert wizard_marker in html, f"missing {wizard_marker}"
    # Ensure WebView JS never calls external huggingface.co directly (prevents leaking browser/phone User-Agent)
    script_body = html.split("<script>", 1)[1]
    assert "fetch('https://huggingface.co" not in script_body and 'fetch("https://huggingface.co' not in script_body


def test_recommendations_strictly_checks_available_free_vram(monkeypatch):
    from minillama import hw, recommendations

    # Simulate a 16 GB GPU where 13 GB is currently in use and only 3072 MB (3.0 GB) is FREE right now
    monkeypatch.setattr(
        hw,
        "detect_gpus",
        lambda fresh=False: [
            {
                "index": 0,
                "vendor": "nvidia",
                "name": "Test 16GB GPU",
                "vram_mb": 16384,
                "free_mb": 3072,
                "used_mb": 13312,
                "backend": "cuda",
            }
        ],
    )
    rec = recommendations.get_recommendations(refresh=False)
    hw_out = rec["hardware"]
    assert hw_out["vram_total_gb"] == 16.0
    assert hw_out["vram_avail_gb"] == 3.0
    assert hw_out["budget_gb"] == 2.5
    assert len(rec["llm"]) >= 1
    assert all(m["est_gb"] <= 2.5 for m in rec["llm"])
    assert all(m["est_gb"] <= 2.5 for m in rec["image"])
    assert rec["music"] == []  # 3.8 GB+ music models must NOT be recommended when only 2.5 GB budget is free!


def test_recommendations_multi_gpu_aggregates_vram_and_splits_llm_vs_media(monkeypatch):
    from minillama import hw, recommendations

    # Simulate 2 discrete GPUs (16 GB with 12 GB free + 24 GB with 22 GB free) + tiny 256 MB display iGPU
    monkeypatch.setattr(
        hw,
        "detect_gpus",
        lambda fresh=False: [
            {
                "index": 0,
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 4080",
                "vram_mb": 16384,
                "free_mb": 12288,
                "used_mb": 4096,
                "backend": "cuda",
            },
            {
                "index": 1,
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 3090",
                "vram_mb": 24576,
                "free_mb": 22528,
                "used_mb": 2048,
                "backend": "cuda",
            },
            {
                "index": 2,
                "vendor": "intel",
                "name": "Integrated Display Graphics",
                "vram_mb": 256,
                "free_mb": 256,
                "used_mb": 0,
                "backend": "vulkan",
            },
        ],
    )
    rec = recommendations.get_recommendations(refresh=False)
    hw_out = rec["hardware"]
    assert hw_out["gpu_count"] == 2
    assert hw_out["multi_gpu"] is True
    assert hw_out["mode"] == "multi_gpu"
    assert hw_out["helper_gpu_available"] is True
    assert len(hw_out["gpus"]) == 2
    assert hw_out["vram_total_gb"] == 40.0
    assert hw_out["vram_avail_gb"] == 34.0
    assert hw_out["llm_budget_gb"] == 33.0
    assert hw_out["budget_gb"] == 33.0
    assert hw_out["single_gpu_vram_avail_gb"] == 22.0
    assert hw_out["media_budget_gb"] == 21.5
    assert "RTX 4080" in hw_out["gpu_name"] and "RTX 3090" in hw_out["gpu_name"]
    # 32B (20.4 GB) fits within combined 33.0 GB LLM budget, while 70B (43.5 GB) is excluded
    ids = [m["id"] for m in rec["llm"]]
    assert "Qwen/Qwen3-32B-GGUF" in ids
    assert "bartowski/Llama-3.3-70B-Instruct-GGUF" not in ids
    assert all(m["est_gb"] <= 33.0 for m in rec["llm"])
    assert all(m["est_gb"] <= 21.5 for m in rec["image"])


def test_app_updater_releases_only_and_beta_opt_in(tmp_path, monkeypatch):
    from minillama import app_updater, config

    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.json")
    fake_releases = [
        {
            "tag_name": "v0.3.0",
            "name": "MiniLlama v0.3.0 Beta Preview",
            "prerelease": False,  # Even if prerelease flag is False, "Beta" in title makes it opt-in only!
            "draft": False,
            "html_url": "https://github.com/minillama-dev/minillama-py/releases/tag/v0.3.0",
            "assets": [
                {
                    "name": "minillama-0.3.0-py3-none-any.whl",
                    "browser_download_url": "https://github.com/minillama-dev/minillama-py/releases/download/v0.3.0/minillama-0.3.0-py3-none-any.whl",
                    "size": 1024,
                }
            ],
        },
        {
            "tag_name": "v0.2.2",
            "name": "MiniLlama v0.2.2 Stable",
            "prerelease": False,
            "draft": False,
            "html_url": "https://github.com/minillama-dev/minillama-py/releases/tag/v0.2.2",
            "assets": [
                {
                    "name": "minillama-0.2.2-py3-none-any.whl",
                    "browser_download_url": "https://github.com/minillama-dev/minillama-py/releases/download/v0.2.2/minillama-0.2.2-py3-none-any.whl",
                    "size": 1024,
                }
            ],
        },
        {
            "tag_name": "v0.2.1",
            "name": "MiniLlama v0.2.1 — Overhaul",
            "prerelease": False,
            "draft": False,
            "html_url": "https://github.com/minillama-dev/minillama-py/releases/tag/v0.2.1",
            "assets": [],
        },
    ]

    # Default: beta opt-in is OFF -> v0.3.0 Beta Preview is skipped, v0.2.2 Stable is selected
    chk_stable = app_updater.check_for_updates(releases_override=fake_releases)
    assert chk_stable["ok"] is True
    assert chk_stable["include_beta"] is False
    assert chk_stable["update_available"] is True
    assert chk_stable["latest_tag"] == "v0.2.2"
    assert chk_stable["latest_is_beta"] is False
    assert chk_stable["skipped_beta_count"] == 1

    # Opt-in beta: v0.3.0 Beta Preview is now eligible
    app_updater.set_update_config(include_beta=True, auto_update="check")
    chk_beta = app_updater.check_for_updates(releases_override=fake_releases)
    assert chk_beta["ok"] is True
    assert chk_beta["include_beta"] is True
    assert chk_beta["latest_tag"] == "v0.3.0"
    assert chk_beta["latest_is_beta"] is True

    # Stable release outranks a beta of the same version number
    assert app_updater.is_newer_version("v0.2.1", "0.2.1-beta", candidate_is_beta=False) is True
    assert app_updater.is_newer_version("v0.2.1-beta", "0.2.1", candidate_is_beta=True) is False
