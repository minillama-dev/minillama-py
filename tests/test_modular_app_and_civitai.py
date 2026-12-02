"""Tests for modular installer/manager, Civitai/HF ComfyUI model puller, native Desktop App, and Android APK scaffold."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import requests

from minillama import cli, comfy, desktop_app, media_puller, modules, net, server


@pytest.fixture
def isolated_mod(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr("minillama.config.data_dir", lambda: data_dir)
    monkeypatch.setattr(comfy, "models_dir", lambda: data_dir / "comfy_models")
    monkeypatch.setattr(net, "allow", lambda host: [host])
    media_puller.reset()
    return tmp_path, data_dir


def test_modules_catalog_and_space_estimates(isolated_mod):
    rows = modules.list_modules()
    ids = [r["id"] for r in rows]
    assert ids == ["core", "llm", "comfyui", "desktop_app", "android_apk"]
    assert "vibecode" not in ids
    for r in rows:
        assert r["size_mb"] > 0
        assert r["size_label"]
    assert modules.is_installed("core") is True


def test_civitai_search_and_media_puller_routing(isolated_mod, monkeypatch):
    _, data_dir = isolated_mod

    class FakeResp:
        def __init__(self, payload):
            self._p = payload
        def raise_for_status(self):
            pass
        def json(self):
            return self._p

    monkeypatch.setattr(net, "get", lambda url, **kw: FakeResp({
        "items": [{
            "id": 12345,
            "name": "CyberStyle LoRA",
            "type": "LORA",
            "modelVersions": [{
                "id": 999,
                "baseModel": "SDXL 1.0",
                "files": [{"name": "cyberstyle_sdxl.safetensors", "primary": True, "sizeKB": 102400, "downloadUrl": "https://civitai.com/api/download/models/999"}],
            }],
        }]
    }))
    hits = media_puller.search_civitai("cyberstyle", model_type="lora")
    assert len(hits) == 1
    assert hits[0]["target_type"] == "lora"
    assert hits[0]["filename"] == "cyberstyle_sdxl.safetensors"

    # Resolve HF shorthand and Civitai direct download URL
    r_hf = media_puller.resolve_media_source("hf:org/repo:models/flux_lora.safetensors", target_type="lora")
    assert r_hf["url"] == "https://huggingface.co/org/repo/resolve/main/models/flux_lora.safetensors"
    assert r_hf["filename"] == "flux_lora.safetensors"

    # Full background download into ComfyUI models/loras/
    def fake_dl(url, dest, *, progress=None, **kw):
        Path(dest).write_bytes(b"safetensors-bytes")
        if progress:
            progress(17, 17)
        return Path(dest)

    monkeypatch.setattr(net, "download", fake_dl)
    media_puller.start_media_pull("hf:org/repo:my_lora.safetensors", target_type="lora")
    for _ in range(40):
        st = media_puller.media_pull_status()
        if st["state"] != "running":
            break
        time.sleep(0.05)
    st = media_puller.media_pull_status()
    assert st["state"] == "done"
    assert (data_dir / "comfy_models" / "loras" / "my_lora.safetensors").is_file()


def test_http_modules_civitai_cli_and_android_scaffold(isolated_mod):
    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-MiniLlama": "1"}
    try:
        m = requests.get(f"{base}/api/modules", headers=hdr, timeout=5)
        assert m.status_code == 200
        assert len(m.json()["modules"]) == 5
        ps = requests.get(f"{base}/api/media/pull-status", headers=hdr, timeout=5)
        assert ps.status_code == 200
    finally:
        srv.shutdown()
        srv.server_close()

    # CLI commands parse cleanly
    p = cli.build_parser()
    assert p.parse_args(["app", "--view", "code"]).cmd == "app"
    assert p.parse_args(["modules", "list"]).cmd == "modules"
    assert p.parse_args(["pull-media", "civitai:12345", "--type", "lora"]).cmd == "pull-media"

    # Desktop app launchers & Android APK project exist
    root = Path(__file__).resolve().parent.parent
    assert (root / "start_minillama_app.bat").is_file()
    assert (root / "start_minillama_app.sh").is_file()
    assert (root / "mobile" / "android" / "app" / "build.gradle.kts").is_file()
    assert (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").is_file()
    assert (root / ".github" / "workflows" / "ci.yml").is_file() or (root / ".github" / "workflows" / "build-apk.yml").is_file()
    assert callable(desktop_app.launch_app)

    # Dashboard HTML has modules + Civitai/HF puller UI across Image, Video & Music studios
    html = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for needle in (
        'id="modules-grid"',
        'id="civitai-search-btn"',
        'id="media-pull-btn"',
        'id="image-pull-provider"',
        'id="video-pull-search-btn"',
        'id="video-pull-btn"',
        'id="video-pull-provider"',
        'id="video-pull-presets"',
        'id="music-pull-search-btn"',
        'id="music-pull-btn"',
        'id="music-pull-provider"',
        'id="music-pull-presets"',
        '/api/modules',
        '/api/media/pull',
        '/api/media/hf/search',
        '/api/media/hf/files',
        '/api/media/presets',
    ):
        assert needle in html

    assert p.parse_args(["pull-media", "hf:org/repo:model.safetensors", "--hf-token", "hf_test"]).hf_token == "hf_test"


def test_infer_target_type_and_hf_civitai_video_music(isolated_mod, monkeypatch):
    _, data_dir = isolated_mod

    # Video routing
    assert media_puller.infer_target_type("wan2.2_ti2v_5B_fp16.safetensors", category="video") == "diffusion_model"
    assert media_puller.infer_target_type("ltx-video-2b-v0.9.5.safetensors", category="video") == "checkpoint"
    assert media_puller.infer_target_type("umt5_xxl_fp8_e4m3fn_scaled.safetensors", category="video") == "text_encoder"
    assert media_puller.infer_target_type("wan2.2_vae.safetensors", category="video") == "vae"
    assert media_puller.infer_target_type("seedvr2_ema_7b_fp16.safetensors", category="video") == "diffusion_model"

    # Music routing
    assert media_puller.infer_target_type("yue2-8b.safetensors", category="music") == "checkpoint"
    assert media_puller.infer_target_type("acestep_v1.5_turbo.safetensors", category="music") == "checkpoint"
    assert media_puller.infer_target_type("acestep-dit-v1.5.safetensors", category="music") == "diffusion_model"
    assert media_puller.infer_target_type("sheetsage2_bf16.safetensors", category="music") == "audio_encoder"
    assert media_puller.infer_target_type("qwen_0.6b_ace15.safetensors", category="music") == "text_encoder"

    # Image routing
    assert media_puller.infer_target_type("my_style_lora.safetensors", category="image") == "lora"
    assert media_puller.infer_target_type("4x-UltraSharp.pth", category="image") == "upscaler"
    assert media_puller.infer_target_type("ponyDiffusionV6XL.safetensors", category="image") == "checkpoint"

    class FakeResp:
        def __init__(self, payload):
            self._p = payload
        def raise_for_status(self):
            pass
        def json(self):
            return self._p

    seen_urls = []
    seen_headers = []

    def fake_get(url, headers=None, **kw):
        seen_urls.append(url)
        seen_headers.append(headers or {})
        if "huggingface.co/api/models?" in url:
            return FakeResp([
                {
                    "id": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                    "downloads": 50000,
                    "likes": 120,
                    "pipeline_tag": "text-to-video",
                    "siblings": [
                        {"rfilename": "README.md", "size": 100},
                        {"rfilename": "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "lfs": {"size": 10_000_000_000}},
                        {"rfilename": "split_files/vae/wan2.2_vae.safetensors", "lfs": {"size": 1_400_000_000}},
                        {"rfilename": "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "lfs": {"size": 6_000_000_000}},
                    ],
                }
            ])
        if "huggingface.co/api/models/Comfy-Org/ace_step_1.5_ComfyUI_files" in url:
            return FakeResp({
                "id": "Comfy-Org/ace_step_1.5_ComfyUI_files",
                "siblings": [
                    {"rfilename": "acestep_1.5_turbo.safetensors", "lfs": {"size": 4_200_000_000}},
                    {"rfilename": "text_encoders/qwen_0.6b_ace15.safetensors", "lfs": {"size": 1_200_000_000}},
                    {"rfilename": "audio_encoders/sheetsage2_bf16.safetensors", "lfs": {"size": 900_000_000}},
                ],
            })
        if "civitai.com/api/v1/models?" in url:
            return FakeResp({
                "items": [{
                    "id": 778899,
                    "name": "Wan 2.2 Cinematic Merge",
                    "type": "Checkpoint",
                    "modelVersions": [{
                        "id": 4455,
                        "baseModel": "Wan Video 14B t2v",
                        "files": [{"name": "wan_cinematic.safetensors", "primary": True, "sizeKB": 204800, "downloadUrl": "https://civitai.com/api/download/models/4455"}],
                    }],
                }]
            })
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(net, "get", fake_get)

    hf_hits = media_puller.search_huggingface("Wan 2.2", category="video")
    assert len(hf_hits) == 1
    assert hf_hits[0]["source_kind"] == "huggingface"
    assert hf_hits[0]["file_count"] == 3
    by_name = {f["filename"]: f for f in hf_hits[0]["files"]}
    assert by_name["wan2.2_ti2v_5B_fp16.safetensors"]["target_type"] == "diffusion_model"
    assert by_name["wan2.2_vae.safetensors"]["target_type"] == "vae"
    assert by_name["umt5_xxl_fp8_e4m3fn_scaled.safetensors"]["target_type"] == "text_encoder"

    ace_files = media_puller.list_huggingface_files("Comfy-Org/ace_step_1.5_ComfyUI_files", category="music", hf_token="hf_secret")
    assert len(ace_files) == 3
    assert seen_headers[-1].get("Authorization") == "Bearer hf_secret"
    ace_map = {f["filename"]: f for f in ace_files}
    assert ace_map["sheetsage2_bf16.safetensors"]["folder"] == "audio_encoders"

    civ_vid = media_puller.search_civitai("Wan", category="video")
    assert len(civ_vid) == 1
    assert civ_vid[0]["source_kind"] == "civitai"
    assert civ_vid[0]["target_type"] == "diffusion_model"

    # Resolve bare HF repo and download to ComfyUI folder automatically
    resolved = media_puller.resolve_media_source("hf:Comfy-Org/ace_step_1.5_ComfyUI_files", category="music", hf_token="hf_secret")
    assert resolved["url"].startswith("https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files/resolve/main/")
    assert resolved["headers"].get("Authorization") == "Bearer hf_secret"

    def fake_dl(url, dest, *, progress=None, **kw):
        Path(dest).write_bytes(b"weights")
        if progress:
            progress(7, 7)
        return Path(dest)

    monkeypatch.setattr(net, "download", fake_dl)

    # HTTP routes for HF search, HF files, presets, Civitai video search, and media pull
    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-MiniLlama": "1"}
    try:
        pr = requests.get(f"{base}/api/media/presets?category=music", headers=hdr, timeout=5)
        assert pr.status_code == 200
        assert "hf_repos" in pr.json()["presets"]

        hr = requests.get(f"{base}/api/media/hf/search?q=Wan&category=video", headers=hdr, timeout=5)
        assert hr.status_code == 200
        assert hr.json()["items"][0]["repo_id"] == "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"

        fr = requests.get(f"{base}/api/media/hf/files?repo=Comfy-Org/ace_step_1.5_ComfyUI_files&category=music", headers=hdr, timeout=5)
        assert fr.status_code == 200
        assert len(fr.json()["files"]) == 3

        cr = requests.get(f"{base}/api/media/civitai/search?q=Wan&category=video", headers=hdr, timeout=5)
        assert cr.status_code == 200
        assert cr.json()["items"][0]["target_type"] == "diffusion_model"

        dp = requests.post(
            f"{base}/api/media/pull",
            headers=hdr,
            json={"source": "hf:Comfy-Org/ace_step_1.5_ComfyUI_files:audio_encoders/sheetsage2_bf16.safetensors", "target_type": "auto", "category": "music"},
            timeout=5,
        )
        assert dp.status_code == 202
        for _ in range(40):
            st = media_puller.media_pull_status()
            if st["state"] != "running":
                break
            time.sleep(0.05)
        assert media_puller.media_pull_status()["state"] == "done"
        assert (data_dir / "comfy_models" / "audio_encoders" / "sheetsage2_bf16.safetensors").is_file()
    finally:
        srv.shutdown()
        srv.server_close()


def test_desktop_app_ensures_daemon_via_subprocess(isolated_mod, monkeypatch):
    src = Path(desktop_app.__file__).read_text("utf-8")
    assert "run_daemon" not in src

    spawned = []
    ready_calls = [0]

    def fake_wait(url, timeout=15.0):
        ready_calls[0] += 1
        return ready_calls[0] >= 2

    def fake_popen(cmd, **kw):
        spawned.append(cmd)
        return object()

    monkeypatch.setattr(desktop_app, "_wait_ready", fake_wait)
    monkeypatch.setattr(desktop_app.subprocess, "Popen", fake_popen)

    assert desktop_app._ensure_daemon_running(11434) is True
    assert len(spawned) == 1
    assert spawned[0][-3:] == ["-m", "minillama", "daemon"]

    desktop_app.spawn_app(port=11434)
    assert len(spawned) == 2
    assert spawned[1][-5:] == ["-m", "minillama", "app", "--port", "11434"]

    assert "def spawn_app" in src
    tray_src = (Path(__file__).resolve().parent.parent / "minillama" / "tray.py").read_text("utf-8")
    assert '"Open APP"' in tray_src
    assert "spawn_app" in tray_src


def test_android_apk_zero_ca_default_and_optional_strict_ca():
    root = Path(__file__).resolve().parent.parent
    android_dir = root / "mobile" / "android"

    settings = (android_dir / "settings.gradle.kts").read_text("utf-8")
    assert "google()" in settings and "mavenCentral()" in settings

    props = (android_dir / "gradle.properties").read_text("utf-8")
    assert "android.useAndroidX=true" in props

    net_sec = (android_dir / "app" / "src" / "main" / "res" / "xml" / "network_security_config.xml").read_text("utf-8")
    assert 'cleartextTrafficPermitted="true"' in net_sec
    assert '<certificates src="user"' in net_sec

    manifest = (android_dir / "app" / "src" / "main" / "AndroidManifest.xml").read_text("utf-8")
    assert 'android:networkSecurityConfig="@xml/network_security_config"' in manifest

    kt = (android_dir / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    for needle in (
        'private const val PREF_STRICT_CA = "strict_ca"',
        "prefs.getBoolean(PREF_STRICT_CA, false)",
        "isPrivateOrConfiguredHost",
        "a == 172",
        "a == 100",
        "b in 16..31",
        "b in 64..127",
        '".local"',
        "verifyAgainstCustomCa",
        "/minillama/lan/ca.crt",
        "MiniLlamaAndroid",
        "downloadLocalFile",
    ):
        assert needle in kt

    html = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    assert 'id="apk-settings-btn"' in html
    assert "window.MiniLlamaAndroid" in html


def test_android_apk_gradle_requires_explicit_consent(isolated_mod, monkeypatch):
    import shutil
    import zipfile

    _, data_dir = isolated_mod
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.delenv("JDK_HOME", raising=False)

    # Ensure host Studio JBR doesn't leak into find_jdk_home during default check
    fake_jdk_state = {"ready": False}
    fake_jdk_dir = data_dir / "fake_jdk"
    (fake_jdk_dir / "bin").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(modules, "find_jdk_home", lambda: fake_jdk_dir if fake_jdk_state["ready"] else None)

    mods = {m["id"]: m for m in modules.list_modules()}
    assert mods["android_apk"]["requires_consent"] is True
    assert mods["android_apk"]["installed"] is False
    assert modules.is_installed("android_apk") is False

    # Refuses without consent
    with pytest.raises(ValueError, match="consent"):
        modules.start_install("android_apk")

    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-MiniLlama": "1"}
    try:
        # HTTP API refuses without consent: true
        no_consent = requests.post(
            f"{base}/api/modules/install",
            headers=hdr,
            json={"module": "android_apk"},
            timeout=5,
        )
        assert no_consent.status_code == 400

        def fake_dl(url, dest, *, progress=None, **kw):
            p = Path(dest)
            p.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr(f"gradle-{modules.GRADLE_VERSION}/bin/gradle.bat", "@echo off\n")
                zf.writestr(f"gradle-{modules.GRADLE_VERSION}/bin/gradle", "#!/bin/sh\n")
            fake_jdk_state["ready"] = True
            if progress:
                progress(50 * (1 << 20), 100 * (1 << 20))
                progress(100 * (1 << 20), 100 * (1 << 20))
            return p

        monkeypatch.setattr(net, "download", fake_dl)

        with_consent = requests.post(
            f"{base}/api/modules/install",
            headers=hdr,
            json={"module": "android_apk", "consent": True},
            timeout=5,
        )
        assert with_consent.status_code == 202

        for _ in range(40):
            st = requests.get(f"{base}/api/modules/install-status", headers=hdr, timeout=5).json()
            if st["state"] != "running":
                break
            time.sleep(0.05)
        assert st["state"] == "done"
        assert (data_dir / "engines" / "android-tools" / f"gradle-{modules.GRADLE_VERSION}" / "bin" / "gradle.bat").is_file()
        assert modules.is_installed("android_apk") is True

        bs = requests.get(f"{base}/api/android/build-status", headers=hdr, timeout=5)
        assert bs.status_code == 200
        assert bs.json()["gradle_ready"] is True
        assert bs.json()["installed"] is True
    finally:
        srv.shutdown()
        srv.server_close()

    # CLI flags parse cleanly
    p = cli.build_parser()
    a1 = p.parse_args(["modules", "install", "android_apk", "--consent"])
    assert a1.consent is True and a1.module_id == "android_apk"
    assert p.parse_args(["apk", "status"]).cmd == "apk"
    assert p.parse_args(["apk", "build"]).action == "build"

    # Installer keeps android_apk strictly opt-in (default_on=False and excluded from default selected)
    root = Path(__file__).resolve().parent.parent
    inst_py = (root / "install.py").read_text("utf-8")
    assert '"android_apk", "Android APK Builder (Portable Gradle 8.10.2 + JDK 17)", "~340 MB", False' in inst_py
    assert 'selected = {"core", "llm", "desktop_app", "comfyui"}' in inst_py

    # Sync helper directly reports downloaded MB progress when installing android_apk
    shutil.rmtree(data_dir / "engines" / "android-tools", ignore_errors=True)
    sync_msgs = []
    modules._install_module_sync("android_apk", lambda pct, msg: sync_msgs.append((pct, msg)), consent=True)
    assert any("50.0 MB / 100.0 MB" in msg for _, msg in sync_msgs)

    # Dashboard UI wires consent prompt, Phone Link progress bar & APK builder
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for needle in (
        'id="apk-install-gradle-btn"',
        'id="apk-build-btn"',
        'id="apk-download-btn"',
        'id="apk-build-progress"',
        "paintModuleInstallBar",
        "requires_consent",
        "/api/android/build-status",
    ):
        assert needle in dash


def test_apk_qr_offline_ui_autoupdate_and_hidden_local_media(isolated_mod):
    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # /api/app/ui-version is public so APK can check/download UI updates before cookie pairing
        uv = requests.get(f"{base}/api/app/ui-version", timeout=5)
        assert uv.status_code == 200
        payload = uv.json()
        assert len(payload["version"]) == 64
        assert payload["html_bytes"] > 1000
        assert any(a["path"] == "/" and a["file"] == "index.html" for a in payload["assets"])
    finally:
        srv.shutdown()
        srv.server_close()

    root = Path(__file__).resolve().parent.parent
    android_dir = root / "mobile" / "android"
    gradle_kts = (android_dir / "app" / "build.gradle.kts").read_text("utf-8")
    assert "com.journeyapps:zxing-android-embedded:4.3.0" in gradle_kts

    vault_kt = (android_dir / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "LocalMediaVault.kt").read_text("utf-8")
    for needle in (".nomedia", "ui_cache", "local_media", "saveUiBundle", "saveChatsSnapshot", "resolveLocalFile", "listPayload", "/__local_media__/"):
        assert needle in vault_kt

    main_kt = (android_dir / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    for needle in (
        "ScanContract",
        "PREF_AUTO_DOWNLOAD_MEDIA",
        "bootstrapAndSync",
        "/api/app/ui-version",
        "loadDataWithBaseURL",
        "/__local_media__/",
        "ACTION_CREATE_DOCUMENT",
        "exportLocalMedia",
        "setAutoDownloadEnabled",
        "syncLocalMedia",
    ):
        assert needle in main_kt

    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for needle in (
        'id="view-local-media"',
        'data-view="local-media"',
        'id="local-autodownload-toggle"',
        'id="local-media-grid"',
        'id="apk-scan-qr-btn"',
        "exportLocalMedia",
        "saveChatsSnapshot",
        "getChatsSnapshot",
        "minillama-local-media-updated",
    ):
        assert needle in dash


def test_apk_build_streaming_progress_and_logs(isolated_mod, monkeypatch):
    import subprocess

    _, data_dir = isolated_mod

    # Parser progression tests
    p1, d1, t1, m1 = modules._parse_gradle_progress('Preparing "Install Android SDK Platform 35".', 0, 10)
    assert p1 >= 12 and "Install Android SDK" in (m1 or "")
    p2, d2, t2, m2 = modules._parse_gradle_progress("> Task :app:compileDebugKotlin", d1, p1)
    assert p2 >= 68 and d2 == 1 and t2 == "compileDebugKotlin" and "compileDebugKotlin" in (m2 or "")
    p3, d3, t3, m3 = modules._parse_gradle_progress("> Task :app:packageDebug", d2, p2)
    assert p3 >= 90 and d3 == 2 and t3 == "packageDebug"
    p4, d4, t4, m4 = modules._parse_gradle_progress("BUILD SUCCESSFUL in 12s", d3, p3)
    assert p4 == 99 and t4 == "done"

    proj_dir = data_dir / "fake_android_proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    apk_out = proj_dir / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
    fake_gradle = data_dir / "gradle.bat"
    fake_gradle.write_text("@echo off\n", encoding="utf-8")
    fake_jdk = data_dir / "jdk17"
    (fake_jdk / "bin").mkdir(parents=True, exist_ok=True)
    fake_sdk = data_dir / "sdk"
    (fake_sdk / "platforms").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(modules, "android_project_dir", lambda: proj_dir)
    monkeypatch.setattr(modules, "find_gradle", lambda: fake_gradle)
    monkeypatch.setattr(modules, "find_jdk_home", lambda: fake_jdk)
    monkeypatch.setattr(modules, "find_android_sdk", lambda: fake_sdk)
    monkeypatch.setattr(modules, "ensure_android_keystore", lambda _jdk: None)
    monkeypatch.setattr("minillama.config.logs_dir", lambda: data_dir / "logs")

    class FakeProc:
        def __init__(self):
            self.stdout = iter([
                "Welcome to Gradle 8.10.2!\n",
                "> Task :app:preBuild\n",
                "> Task :app:compileDebugKotlin\n",
                "> Task :app:packageDebug\n",
                "> Task :app:assembleDebug\n",
                "BUILD SUCCESSFUL in 2s\n",
            ])
        def wait(self, timeout=None):
            apk_out.parent.mkdir(parents=True, exist_ok=True)
            apk_out.write_bytes(b"PK-fake-apk")
            return 0

    popen_cmds = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, *a, **kw):
        if "gradle" in str(cmd[0]).lower():
            popen_cmds.append(list(cmd))
            return FakeProc()
        return real_popen(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-MiniLlama": "1"}
    try:
        r = requests.post(f"{base}/api/android/build-apk", headers=hdr, json={}, timeout=5)
        assert r.status_code == 202
        st = {}
        for _ in range(40):
            st = requests.get(f"{base}/api/android/build-status", headers=hdr, timeout=5).json()
            if st["state"] != "running":
                break
            time.sleep(0.05)
        assert st["state"] == "done"
        assert st["progress"] == 100
        assert st["apk_ready"] is True
        assert any(":app:compileDebugKotlin" in line for line in st["logs"])
        assert (data_dir / "logs" / "apk-build.log").is_file()
        assert "assembleRelease" in popen_cmds[-1]
        assert popen_cmds[-1][-2:] == ["--no-daemon", "--console=plain"]
        assert any(arg.startswith("-PminillamaVersionCode=") for arg in popen_cmds[-1])

        # Clean rebuild passes "clean" before "assembleRelease"
        rc = requests.post(f"{base}/api/android/build-apk", headers=hdr, json={"clean": True}, timeout=5)
        assert rc.status_code == 202
        for _ in range(40):
            st2 = requests.get(f"{base}/api/android/build-status", headers=hdr, timeout=5).json()
            if st2["state"] != "running":
                break
            time.sleep(0.05)
        assert st2["state"] == "done"
        assert "clean" in popen_cmds[-1] and "assembleRelease" in popen_cmds[-1]
        assert popen_cmds[-1].index("clean") < popen_cmds[-1].index("assembleRelease")
        assert popen_cmds[-1][-2:] == ["--no-daemon", "--console=plain"]

        # Force redownload still enforces consent=True
        no_con = requests.post(f"{base}/api/modules/install", headers=hdr, json={"module": "android_apk", "force": True}, timeout=5)
        assert no_con.status_code == 400

        import io
        import tarfile
        import zipfile
        dl_calls = []

        def fake_dl(url, dest, *, progress=None, **kw):
            dl_calls.append(url)
            p = Path(dest)
            p.parent.mkdir(parents=True, exist_ok=True)
            if ".tar.gz" in p.name:
                with tarfile.open(p, "w:gz") as tf:
                    data = b"#!/bin/sh\n"
                    ti = tarfile.TarInfo("jdk-17/bin/java")
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
            else:
                with zipfile.ZipFile(p, "w") as zf:
                    zf.writestr(f"gradle-{modules.GRADLE_VERSION}/bin/gradle.bat", "@echo off\n")
                    zf.writestr(f"gradle-{modules.GRADLE_VERSION}/bin/gradle", "#!/bin/sh\n")
            if progress:
                progress(10 * (1 << 20), 10 * (1 << 20))
            return p

        monkeypatch.setattr(net, "download", fake_dl)
        with_force = requests.post(
            f"{base}/api/modules/install",
            headers=hdr,
            json={"module": "android_apk", "consent": True, "force": True},
            timeout=5,
        )
        assert with_force.status_code == 202
        for _ in range(40):
            ist = requests.get(f"{base}/api/modules/install-status", headers=hdr, timeout=5).json()
            if ist["state"] != "running":
                break
            time.sleep(0.05)
        assert ist["state"] == "done"
        assert len(dl_calls) >= 1
    finally:
        srv.shutdown()
        srv.server_close()

    p = cli.build_parser()
    assert p.parse_args(["modules", "install", "android_apk", "--consent", "--force"]).force is True
    assert p.parse_args(["apk", "build", "--clean"]).clean is True

    root = Path(__file__).resolve().parent.parent
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    assert 'id="apk-build-log"' in dash
    assert 'id="apk-rebuild-btn"' in dash
    assert 'id="apk-redownload-gradle-btn"' in dash
    assert "paintApkBuildBar" in dash

    kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    assert "databaseEnabled" not in kt


def test_apk_icons_loading_bar_and_on_device_inference():
    root = Path(__file__).resolve().parent.parent
    android_dir = root / "mobile" / "android" / "app" / "src" / "main"
    res_dir = android_dir / "res"

    for density in ("mdpi", "hdpi", "xhdpi", "xxhdpi", "xxxhdpi"):
        for fname in ("ic_launcher.png", "ic_launcher_round.png"):
            icon = res_dir / f"mipmap-{density}" / fname
            assert icon.is_file() and icon.stat().st_size > 100, f"missing {icon}"

    assert (res_dir / "mipmap-anydpi-v26" / "ic_launcher.xml").is_file()
    assert (res_dir / "mipmap-anydpi-v26" / "ic_launcher_round.xml").is_file()
    assert (res_dir / "drawable" / "ic_launcher_foreground.png").stat().st_size > 100
    assert (res_dir / "drawable" / "minillama_logo.png").stat().st_size > 100

    manifest = (android_dir / "AndroidManifest.xml").read_text("utf-8")
    assert 'android:icon="@mipmap/ic_launcher"' in manifest
    assert 'android:roundIcon="@mipmap/ic_launcher_round"' in manifest
    assert 'android:largeHeap="true"' in manifest

    gradle_app = (root / "mobile" / "android" / "app" / "build.gradle.kts").read_text("utf-8")
    assert "com.llamatik:core:" in gradle_app
    assert "arm64-v8a" in gradle_app
    assert "isDebuggable = false" in gradle_app

    main_kt = (android_dir / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    assert "Searching for MiniLlama PC" in main_kt
    assert "Phone Mode" in main_kt
    for bridge_fn in (
        "getComputeTarget",
        "setComputeTarget",
        "listPhoneModels",
        "downloadPhoneModel",
        "phoneChatStart",
        "phoneSdGenerate",
        "releaseAsync",
    ):
        assert bridge_fn in main_kt
    assert "35L" in main_kt
    assert "deltaBuf" in main_kt

    engine_kt = (android_dir / "java" / "com" / "minillama" / "app" / "OnDeviceEngine.kt").read_text("utf-8")
    assert ".nomedia" in engine_kt
    for marker in ("startNativeThread", "nativeLock", "writeScaledInitPng", "catch (t: Throwable)", "useMmap=false", "512", "99", "if (cores >= 8) 6"):
        assert marker in engine_kt
    for fam in ("gguf_llm", "gguf_vlm", "sd15", "illustrious", "sdxl"):
        assert fam in engine_kt
    for blocked in ("wan", "yue2", "flux", "sd3", "lora"):
        assert blocked in engine_kt

    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for marker in (
        "createLazyVideoEl",
        "preload = 'none'",
        'id="compute-target-bar"',
        'id="phone-models-card"',
        'id="cloud-models-card"',
        'id="music-phone-unsupported"',
        'id="video-phone-unsupported"',
        'id="image-phone-unsupported"',
        "phoneSdGenerate",
        "phoneSdBusy",
        "request_id",
        "env(safe-area-inset-top",
    ):
        assert marker in dash

    assert "setOnApplyWindowInsetsListener" in main_kt
    assert "displayCutout()" in main_kt


def test_pc_to_phone_model_transfer(tmp_path, monkeypatch):
    from minillama import comfy, models, server

    llm_file = tmp_path / "Qwen2.5-VL-3B.gguf"
    mm_file = tmp_path / "Qwen2.5-VL-3B.mmproj.gguf"
    split_file = tmp_path / "BigModel-00001-of-00002.gguf"
    sd_file = tmp_path / "illustrious_v3.safetensors"
    flux_file = tmp_path / "flux1-dev.safetensors"
    wan_file = tmp_path / "wan2.2_5b.safetensors"

    llm_bytes = b"GGUF_MAIN_MODEL_PAYLOAD_0123456789"
    mm_bytes = b"GGUF_MMPROJ_PAYLOAD_ABCDEF"
    sd_bytes = b"ST_ILLUSTRIOUS_SDXL_CHECKPOINT_987654321"
    llm_file.write_bytes(llm_bytes)
    mm_file.write_bytes(mm_bytes)
    split_file.write_bytes(b"SPLIT_PART_1")
    sd_file.write_bytes(sd_bytes)
    flux_file.write_bytes(b"FLUX_UNSUPPORTED")
    wan_file.write_bytes(b"WAN_UNSUPPORTED")

    fake_llms = [
        models.ModelInfo(name="Qwen2.5-VL-3B", path=str(llm_file), mmproj=str(mm_file), arch="qwen2vl", size=len(llm_bytes)),
        models.ModelInfo(name="BigModel", path=str(split_file), mmproj=None, arch="llama", size=len(b"SPLIT_PART_1")),
    ]
    fake_comfy = [
        {"name": "illustrious_v3", "file": "illustrious_v3.safetensors", "dir": "checkpoints", "path": str(sd_file), "family": "sdxl", "kind": "image", "gb": 6.5},
        {"name": "flux1-dev", "file": "flux1-dev.safetensors", "dir": "checkpoints", "path": str(flux_file), "family": "flux", "kind": "image", "gb": 11.0},
        {"name": "wan2.2_5b", "file": "wan2.2_5b.safetensors", "dir": "diffusion_models", "path": str(wan_file), "family": "wan5b", "kind": "video", "gb": 10.0},
    ]
    monkeypatch.setattr(models, "list_models", lambda force=False: fake_llms)
    monkeypatch.setattr(comfy, "list_models", lambda: fake_comfy)

    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        cat = requests.get(f"{base}/api/android/pc-models", timeout=5)
        assert cat.status_code == 200
        body = cat.json()
        assert body["skipped_split_gguf"] == 1
        by_id = {it["id"]: it for it in body["models"]}
        assert "pc_llm:Qwen2.5-VL-3B" in by_id
        assert "pc_sd:illustrious_v3.safetensors" in by_id
        assert "pc_llm:BigModel" not in by_id
        assert "pc_sd:flux1-dev.safetensors" not in by_id
        assert "pc_sd:wan2.2_5b.safetensors" not in by_id

        llm_it = by_id["pc_llm:Qwen2.5-VL-3B"]
        assert llm_it["vision"] is True
        assert llm_it["family"] == "gguf_vlm"
        assert llm_it["size_bytes"] == len(llm_bytes)
        assert llm_it["mmproj_size_bytes"] == len(mm_bytes)

        sd_it = by_id["pc_sd:illustrious_v3.safetensors"]
        assert sd_it["kind"] == "sd"
        assert sd_it["family"] == "illustrious"
        assert sd_it["size_bytes"] == len(sd_bytes)

        r_llm = requests.get(f"{base}{llm_it['download_url']}", timeout=5)
        assert r_llm.status_code == 200
        assert r_llm.content == llm_bytes
        assert r_llm.headers.get("Accept-Ranges") == "bytes"

        r_mm = requests.get(f"{base}{llm_it['mmproj_url']}", timeout=5)
        assert r_mm.status_code == 200
        assert r_mm.content == mm_bytes

        r_sd = requests.get(f"{base}{sd_it['download_url']}", timeout=5)
        assert r_sd.status_code == 200
        assert r_sd.content == sd_bytes

        r_rng = requests.get(f"{base}{sd_it['download_url']}", headers={"Range": "bytes=3-13"}, timeout=5)
        assert r_rng.status_code == 206
        assert r_rng.content == sd_bytes[3:14]
        assert r_rng.headers.get("Content-Range") == f"bytes 3-13/{len(sd_bytes)}"

        assert requests.get(f"{base}/api/android/pc-models/download?kind=sd&file=flux1-dev.safetensors", timeout=5).status_code == 404
        assert requests.get(f"{base}/api/android/pc-models/download?kind=sd&file=../../secret.txt", timeout=5).status_code == 404
        assert requests.get(f"{base}/api/android/pc-models/download?kind=llm&name=BigModel", timeout=5).status_code == 404
    finally:
        srv.shutdown()
        srv.server_close()

    root = Path(__file__).resolve().parent.parent
    main_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    engine_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "OnDeviceEngine.kt").read_text("utf-8")
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    assert "listPcModels" in main_kt
    assert "localConnectionOpener" in engine_kt
    assert 'id="pc-models-transfer-list"' in dash
    assert "refreshPcTransferModels" in dash


def test_phone_to_pc_model_transfer(tmp_path, monkeypatch):
    from minillama import comfy, models, server

    llm_dir = tmp_path / "pc_llms"
    comfy_dir = tmp_path / "pc_comfy"
    monkeypatch.setattr(models, "models_dir", lambda: llm_dir)
    monkeypatch.setattr(comfy, "models_dir", lambda: comfy_dir)

    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-MiniLlama": "1", "Content-Type": "application/octet-stream"}
    try:
        # Control header required
        unauth = requests.post(
            f"{base}/api/android/pc-models/upload?kind=llm&filename=Smol.gguf",
            data=b"GGUF_TEST",
            timeout=5,
        )
        assert unauth.status_code == 403

        # LLM main upload
        llm_payload = b"GGUF_FROM_PHONE_BYTES_123456"
        r1 = requests.post(
            f"{base}/api/android/pc-models/upload?kind=llm&filename=SmolVLM-256M.gguf",
            headers=hdr,
            data=llm_payload,
            timeout=5,
        )
        assert r1.status_code == 201
        j1 = r1.json()
        assert j1["ok"] is True
        assert j1["filename"] == "SmolVLM-256M.gguf"
        assert (llm_dir / "SmolVLM-256M.gguf").read_bytes() == llm_payload

        # Paired mmproj upload names automatically as <main_stem>.mmproj.gguf
        mm_payload = b"MMPROJ_FROM_PHONE_BYTES_789"
        r2 = requests.post(
            f"{base}/api/android/pc-models/upload?kind=mmproj&filename=mmproj-smol.gguf&main_filename=SmolVLM-256M.gguf",
            headers=hdr,
            data=mm_payload,
            timeout=5,
        )
        assert r2.status_code == 201
        assert r2.json()["filename"] == "SmolVLM-256M.mmproj.gguf"
        assert (llm_dir / "SmolVLM-256M.mmproj.gguf").read_bytes() == mm_payload

        # SD checkpoint upload (plus traversal stripping)
        sd_payload = b"SAFETENSORS_SD15_FROM_PHONE"
        r3 = requests.post(
            f"{base}/api/android/pc-models/upload?kind=sd&filename=../../v1-5-pruned.safetensors",
            headers=hdr,
            data=sd_payload,
            timeout=5,
        )
        assert r3.status_code == 201
        assert r3.json()["filename"] == "v1-5-pruned.safetensors"
        assert (comfy_dir / "checkpoints" / "v1-5-pruned.safetensors").read_bytes() == sd_payload

        # Reject invalid / unsupported uploads
        assert requests.post(
            f"{base}/api/android/pc-models/upload?kind=sd&filename=flux1-dev.safetensors",
            headers=hdr,
            data=b"BAD",
            timeout=5,
        ).status_code == 400
        assert requests.post(
            f"{base}/api/android/pc-models/upload?kind=llm&filename=malware.exe",
            headers=hdr,
            data=b"BAD",
            timeout=5,
        ).status_code == 400
        assert requests.post(
            f"{base}/api/android/pc-models/upload?kind=sd&filename=empty.safetensors",
            headers=hdr,
            data=b"",
            timeout=5,
        ).status_code == 400
    finally:
        srv.shutdown()
        srv.server_close()

    root = Path(__file__).resolve().parent.parent
    main_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    engine_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "OnDeviceEngine.kt").read_text("utf-8")
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    assert "uploadModelToPc" in main_kt
    assert "setFixedLengthStreamingMode" in engine_kt
    assert "uploadModelToPc" in engine_kt
    assert "uploadModelToPc" in dash
    assert "minillama-pc-models-updated" in dash
    assert 'id="pc-transfer-progress"' in dash
    assert "createCardTransferProgress" in dash
    assert "paintTransferProgress" in dash
    assert "data-transfer-key" in dash


def test_android_crash_log_reporting(tmp_path, monkeypatch):
    from minillama import server

    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("minillama.config.logs_dir", lambda: logs_dir)

    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-MiniLlama": "1"}
    try:
        # Control header required
        unauth = requests.post(f"{base}/api/android/crash-logs", json={"trigger": "test"}, timeout=5)
        assert unauth.status_code == 403

        sample_report = {
            "trigger": "startup",
            "device": "Xiaomi POCO F7 Ultra",
            "sdk_int": 35,
            "release": "15",
            "abi": "arm64-v8a",
            "total_ram_mb": 15200,
            "avail_ram_mb": 6400,
            "error": "Native SIGSEGV in libllama_jni.so",
            "exit_reasons": [
                {
                    "timestamp": 1733140000000,
                    "reason": 5,
                    "reason_name": "REASON_CRASH_NATIVE",
                    "status": 11,
                    "pss_kb": 4200000,
                    "rss_kb": 4800000,
                    "description": "native crash",
                    "trace": "backtrace:\n  #00 pc 00000000001234 libllama_jni.so",
                }
            ],
            "diag_log": "[2026-12-02 14:00:00] I/MiniLlamaOnDevice: SD init file=sd15.safetensors 512x512\n",
            "app_logcat": "F libc: Fatal signal 11 (SIGSEGV)",
        }
        r = requests.post(f"{base}/api/android/crash-logs", headers=hdr, json=sample_report, timeout=5)
        assert r.status_code == 201
        j = r.json()
        assert j["ok"] is True
        assert (logs_dir / "android-crashes.jsonl").is_file()
        assert (logs_dir / "android-last-crash.txt").is_file()

        g = requests.get(f"{base}/api/android/crash-logs", headers=hdr, timeout=5)
        assert g.status_code == 200
        gj = g.json()
        assert gj["count"] == 1
        assert "REASON_CRASH_NATIVE" in gj["last_crash_text"]
        assert "libllama_jni.so" in gj["last_crash_text"]
        assert "SD init file=sd15.safetensors" in gj["last_crash_text"]
    finally:
        srv.shutdown()
        srv.server_close()

    root = Path(__file__).resolve().parent.parent
    crash_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "CrashReporter.kt").read_text("utf-8")
    main_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    assert "getHistoricalProcessExitReasons" in crash_kt
    assert "setDefaultUncaughtExceptionHandler" in crash_kt
    assert "/api/android/crash-logs" in crash_kt
    for marker in ("decodeTombstoneProto", "Abort message:", "last_exit_ts_v2", "precollectedExits"):
        assert marker in crash_kt
    engine_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "OnDeviceEngine.kt").read_text("utf-8")
    assert "inspectSafetensorsHeader" in engine_kt
    assert "SD header:" in engine_kt
    for marker in ("locateSdCliBinary", "libminillama_sd.so", "vae_tiling_params", "sd-server", "GGML_VK_PIPELINE_CACHE_DIR", "--conv-direct", "ucache", "getSdProfile", "sd10"):
        assert marker in engine_kt
    assert "sendCrashLogsToPc" in main_kt
    assert 'id="apk-crash-logs-card"' in dash
    assert "refreshAndroidCrashLogs" in dash


def test_android_apk_auto_updater_and_android16_hardening(isolated_mod, monkeypatch):
    import json
    from minillama import server

    _, data_dir = isolated_mod
    root = Path(__file__).resolve().parent.parent
    fake_apk = data_dir / "app-release.apk"
    fake_apk.write_bytes(b"PK\x03\x04dummy-release-apk-bytes")
    fake_apk.with_name("apk-meta.json").write_text(
        json.dumps({"version_code": 7, "version_name": "1.1.5", "signed_release": True}),
        encoding="utf-8",
    )
    monkeypatch.setattr(modules, "android_apk_path", lambda: fake_apk)
    monkeypatch.setattr(modules, "android_release_apk_path", lambda: fake_apk)

    info = modules.apk_version_info()
    assert info["built"] is True
    assert info["version_code"] == 7
    assert info["version_name"] == "1.1.5"
    assert info["signed_release"] is True
    assert len(info["sha256"]) == 64

    class FakeMgr:
        info = None
        port = None
        def _alive(self): return False
        def ps(self): return {"running": False, "state": "idle"}

    port = server.free_port()
    srv = server.make_server(FakeMgr(), "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        r = requests.get(f"{base}/api/android/apk-version", timeout=5)
        assert r.status_code == 200
        rj = r.json()
        assert rj["built"] is True and rj["version_code"] == 7 and rj["sha256"] == info["sha256"]

        uv = requests.get(f"{base}/api/app/ui-version", timeout=5)
        assert uv.status_code == 200
        assert uv.json()["apk"]["version_code"] == 7
    finally:
        srv.shutdown()
        srv.server_close()

    gradle_txt = (root / "mobile" / "android" / "app" / "build.gradle.kts").read_text("utf-8")
    manifest_txt = (root / "mobile" / "android" / "app" / "src" / "main" / "AndroidManifest.xml").read_text("utf-8")
    main_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")

    assert "compileSdk = 36" in gradle_txt
    assert "targetSdk = 36" in gradle_txt
    assert "enableV2Signing = true" in gradle_txt
    assert "enableV3Signing = true" in gradle_txt
    assert "REQUEST_INSTALL_PACKAGES" in manifest_txt
    assert 'android:allowBackup="false"' in manifest_txt
    assert 'android:enableOnBackInvokedCallback="true"' in manifest_txt
    assert "androidx.core.content.FileProvider" in manifest_txt
    assert 'android:usesCleartextTraffic="true"' not in manifest_txt
    for marker in ("checkApkUpdate", "installApkUpdate", "getAppVersion", "FileProvider.getUriForFile", "ACTION_MANAGE_UNKNOWN_APP_SOURCES", "getPhoneHardwareInfo", "setPhoneAccelerator"):
        assert marker in main_kt
    for marker in ('id="apk-update-banner"', 'id="apk-check-update-btn"', 'id="mobile-tabbar"', 'id="phone-accel-bar"', "fmtEta"):
        assert marker in dash
    engine_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "OnDeviceEngine.kt").read_text("utf-8")
    for marker in ("libminillama_llm.so", "libminillama_sd.so", "--fit", "--auto-fit", "-ctk", "detectVulkanGpuName", "formatEta"):
        assert marker in engine_kt
    assert (root / "mobile" / "android" / "app" / "src" / "main" / "jniLibs" / "arm64-v8a" / "libminillama_sd.so").is_file()
    assert (root / "mobile" / "android" / "app" / "src" / "main" / "jniLibs" / "arm64-v8a" / "libminillama_llm.so").is_file()


def test_standalone_apk_dynamic_pc_ui_accel_modes_and_no_vibecode():
    root = Path(__file__).resolve().parent.parent
    # 1. Vibecode completely removed
    assert not (root / "minillama" / "coder.py").exists()
    assert "vibecode" not in modules.MODULES
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    for forbidden in ('id="view-code"', 'data-view="code"', "initCodeStudio", "Pi Workbench", 'id="code-phone-unsupported"'):
        assert forbidden not in dash

    # 2. Self-contained APK bundles UI directly & boots standalone without PC
    gradle_txt = (root / "mobile" / "android" / "app" / "build.gradle.kts").read_text("utf-8")
    main_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "MainActivity.kt").read_text("utf-8")
    assert "syncBundledWebUi" in gradle_txt
    assert 'src/main/assets/ui' in gradle_txt
    for marker in ("loadStandaloneUi", "readBundledHtml", "isPcConnected", "isPcPaired", "disconnectPc", "reconnectPc", "probePcStatus", "minillama-pc-connection-changed"):
        assert marker in main_kt

    # 3. Dynamic PC-only hiding & Scan PC-Link QR tab in dashboard
    for marker in (
        'body.pc-unavailable [data-pc-only="1"]',
        "applyPcVisibility",
        "isPcAvailable",
        'id="android-pclink-card"',
        'id="android-scan-qr-btn"',
        "Scan PC-Link QR",
        "minillama-pc-connection-changed",
    ):
        assert marker in dash

    # 4. All 4 accelerator modes (GPU+CPU Hybrid, GPU Only, CPU Only, NPU)
    engine_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "OnDeviceEngine.kt").read_text("utf-8")
    for marker in ('"hybrid"', '"gpu"', '"cpu"', '"npu"', "detectNpuDeviceId", "detectNpuHardwareName", '"--fit", "off"', '"--auto-fit", "off"'):
        assert marker in engine_kt
    for accel_btn in ('data-accel="hybrid"', 'data-accel="gpu"', 'data-accel="cpu"', 'data-accel="npu"'):
        assert accel_btn in dash


def _write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    import json
    import struct
    header: dict = {"__metadata__": {"format": "pt"}}
    cursor = 0
    chunks = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + len(raw)]}
        chunks.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def _read_gguf_index(path: Path) -> tuple[int, dict[str, tuple[list[int], int, int]], int]:
    import struct
    with path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF"
        (version,) = struct.unpack("<I", f.read(4))
        (n_tensors, n_kv) = struct.unpack("<QQ", f.read(16))
        assert n_kv == 0
        out: dict[str, tuple[list[int], int, int]] = {}
        for _ in range(n_tensors):
            (name_len,) = struct.unpack("<Q", f.read(8))
            name = f.read(name_len).decode("utf-8")
            (ndims,) = struct.unpack("<I", f.read(4))
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
            (ggml_type, rel_off) = struct.unpack("<IQ", f.read(12))
            out[name] = (ne, ggml_type, rel_off)
        pos = f.tell()
        rem = pos % 32
        data_offset = pos if rem == 0 else pos + (32 - rem)
        return version, out, data_offset


def test_sd_convert_fp8_q8_and_fp4_formats_and_caching(tmp_path):
    import numpy as np
    from minillama import sd_convert

    # 1. FP8 E4M3FN numerical round-trip checks
    vals = np.array([0.0, -0.0, 1.0, -1.5, 0.25, 0.001953125, 448.0, 9999.0, -9999.0], dtype=np.float32)
    enc = sd_convert.f32_to_fp8_e4m3(vals)
    assert enc.dtype == np.uint8
    assert not np.any((enc & 0x7F) == 0x7F)  # never emits NaN
    dec = sd_convert.fp8_e4m3_to_f32(enc)
    assert np.isclose(dec[2], 1.0)
    assert np.isclose(dec[3], -1.5)
    assert np.isclose(dec[4], 0.25)
    assert np.isclose(dec[6], 448.0)
    assert np.isclose(dec[7], 448.0)
    assert np.isclose(dec[8], -448.0)

    # 2. Synthetic SDXL-style checkpoint
    rng = np.random.default_rng(42)
    lin_w = rng.normal(0.0, 0.4, size=(64, 256)).astype("<f2")
    conv_w = rng.normal(0.0, 0.25, size=(32, 32, 3, 3)).astype("<f2")
    vae_w = rng.normal(0.0, 0.2, size=(64, 256)).astype("<f2")
    time_w = rng.normal(0.0, 0.2, size=(64, 256)).astype("<f2")
    bias_w = rng.normal(0.0, 0.1, size=(64,)).astype("<f4")

    src = tmp_path / "demo_sdxl.safetensors"
    _write_synthetic_safetensors(
        src,
        {
            "model.diffusion_model.attn.to_q.weight": ("F16", [64, 256], lin_w.tobytes()),
            "model.diffusion_model.conv.weight": ("F16", [32, 32, 3, 3], conv_w.tobytes()),
            "first_stage_model.decoder.conv_out.weight": ("F16", [64, 256], vae_w.tobytes()),
            "model.diffusion_model.time_embed.0.weight": ("F16", [64, 256], time_w.tobytes()),
            "model.diffusion_model.attn.to_q.bias": ("F32", [64], bias_w.tobytes()),
        },
    )
    cache_dir = tmp_path / "cache"

    # 3. FP8 safetensors conversion + cache hit
    fp8_path, fp8_name = sd_convert.convert_sd_for_phone(src, "fp8", cache_dir=cache_dir)
    assert fp8_name == "demo_sdxl_fp8.safetensors"
    assert fp8_path.is_file()
    assert fp8_path.stat().st_size < src.stat().st_size
    with fp8_path.open("rb") as f:
        hdr, _ = sd_convert._read_safetensors_header(f)
    assert hdr["model.diffusion_model.attn.to_q.weight"]["dtype"] == "F8_E4M3"
    assert hdr["model.diffusion_model.conv.weight"]["dtype"] == "F8_E4M3"
    assert hdr["first_stage_model.decoder.conv_out.weight"]["dtype"] == "F16"
    assert hdr["model.diffusion_model.time_embed.0.weight"]["dtype"] == "F16"
    assert hdr["model.diffusion_model.attn.to_q.bias"]["dtype"] == "F32"

    fp8_mtime = fp8_path.stat().st_mtime_ns
    fp8_path2, _ = sd_convert.convert_sd_for_phone(src, "fp8", cache_dir=cache_dir)
    assert fp8_path2 == fp8_path and fp8_path2.stat().st_mtime_ns == fp8_mtime

    # 4. Q8_0 GGUF v3 conversion + dequantization check
    q8_path, q8_name = sd_convert.convert_sd_for_phone(src, "q8_0", cache_dir=cache_dir)
    assert q8_name == "demo_sdxl_q8_0.gguf"
    ver, q8_idx, q8_data_off = _read_gguf_index(q8_path)
    assert ver == 3
    assert q8_idx["model.diffusion_model.attn.to_q.weight"][0] == [256, 64]
    assert q8_idx["model.diffusion_model.attn.to_q.weight"][1] == sd_convert.GGML_TYPE_Q8_0
    # 4D conv kernel has ne[0]=3 (% 32 != 0), so kept in crisp F16
    assert q8_idx["model.diffusion_model.conv.weight"][0] == [3, 3, 32, 32]
    assert q8_idx["model.diffusion_model.conv.weight"][1] == sd_convert.GGML_TYPE_F16
    assert q8_idx["first_stage_model.decoder.conv_out.weight"][1] == sd_convert.GGML_TYPE_F16
    assert q8_idx["model.diffusion_model.time_embed.0.weight"][1] == sd_convert.GGML_TYPE_F16
    assert q8_idx["model.diffusion_model.attn.to_q.bias"][1] == sd_convert.GGML_TYPE_F32

    # Verify Q8_0 numerical accuracy by dequantizing
    with q8_path.open("rb") as f:
        f.seek(q8_data_off + q8_idx["model.diffusion_model.attn.to_q.weight"][2])
        raw_q8 = f.read((64 * 256 // 32) * 34)
    blk = np.frombuffer(raw_q8, dtype=sd_convert._BLOCK_Q8_0_DTYPE)
    deq_q8 = (blk["d"].astype(np.float32)[:, None] * blk["qs"].astype(np.float32)).reshape(64, 256)
    assert float(np.mean(np.abs(deq_q8 - lin_w.astype(np.float32)))) < 0.01

    # 5. FP4 (Q4_0) GGUF v3 conversion + dequantization check
    fp4_path, fp4_name = sd_convert.convert_sd_for_phone(src, "fp4", cache_dir=cache_dir)
    assert fp4_name == "demo_sdxl_q4_0.gguf"
    assert fp4_path.stat().st_size < q8_path.stat().st_size
    ver4, q4_idx, q4_data_off = _read_gguf_index(fp4_path)
    assert ver4 == 3
    assert q4_idx["model.diffusion_model.attn.to_q.weight"][1] == sd_convert.GGML_TYPE_Q4_0
    assert q4_idx["first_stage_model.decoder.conv_out.weight"][1] == sd_convert.GGML_TYPE_F16

    with fp4_path.open("rb") as f:
        f.seek(q4_data_off + q4_idx["model.diffusion_model.attn.to_q.weight"][2])
        raw_q4 = f.read((64 * 256 // 32) * 18)
    blk4 = np.frombuffer(raw_q4, dtype=sd_convert._BLOCK_Q4_0_DTYPE)
    lo = (blk4["qs"] & 0x0F).astype(np.int32) - 8
    hi = ((blk4["qs"] >> 4) & 0x0F).astype(np.int32) - 8
    deq_q4 = (blk4["d"].astype(np.float32)[:, None] * np.concatenate([lo, hi], axis=1)).reshape(64, 256)
    assert float(np.mean(np.abs(deq_q4 - lin_w.astype(np.float32)))) < 0.08


def test_pc_transfer_sd_conversion_endpoint_and_clean_branding(isolated_mod, tmp_path, monkeypatch):
    import numpy as np
    from minillama import comfy

    rng = np.random.default_rng(7)
    lin_w = rng.normal(0.0, 0.3, size=(64, 256)).astype("<f2")
    ckpt = tmp_path / "illustrious_v1.safetensors"
    _write_synthetic_safetensors(
        ckpt,
        {"model.diffusion_model.attn.to_q.weight": ("F16", [64, 256], lin_w.tobytes())},
    )

    monkeypatch.setattr(
        comfy,
        "list_models",
        lambda: [
            {
                "kind": "image",
                "family": "sdxl",
                "name": "Illustrious v1",
                "file": ckpt.name,
                "path": str(ckpt),
            }
        ],
    )

    cat = server._pc_transfer_catalog()
    sd_items = [m for m in cat["models"] if m["kind"] == "sd"]
    assert len(sd_items) == 1
    assert sd_items[0]["convertible"] is True
    assert sd_items[0]["fp4_est_bytes"] < sd_items[0]["fp8_est_bytes"] < sd_items[0]["size_bytes"]

    p_fp8, fn_fp8 = server._resolve_pc_transfer_file({"kind": ["sd"], "file": [ckpt.name], "format": ["fp8"]})
    assert fn_fp8 == "illustrious_v1_fp8.safetensors"
    assert p_fp8.is_file()

    p_fp4, fn_fp4 = server._resolve_pc_transfer_file({"kind": ["sd"], "file": [ckpt.name], "format": ["fp4"]})
    assert fn_fp4 == "illustrious_v1_q4_0.gguf"
    assert p_fp4.is_file()

    # Verify zero proprietary third-party branding on MiniLlama's own SD engine & Adreno TDR fixes present
    root = Path(__file__).resolve().parent.parent
    engine_kt = (root / "mobile" / "android" / "app" / "src" / "main" / "java" / "com" / "minillama" / "app" / "OnDeviceEngine.kt").read_text("utf-8")
    dash = (root / "minillama" / "assets" / "dashboard.html").read_text("utf-8")
    assert "StrataSD" not in engine_kt
    assert "Strata Turbo" not in engine_kt
    assert "Strata Balanced" not in engine_kt
    assert "StrataSD" not in dash
    assert 'GGML_VK_MAX_NODES_PER_SUBMIT' in engine_kt
    assert 'GGML_VK_SERIALIZE_SUBMISSIONS' in engine_kt
    assert 'GGML_VK_DISABLE_COOPMAT' in engine_kt
    assert '"--conv-direct", "off"' in engine_kt
    assert 'id="pc-transfer-sd-format"' in dash






