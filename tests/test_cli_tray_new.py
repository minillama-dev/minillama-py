"""Tests for new CLI subcommands (lan, music, image, video, gallery, search, engine auto-update) and tray menus."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from ml_helpers import iso  # noqa: F401 - shared isolated config fixture
from minillama import cli, engines, lan, media, websearch


def test_cli_lan_commands(iso, monkeypatch, capsys):
    assert cli.main(["lan", "on", "--manual"]) == 0
    out = capsys.readouterr().out
    assert "Phone link: ON" in out
    assert lan.rotation_mode() == "manual"

    assert cli.main(["lan", "rotation", "daily"]) == 0
    assert lan.rotation_mode() == "daily"

    assert cli.main(["lan", "code", "--refresh"]) == 0
    code_out = capsys.readouterr().out
    assert "Pairing code:" in code_out

    assert cli.main(["lan", "status"]) == 0
    st_out = capsys.readouterr().out
    assert "Phone link: ON" in st_out
    assert "Rotation:   daily" in st_out

    assert cli.main(["lan", "off"]) == 0
    assert not lan.is_enabled()


def test_cli_engine_all_status_update_and_auto_update(iso, monkeypatch, capsys):
    monkeypatch.setattr(engines, "all_status", lambda online=False: [
        {"id": "llamacpp", "name": "llama.cpp", "kind": "llm", "installed": True, "version": "b1", "latest": "b2", "update_available": True},
        {"id": "comfyui", "name": "ComfyUI", "kind": "media", "installed": True, "version": "abc", "latest": "abc", "update_available": False},
    ])
    assert cli.main(["engine", "list"]) == 0
    out = capsys.readouterr().out
    assert "comfyui" in out
    assert "Auto-update mode:" in out

    assert cli.main(["engine", "auto-update", "auto"]) == 0
    assert engines.auto_update_mode() == "auto"

    started = []
    monkeypatch.setattr(engines, "start_update", lambda eid: started.append(eid) or {"state": "running"})
    monkeypatch.setattr(engines, "wait_update", lambda timeout=1800: {
        "state": "done",
        "results": {"llamacpp": {"ok": True, "status": "updated"}, "comfyui": {"ok": True, "status": "portable"}},
    })
    assert cli.main(["engine", "update", "all"]) == 0
    assert started == ["all"]
    upd_out = capsys.readouterr().out
    assert "llamacpp: updated" in upd_out
    assert "comfyui: portable" in upd_out


def test_cli_music_image_video_mocked_daemon(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "seed.mp3"
    audio.write_bytes(b"ID3" + b"\x00" * 64)
    pic = tmp_path / "ref.png"
    pic.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    calls = []
    monkeypatch.setattr(cli, "_need_daemon", lambda spawn=False: True)
    monkeypatch.setattr(cli, "_upload_multipart", lambda port, path, field, fp: {"id": f"up_{field}"})

    def fake_call(method, path, body=None, timeout=5):
        calls.append((method, path, body))
        if method == "POST" and path == "/api/media/generate":
            return {"id": "job123", "status": "queued"}
        if method == "GET" and path == "/api/media/jobs/job123":
            return {"id": "job123", "status": "done", "progress": 100, "step": "Done",
                    "files": [{"index": 0, "name": "out.mp3", "url": "/api/media/jobs/job123/files/0"}]}
        return {}

    monkeypatch.setattr(cli, "_call", fake_call)

    assert cli.main(["music", "indie pop", "--lyrics", "[Verse]\nHi", "--audio", str(audio), "--duration", "60", "--format", "flac"]) == 0
    assert calls[0][2]["type"] == "music"
    assert calls[0][2]["mode"] == "cover"
    assert calls[0][2]["audio_id"] == "up_audio"
    assert calls[0][2]["audio_format"] == "flac"

    calls.clear()
    assert cli.main(["image", "mountain", "--aspect", "16:9", "--lora", "style.safetensors", "--upscale"]) == 0
    assert calls[0][2]["type"] == "image"
    assert calls[0][2]["aspect"] == "16:9"
    assert calls[0][2]["loras"] == ["style.safetensors"]
    assert calls[0][2]["params"]["upscale_to"] == 1080

    calls.clear()
    assert cli.main(["video", "ocean waves", "--image", str(pic), "--res", "1080", "--fps", "24"]) == 0
    assert calls[0][2]["type"] == "video"
    assert calls[0][2]["mode"] == "i2v"
    assert calls[0][2]["image_id"] == "up_image"
    assert calls[0][2]["resolution"] == "1080"
    assert calls[0][2]["params"]["fps"] == 24


def test_cli_gallery_and_search(monkeypatch, capsys):
    monkeypatch.setattr(media, "list_gallery", lambda kind=None, limit=30: [
        {"id": "outputs_abc", "kind": "music", "name": "song.mp3", "size": 2048000, "mtime": 1700000000.0},
    ])
    assert cli.main(["gallery", "list", "--kind", "music"]) == 0
    assert "outputs_abc" in capsys.readouterr().out

    deleted = []
    monkeypatch.setattr(media, "delete_gallery_file", lambda uid: deleted.append(uid) or {"deleted": True, "id": uid, "name": "song.mp3"})
    assert cli.main(["gallery", "rm", "outputs_abc", "-y"]) == 0
    assert deleted == ["outputs_abc"]

    monkeypatch.setattr(websearch, "search", lambda q, max_results=5: [
        {"title": "MiniLlama", "url": "https://example.org", "snippet": "Local AI manager"},
    ])
    assert cli.main(["search", "local", "ai"]) == 0
    assert "https://example.org" in capsys.readouterr().out


def test_tray_contains_new_menus_and_preserves_recovery_markers():
    import importlib.util
    tray_path = Path(__file__).parents[1] / "minillama" / "tray.py"
    src = tray_path.read_text("utf-8")
    assert "server.public_port()" in src
    assert 'pystray.MenuItem("Open dashboard"' in src
    assert "studios_menu" in src
    assert "engines_menu" in src
    assert "Pairing code:" in src
    assert "Update all installed engines" in src
    compile(src, str(tray_path), "exec")
    assert importlib.util.find_spec("minillama.tray") is not None
