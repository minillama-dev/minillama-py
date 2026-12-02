"""Cross-platform pieces: hw detection parsing, engine asset picking/extraction, config folders."""

from __future__ import annotations

import io
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from minillama import config, engine, hw

TAG = "b12633"
NAMES = [
    "cudart-llama-b12633-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart-llama-b12633-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-13.5-x64.zip",
    "llama-b12633-bin-macos-arm64.tar.gz",
    "llama-b12633-bin-macos-x64.tar.gz",
    "llama-b12633-bin-ubuntu-26.04-s390x.tar.gz",
    "llama-b12633-bin-ubuntu-arm64.tar.gz",
    "llama-b12633-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "llama-b12633-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "llama-b12633-bin-ubuntu-openvino-2026.4.1-x64.tar.gz",
    "llama-b12633-bin-ubuntu-rocm-10.0-x64.tar.gz",
    "llama-b12633-bin-ubuntu-sycl-fp16-x64.tar.gz",
    "llama-b12633-bin-ubuntu-sycl-fp32-x64.tar.gz",
    "llama-b12633-bin-ubuntu-vulkan-x64.tar.gz",
    "llama-b12633-bin-ubuntu-x64.tar.gz",
    "llama-b12633-bin-win-cpu-x64.zip",
    "llama-b12633-bin-win-cuda-12.4-x64.zip",
    "llama-b12633-bin-win-cuda-13.5-x64.zip",
    "llama-b12633-bin-win-opencl-adreno-arm64.zip",
    "llama-b12633-bin-win-rocm-10.0-x64.zip",
    "llama-b12633-bin-win-vulkan-x64.zip",
    "llama-b12633-ui.tar.gz",
    "llama-b12633-xcframework.zip",
]
RELEASE = {"tag_name": TAG, "draft": False,
           "assets": [{"name": n, "browser_download_url": f"https://github.com/x/{n}"} for n in NAMES]}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    return tmp_path


@pytest.mark.parametrize("target,limit,expected", [
    (("windows", "x64", "cuda"), (13, 5), "llama-b12633-bin-win-cuda-13.5-x64.zip"),
    (("windows", "x64", "cuda"), (12, 8), "llama-b12633-bin-win-cuda-12.4-x64.zip"),
    (("windows", "x64", "vulkan"), None, "llama-b12633-bin-win-vulkan-x64.zip"),
    (("windows", "x64", "rocm"), None, "llama-b12633-bin-win-rocm-10.0-x64.zip"),
    (("windows", "x64", "cpu"), None, "llama-b12633-bin-win-cpu-x64.zip"),
    (("linux", "x64", "cuda"), (13, 5), "llama-b12633-bin-ubuntu-cuda-13.5-x64.tar.gz"),
    (("linux", "x64", "rocm"), None, "llama-b12633-bin-ubuntu-rocm-10.0-x64.tar.gz"),
    (("linux", "x64", "sycl"), None, "llama-b12633-bin-ubuntu-sycl-fp32-x64.tar.gz"),
    (("linux", "x64", "cpu"), None, "llama-b12633-bin-ubuntu-x64.tar.gz"),
    (("linux", "arm64", "cpu"), None, "llama-b12633-bin-ubuntu-arm64.tar.gz"),
    (("macos", "arm64", "metal"), None, "llama-b12633-bin-macos-arm64.tar.gz"),
    (("macos", "x64", "metal"), None, "llama-b12633-bin-macos-x64.tar.gz"),
])
def test_pick_asset_every_target(monkeypatch, target, limit, expected):
    monkeypatch.setattr(engine, "_cuda_limit", lambda: limit or (13, 5))
    assert engine._pick_asset(RELEASE, *target)["name"] == expected


def test_parse_asset_skips_unsupported():
    for n in ("llama-b12633-ui.tar.gz", "llama-b12633-xcframework.zip",
              "llama-b12633-bin-ubuntu-openvino-2026.4.1-x64.tar.gz",
              "llama-b12633-bin-win-opencl-adreno-arm64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip"):
        assert engine.parse_asset(n) is None


def test_cudart_matches_os_and_version():
    assert engine._pick_cudart_asset(RELEASE, "13.5", "windows", "x64")["name"] == "cudart-llama-bin-win-cuda-13.5-x64.zip"
    assert engine._pick_cudart_asset(RELEASE, "12.8", "linux", "x64")["name"].endswith("ubuntu-cuda-12.8-x64.tar.gz")
    assert engine._pick_cudart_asset(RELEASE, None, "linux", "x64") is None


def test_fallback_to_vulkan_when_backend_missing(monkeypatch):
    monkeypatch.setattr(engine, "_list_releases", lambda: [RELEASE])
    tag, _rel, asset = engine._latest_for("linux", "arm64", "rocm")
    assert tag == TAG and asset["name"] == "llama-b12633-bin-ubuntu-arm64.tar.gz"  # no arm64 rocm/vulkan here -> cpu
    _t, _r, asset = engine._latest_for("windows", "x64", "sycl")
    assert asset["backend"] == "vulkan"


def test_config_backend_override(monkeypatch):
    config.update(backend="vulkan")
    assert engine.target()[2] == "vulkan"
    config.update(backend="auto")
    monkeypatch.setattr(hw, "best_backend", lambda gpus=None: "metal")
    assert engine.target()[2] == "metal"


def _tar(path: Path, entries):
    with tarfile.open(path, "w:gz") as tf:
        for name, kind, data in entries:
            info = tarfile.TarInfo(name)
            if kind == "file":
                info.size = len(data)
                info.mode = 0o755
                tf.addfile(info, io.BytesIO(data))
            elif kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = data
                tf.addfile(info)


def test_tar_extract_strips_root_and_keeps_links(tmp_path):
    arc = tmp_path / "a.tar.gz"
    _tar(arc, [("llama-b1/llama-server", "file", b"bin"), ("llama-b1/libx.so.1.0", "file", b"lib"),
               ("llama-b1/libx.so.1", "sym", "libx.so.1.0")])
    dest = tmp_path / "out"
    engine._safe_extract(arc, dest)
    assert (dest / "llama-server").read_bytes() == b"bin"
    assert (dest / "libx.so.1").read_bytes() == b"lib"
    if os.name != "nt":
        assert os.access(dest / "llama-server", os.X_OK)


@pytest.mark.parametrize("entries", [
    [("../evil", "file", b"x")],
    [("root/ok", "file", b"x"), ("root/link", "sym", "../../outside")],
])
def test_tar_extract_refuses_escape(tmp_path, entries):
    arc = tmp_path / "bad.tar.gz"
    _tar(arc, entries)
    with pytest.raises(engine.EngineError):
        engine._safe_extract(arc, tmp_path / "out")


def test_zip_extract_still_works(tmp_path):
    arc = tmp_path / "a.zip"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("top/llama-server.exe", b"exe")
        zf.writestr("top/ggml.dll", b"dll")
    engine._safe_extract(arc, tmp_path / "out")
    assert (tmp_path / "out" / "llama-server.exe").read_bytes() == b"exe"


def test_config_dirs_per_os(monkeypatch, tmp_path):
    monkeypatch.delenv("MINILLAMA_HOME", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setattr(config, "_platform", lambda: "windows")
    assert config.app_dir() == tmp_path / "Roaming" / "MiniLlama"
    assert config.data_dir() == tmp_path / "Local" / "MiniLlama"
    monkeypatch.setattr(config, "_platform", lambda: "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xc"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xd"))
    assert config.app_dir() == tmp_path / "xc" / "minillama"
    assert config.data_dir() == tmp_path / "xd" / "minillama"
    monkeypatch.setattr(config, "_platform", lambda: "macos")
    assert config.app_dir() == Path.home() / "Library" / "Application Support" / "MiniLlama"
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "custom"))
    assert config.app_dir() == config.data_dir() == tmp_path / "custom"


NVSMI = ("0, NVIDIA GeForce RTX 5070 Ti, 16303, 15000, 1303, 12.0, 621.24, 4, 16\n"
         "1, NVIDIA RTX A4000, 16376, 16000, 376, 8.6, 621.24, 3, 1\n")


def test_nvidia_parse_and_link_score(monkeypatch):
    monkeypatch.setattr(hw, "_run", lambda cmd, timeout=10: NVSMI if "--query-gpu" in " ".join(cmd) else "")
    gpus = hw._nvidia()
    assert [g["name"] for g in gpus] == ["NVIDIA GeForce RTX 5070 Ti", "NVIDIA RTX A4000"]
    assert gpus[0]["vram_mb"] == 16303 and gpus[1]["pcie_width"] == 1 and gpus[0]["backend"] == "cuda"
    assert hw.link_score(gpus[0]) > hw.link_score(gpus[1]) > 0


def test_cuda_max_version(monkeypatch):
    hw.cuda_max_version.cache_clear()
    monkeypatch.setattr(hw, "_run", lambda cmd, timeout=10: "| NVIDIA-SMI 621.24  Driver Version: 621.24  CUDA Version: 13.5 |")
    assert hw.cuda_max_version() == (13, 5)
    hw.cuda_max_version.cache_clear()
    # Driver 621+ prints "CUDA UMD Version" instead.
    monkeypatch.setattr(hw, "_run", lambda cmd, timeout=10: "| NVIDIA-SMI 621.24  KMD Version: 621.24  CUDA UMD Version: 13.5 |")
    assert hw.cuda_max_version() == (13, 5)
    hw.cuda_max_version.cache_clear()


def test_list_devices_parse(monkeypatch):
    out = ("Available devices:\n  CUDA0: NVIDIA GeForce RTX 5070 Ti (16302 MiB, 14980 MiB free)\n"
           "  CUDA1: NVIDIA RTX A4000 (16375 MiB, 16100 MiB free)\n")
    monkeypatch.setattr(hw, "_run", lambda cmd, timeout=10: out)
    devs = hw.list_devices("llama-server")
    assert devs == [{"id": "CUDA0", "name": "NVIDIA GeForce RTX 5070 Ti", "total_mb": 16302, "free_mb": 14980},
                    {"id": "CUDA1", "name": "NVIDIA RTX A4000", "total_mb": 16375, "free_mb": 16100}]


@pytest.mark.parametrize("osn,gpus,cuda,expected", [
    ("windows", [], None, "cpu"),
    ("windows", [{"backend": "cuda"}], (13, 5), "cuda"),
    ("windows", [{"backend": "cuda"}], None, "vulkan"),
    ("windows", [{"backend": "vulkan"}], None, "vulkan"),
    ("macos", [{"backend": "metal"}], None, "metal"),
])
def test_best_backend(monkeypatch, osn, gpus, cuda, expected):
    monkeypatch.setattr(hw, "os_name", lambda: osn)
    monkeypatch.setattr(hw, "cuda_max_version", lambda: cuda)
    assert hw.best_backend(gpus) == expected


def test_detect_gpus_never_raises_without_tools(monkeypatch):
    monkeypatch.setattr(hw, "_run", lambda cmd, timeout=10: "")
    assert isinstance(hw.detect_gpus(), list)
    s = hw.summary()
    assert s["os"] in ("windows", "linux", "macos") or s["os"] == sys.platform


def test_optional_speed_flags_are_only_added_when_configured(monkeypatch):
    from minillama import performance
    help_text = "--backend-sampling --prio N --prio-batch N --numa TYPE"
    args = performance.profile_args({"backend_sampling": True, "process_priority": "high",
                                     "numa_mode": "isolate"}, help_text, "turbo")
    assert "--backend-sampling" in args
    assert args[args.index("--prio") + 1] == "2"
    assert args[args.index("--prio-batch") + 1] == "1"
    assert args[args.index("--numa") + 1] == "isolate"
