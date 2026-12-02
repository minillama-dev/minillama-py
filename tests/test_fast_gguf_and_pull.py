"""Tests for fast binary GGUF header reading, concurrent scan dedup, and pull/resume hardening."""
from __future__ import annotations

import struct
import threading
import time
from pathlib import Path

from minillama import models, net, puller


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_minimal_gguf(path: Path, *, arch: str = "llama", ctx: int = 32768, layers: int = 16,
                        n_tokens: int = 2000) -> Path:
    """Create a valid GGUF v3 file with a large tokenizer array and two tensors."""
    kvs: list[bytes] = []

    def add_str(k: str, v: str):
        kvs.append(_pack_gguf_str(k) + struct.pack("<I", 8) + _pack_gguf_str(v))

    def add_u32(k: str, v: int):
        kvs.append(_pack_gguf_str(k) + struct.pack("<II", 4, v))

    def add_str_array(k: str, vals: list[str]):
        body = b"".join(_pack_gguf_str(x) for x in vals)
        kvs.append(_pack_gguf_str(k) + struct.pack("<IIQ", 9, 8, len(vals)) + body)

    add_str("general.architecture", arch)
    add_u32(f"{arch}.context_length", ctx)
    add_u32(f"{arch}.block_count", layers)
    add_u32(f"{arch}.attention.head_count", 8)
    add_u32(f"{arch}.attention.head_count_kv", 2)
    add_u32(f"{arch}.embedding_length", 1024)
    add_str_array("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(n_tokens)])

    tensors = [
        _pack_gguf_str("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 1024, 1024, 0, 0),
        _pack_gguf_str("nextn.head.weight") + struct.pack("<IQQIQ", 2, 128, 1024, 0, 4194304),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    path.write_bytes(header + b"".join(kvs) + b"".join(tensors))
    return path


def test_fast_gguf_reader_skips_tokenizer_and_reads_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr("minillama.config.data_dir", lambda: tmp_path)
    models._META_CACHE = None
    g = _write_minimal_gguf(tmp_path / "fast.gguf", arch="qwen3", ctx=131072, layers=32, n_tokens=5000)

    raw = models._read_fields_fast(g)
    assert raw is not None
    assert raw["general.architecture"] == "qwen3"
    assert raw["qwen3.context_length"] == 131072
    assert "tokenizer.ggml.tokens" not in raw
    assert "blk.0.attn_q.weight" in raw["__tensor_names__"]
    assert raw["__block_tensor_bytes__"]["0"] == 1024 * 1024 * 4

    meta = models.read_meta(g, force=True)
    assert meta["arch"] == "qwen3"
    assert meta["max_ctx"] == 131072
    assert meta["n_layer"] == 32
    assert meta["n_head_kv"] == 2
    assert meta["head_dim"] == 128
    assert meta["has_mtp"] is True


def test_read_meta_deduplicates_concurrent_scans(tmp_path, monkeypatch):
    monkeypatch.setattr("minillama.config.data_dir", lambda: tmp_path)
    models._META_CACHE = None
    g = _write_minimal_gguf(tmp_path / "dedup.gguf", arch="llama", ctx=8192, layers=8, n_tokens=100)

    calls = []
    orig_scan = models._scan_meta

    def slow_scan(p):
        calls.append(p)
        time.sleep(0.15)
        return orig_scan(p)

    monkeypatch.setattr(models, "_scan_meta", slow_scan)

    results = []
    threads = [threading.Thread(target=lambda: results.append(models.read_meta(g))) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert len(results) == 5
    assert all(r["arch"] == "llama" and r["max_ctx"] == 8192 for r in results)
    assert len(calls) == 1


def test_parse_repo_spec_handles_hf_urls():
    assert models.parse_repo_spec("https://hf.co/user/repo:Q4_K_M") == ("user/repo", "Q4_K_M")
    assert models.parse_repo_spec("https://huggingface.co/user/repo/tree/main") == ("user/repo", None)
    assert models.parse_repo_spec("https://huggingface.co/user/repo/blob/main/model-Q4_K_M.gguf") == (
        "user/repo",
        "model-Q4_K_M",
    )


def test_net_download_recovers_from_http_416(tmp_path, monkeypatch):
    dest = tmp_path / "stale.gguf.part"
    dest.write_bytes(b"stale-extra-bytes-longer-than-remote")

    calls = []

    class FakeResp:
        def __init__(self, status_code: int, content: bytes = b""):
            self.status_code = status_code
            self.content = content
            self.headers = {"Content-Length": str(len(content))}
            self.raw = None

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def close(self):
            pass

    def fake_get(url, **kw):
        calls.append(kw.get("headers"))
        if kw.get("headers") and "Range" in kw["headers"]:
            return FakeResp(416)
        return FakeResp(200, b"GGUF-fresh-body")

    monkeypatch.setattr(net, "get", fake_get)
    out = net.download("https://huggingface.co/u/r/resolve/main/m.gguf", dest, resume=True)
    assert out.read_bytes() == b"GGUF-fresh-body"
    assert len(calls) == 2


def test_puller_logs_and_tracks_completion(monkeypatch):
    puller.reset()
    fake_info = models.ModelInfo(name="u-r-Q4_K_M", path="x.gguf", arch="llama", max_ctx=8192, size=100)
    monkeypatch.setattr(models, "pull", lambda spec, progress=None, mmproj=True: (progress(50, 100), progress(100, 100), fake_info)[-1])
    puller.start_pull("u/r:Q4_K_M")
    st = puller.wait_pull(timeout=5)
    assert st["state"] == "done"
    assert st["progress"] == 100
    assert st["model"]["name"] == "u-r-Q4_K_M"
