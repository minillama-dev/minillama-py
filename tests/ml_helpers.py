"""Shared helpers for the MiniLlama (Dev) tests. No network, no real config, no real models."""
import json
import os
from pathlib import Path

import numpy as np
import pytest


def make_gguf(path, arch="llama", ctx=4096, layers=4, experts=0, heads=8, kv_heads=2, emb=64, extra_tensor="blk.0.x"):
    from gguf import GGUFWriter
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), arch)
    w.add_context_length(ctx)
    w.add_block_count(layers)
    w.add_embedding_length(emb)
    w.add_head_count(heads)
    w.add_head_count_kv(kv_heads)
    if experts:
        w.add_expert_count(experts)
        w.add_expert_used_count(2)
    w.add_tensor(extra_tensor, np.zeros((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return Path(path)


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """Redirect APPDATA/LOCALAPPDATA/USERPROFILE to tmp so the real config and models are never touched."""
    for k, sub in (("APPDATA", "Roaming"), ("LOCALAPPDATA", "Local"), ("USERPROFILE", "Home")):
        d = tmp_path / sub
        d.mkdir()
        monkeypatch.setenv(k, str(d))
    # Also isolate XDG/Linux data paths; APPDATA variables are Windows-only.
    private_data = tmp_path / "MiniLlamaData"
    private_data.mkdir()
    monkeypatch.setenv("MINILLAMA_HOME", str(private_data))
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    from minillama import config, server
    cfg = config.load()
    cfg["port"] = server.free_port()
    cfg["internal_port"] = server.free_port()
    config.save(cfg)
    return tmp_path