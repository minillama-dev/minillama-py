import json
import os
from pathlib import Path

import pytest

from ml_helpers import iso, make_gguf  # noqa: F401
from minillama import models, net


def test_read_meta_dense_and_moe(iso):
    d = models.models_dir()
    make_gguf(d / "dense.gguf", ctx=8192, layers=6)
    make_gguf(d / "moe.gguf", arch="llama", experts=16)
    a = models.resolve("dense")
    assert (a.arch, a.max_ctx, a.n_layer, a.is_moe) == ("llama", 8192, 6, False)
    assert a.n_head_kv == 2 and a.head_dim == 8 and a.size > 0
    b = models.resolve("moe")
    assert b.is_moe and b.expert_count == 16 and b.expert_used == 2


def test_list_hides_mmproj_and_split_tails(iso):
    d = models.models_dir()
    make_gguf(d / "a.gguf")
    make_gguf(d / "a.mmproj.gguf")
    make_gguf(d / "big-00001-of-00002.gguf")
    make_gguf(d / "big-00002-of-00002.gguf")
    names = [m.name for m in models.list_models()]
    assert names == ["a", "big"]
    assert models.resolve("a").mmproj


def test_resolve_name_styles(iso):
    d = models.models_dir()
    make_gguf(d / "hf.co-LiquidAI-LFM3-VL-2B-GGUF-Q8_0.gguf")
    make_gguf(d / "hf.co-Abiray-Inkling-GGUF-Q8_0.gguf")
    make_gguf(d / "hf.co-Abiray-Inkling-GGUF-Q4_K_M.gguf")
    assert models.resolve("hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q8_0").name.endswith("LFM3-VL-2B-GGUF-Q8_0")
    assert models.resolve("liquidai/lfm3-vl-2b-gguf:q8_0").name.endswith("Q8_0")
    assert models.resolve("hf.co-Abiray-Inkling-GGUF-Q8_0").name.endswith("Q8_0")
    assert models.resolve("hf.co/Abiray/Inkling-GGUF:Q4_K_M").name.endswith("Q4_K_M")
    with pytest.raises(KeyError, match="ambiguous"):
        models.resolve("Abiray/Inkling-GGUF")
    with pytest.raises(KeyError, match="not found"):
        models.resolve("nope/nothing:Q8_0")


def test_parse_repo_spec():
    assert models.parse_repo_spec("hf.co/a/b:Q8_0") == ("a/b", "Q8_0")
    assert models.parse_repo_spec("a/b") == ("a/b", None)
    assert models.parse_repo_spec("https://huggingface.co/a/b:Q4") == ("a/b", "Q4")
    with pytest.raises(ValueError):
        models.parse_repo_spec("justname")


SIBLINGS = [
    {"rfilename": "README.md"},
    {"rfilename": "m-Q8_0.gguf", "size": 100, "lfs": {"sha256": "ab" * 32, "size": 100}},
    {"rfilename": "m-Q4_K_M.gguf", "size": 50},
    {"rfilename": "mmproj-BF16.gguf", "size": 10},
    {"rfilename": "mmproj-F16.gguf", "size": 11},
]


class FakeResp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._d


def fake_net(monkeypatch, siblings, calls):
    def get(url, **kw):
        calls.append(("get", url))
        return FakeResp({"siblings": siblings})

    def download(url, dest, **kw):
        calls.append(("dl", url, Path(dest).name, kw.get("sha256"), kw.get("resume")))
        make_gguf(dest)
        return Path(dest)

    monkeypatch.setattr(net, "get", get)
    monkeypatch.setattr(net, "download", download)


def test_pull_picks_quant_and_f16_mmproj(iso, monkeypatch):
    calls = []
    fake_net(monkeypatch, SIBLINGS, calls)
    info = models.pull("hf.co/user/repo:Q8_0")
    assert info.name == "hf.co-user-repo-Q8_0"
    assert info.mmproj and info.mmproj.endswith("hf.co-user-repo-Q8_0.mmproj.gguf")
    dls = [c for c in calls if c[0] == "dl"]
    assert [c[1].rsplit("/", 1)[-1] for c in dls] == ["m-Q8_0.gguf", "mmproj-F16.gguf"]
    assert dls[0][1] == "https://huggingface.co/user/repo/resolve/main/m-Q8_0.gguf"
    assert dls[0][3] == "ab" * 32 and dls[0][4] is True
    assert not list(models.models_dir().glob("*.part"))
    assert models.resolve("user/repo:Q8_0").name == info.name


def test_pull_split_files(iso, monkeypatch):
    calls = []
    sib = [{"rfilename": f"x-Q4_K_M-0000{i}-of-00003.gguf", "size": 5} for i in (1, 2, 3)]
    fake_net(monkeypatch, sib, calls)
    info = models.pull("u/r:Q4_K_M", mmproj=True)
    names = sorted(p.name for p in models.models_dir().glob("*.gguf"))
    assert names == [f"hf.co-u-r-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    assert info.path.endswith("00001-of-00003.gguf") and info.name == "hf.co-u-r-Q4_K_M"
    assert info.mmproj is None


def test_pull_unknown_quant(iso, monkeypatch):
    fake_net(monkeypatch, SIBLINGS, [])
    with pytest.raises(LookupError, match="no .gguf matching"):
        models.pull("u/r:IQ1_S")


def test_pull_blocked_host_propagates(iso, monkeypatch):
    def deny(url, **kw):
        raise net.WhitelistError(url, "evil.example")
    monkeypatch.setattr(net, "get", deny)
    with pytest.raises(net.WhitelistError):
        models.pull("u/r:Q8_0")


def _ollama_store(root: Path, with_bad=False):
    (root / "blobs").mkdir(parents=True)
    make_gguf(root / "blobs" / "sha256-aaa")
    make_gguf(root / "blobs" / "sha256-bbb")
    (root / "blobs" / "sha256-ccc").write_bytes(b"NOTGGUF" * 10)
    def man(path, layers):
        p = root / "manifests" / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"layers": layers}))
    mm = "application/vnd.ollama.image.model"
    man("registry.ollama.ai/library/llama3/8b", [{"mediaType": mm, "digest": "sha256:aaa"}])
    man("hf.co/user/repo/Q8_0", [{"mediaType": mm, "digest": "sha256:bbb"},
                                 {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:aaa"}])
    if with_bad:
        man("registry.ollama.ai/library/bad/latest", [{"mediaType": mm, "digest": "sha256:ccc"}])


def test_takeover_ollama_hard_links_all_hosts(iso):
    store = iso / "ollama"
    _ollama_store(store, with_bad=True)
    before = {p.name: p.read_bytes() for p in (store / "blobs").iterdir()}
    res = models.takeover_ollama(store)
    assert res["found"] == 2 and res["ok"] is True      # the non-GGUF blob is skipped
    names = {m["name"] for m in res["models"]}
    assert names == {"llama3-8b", "hf.co-user-repo-Q8_0"}
    assert all(m["mode"] == "link" for m in res["models"])
    d = models.models_dir()
    assert os.stat(d / "llama3-8b.gguf").st_nlink >= 2
    assert (d / "hf.co-user-repo-Q8_0.mmproj.gguf").exists()
    assert before == {p.name: p.read_bytes() for p in (store / "blobs").iterdir()}   # source untouched
    again = models.takeover_ollama(store)                  # idempotent
    assert again["ok"] and all(m["mode"] == "exists" for m in again["models"])


def test_takeover_ollama_none_found_is_not_ok(iso):
    res = models.takeover_ollama(iso / "missing")
    assert res == {"store": str(iso / "missing"), "found": 0, "models": [], "ok": False}
    (iso / "empty" / "manifests").mkdir(parents=True)
    assert models.takeover_ollama(iso / "empty")["ok"] is False


def test_import_lmstudio(iso):
    root = iso / "lms"
    make_gguf(root / "pub" / "repo" / "q.Q4_K_M.gguf")
    make_gguf(root / "pub" / "repo" / "mmproj-q.gguf")
    res = models.import_lmstudio(dirs=[root])
    assert len(res) == 1 and res[0]["error"] is None
    m = models.list_models()
    assert len(m) == 1 and m[0].mmproj


def test_rm_deletes_with_mmproj_and_reports_shared(iso):
    d = models.models_dir()
    src = make_gguf(iso / "other.gguf")
    os.link(src, d / "m.gguf")
    make_gguf(d / "m.mmproj.gguf")
    info = models.resolve("m")
    assert models.shared_links(info) > 1
    res = models.rm("m")
    assert res["mode"] == "delete" and res["shared"] and len(res["files"]) == 2
    assert not (d / "m.gguf").exists() and not (d / "m.mmproj.gguf").exists()
    assert src.exists()                                    # the other link survives


def test_rm_trash_mode_and_trash_ops(iso):
    d = models.models_dir()
    make_gguf(d / "t.gguf")
    res = models.rm("t", trash=True)
    assert res["mode"] == "trash" and not (d / "t.gguf").exists()
    items = models.trash_list()
    assert len(items) == 1 and items[0]["name"].endswith("-t.gguf")
    assert models.trash_empty() > 0
    assert models.trash_list() == []


def test_rm_never_touches_files_outside_models_dir(iso):
    outside = make_gguf(iso / "outside.gguf")
    info = models.ModelInfo(name="outside", path=str(outside))
    assert models.model_files(info) == []
    assert outside.exists()