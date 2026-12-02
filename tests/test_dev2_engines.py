"""Dev 2: engines.py (other engines, online support cache, multi-GPU)."""
import json
import types
from pathlib import Path

import pytest


@pytest.fixture
def eng(tmp_path, monkeypatch):
    monkeypatch.setenv("MINILLAMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    from minillama import comfy, engines, hw, puller
    engines._reset_update_state()
    puller.reset()
    monkeypatch.setattr(comfy, "running", lambda: False)
    monkeypatch.setattr(engines.shutil, "which", lambda n: None)
    monkeypatch.setattr(hw, "detect_gpus", lambda: [
        {"index": 0, "vendor": "nvidia", "name": "RTX 5070 Ti", "vram_mb": 16303, "pcie_width": 16},
        {"index": 1, "vendor": "nvidia", "name": "RTX A4000", "vram_mb": 16376, "pcie_width": 1}])
    monkeypatch.setattr(hw, "link_score", lambda g: g.get("pcie_width", 16))
    monkeypatch.setattr(hw, "best_backend", lambda gpus=None: "cuda")
    yield engines
    engines.wait_update(timeout=5)
    engines._reset_update_state()
    puller.wait_pull(timeout=5)
    puller.reset()


def M(name="m", arch="inkling2_loop", path="C:/m/x.gguf", mmproj=None):
    return types.SimpleNamespace(name=name, arch=arch, path=path, mmproj=mmproj)


class Resp:
    def __init__(self, text="", js=None):
        self.text, self._js = text, js
    def raise_for_status(self):
        pass
    def json(self):
        return self._js


def fake_net(monkeypatch, eng, tags, files):
    calls = []
    def get(url, **kw):
        calls.append(url)
        if "api.github.com" in url:
            repo = url.split("/repos/")[1].split("/releases")[0]
            return Resp(js={"tag_name": tags[repo], "assets": []})
        for k, v in files.items():
            if url.endswith(k):
                return Resp(text=v)
        raise AssertionError(url)
    monkeypatch.setattr(eng.net, "get", get)
    return calls


FILES = {
    "local-models.mjs": "const ENGINE_ARCHITECTURES=new Set(['qwen4exp','inkling2_loop']);",
    "koboldcpp/k1/src/llama-arch.cpp": '{ LLM_ARCH_LLAMA, "llama" },{ LLM_ARCH_Q, "qwen35moe" },',
    "ik_llama.cpp/i1/src/llama-arch.cpp": '{ LLM_ARCH_I, "inkling2_loop" },{ LLM_ARCH_UNKNOWN, "(unknown)" },',
}
TAGS = {"Niko1221/Strata": "v1", "LostRuins/koboldcpp": "k1", "Thireus/ik_llama.cpp": "i1"}


def test_registry_order(eng):
    assert list(eng.ENGINES) == ["llamacpp", "strata", "koboldcpp", "ik_llama"]


def test_parsers(eng):
    assert eng.parse_strata_arches("x ENGINE_ARCHITECTURES = new Set(['a', \"b\"]);") == ["a", "b"]
    assert eng.parse_llama_arches('{ LLM_ARCH_A, "a" }, {LLM_ARCH_UNKNOWN,"(unknown)"}') == ["a"]


def test_default_refresh_is_offline(eng, monkeypatch):
    def boom(url, **kw):
        raise AssertionError("network on boot path")
    monkeypatch.setattr(eng.net, "get", boom)
    r = eng.refresh_support()
    assert all(v.startswith("cached") for v in r.values())


def test_builtin_fallback_before_refresh(eng):
    assert eng.ENGINES["strata"].supports(M())
    assert not eng.ENGINES["strata"].supports(M(arch="llama"))
    assert not eng.ENGINES["strata"].supports(M(path="C:/m/x.safetensors"))


def test_refresh_reads_online_and_caches(eng, monkeypatch):
    fake_net(monkeypatch, eng, TAGS, FILES)
    r = eng.refresh_support(online=True)
    assert all("updated" in v for v in r.values()), r
    c = json.loads((eng.config.data_dir() / "engine_support.json").read_text())
    assert c["strata"]["arches"] == ["inkling2_loop", "qwen4exp"]
    assert c["koboldcpp"]["arches"] == ["llama", "qwen35moe"]
    assert c["ik_llama"]["arches"] == ["inkling2_loop"]
    # now driven by the cache, not the built-in list
    assert [e.id for e in eng.supported(M(arch="qwen35moe"))] == ["koboldcpp"]
    assert [e.id for e in eng.supported(M(arch="inkling2_loop"))] == ["strata", "ik_llama"]


def test_refresh_only_rebuilds_after_user_update(eng, monkeypatch):
    fake_net(monkeypatch, eng, TAGS, FILES)
    eng.refresh_support(online=True)
    calls = fake_net(monkeypatch, eng, {**TAGS, "LostRuins/koboldcpp": "k2"},
                     {**FILES, "koboldcpp/k2/src/llama-arch.cpp": '{ LLM_ARCH_G, "gemma9" },'})
    r = eng.refresh_support(online=True)
    assert all("cached" in v for v in r.values()), r
    assert all("api.github.com" in u for u in calls)  # only version checks
    assert eng.ENGINES["koboldcpp"].arches() == {"llama", "qwen35moe"}
    assert eng._read_cache()["_latest"]["koboldcpp"] == "k2"
    k = eng.ENGINES["koboldcpp"]
    k.path().parent.mkdir(parents=True)
    k.path().write_bytes(b"x")
    k._mark_installed("k2")  # the user updated it -> list rebuilt for k2
    assert k.arches() == {"gemma9"}
    assert "updated" in eng.refresh_support(force=True)["strata"]


def test_refresh_failure_keeps_cache(eng, monkeypatch):
    fake_net(monkeypatch, eng, TAGS, FILES)
    eng.refresh_support(online=True)
    def boom(url, **kw):
        raise OSError("offline")
    monkeypatch.setattr(eng.net, "get", boom)
    r = eng.refresh_support(online=True)
    assert all("failed" in v for v in r.values())
    assert eng.ENGINES["strata"].arches() == {"inkling2_loop", "qwen4exp"}


def test_check_updates(eng, monkeypatch):
    k = eng.ENGINES["koboldcpp"]
    k.path().parent.mkdir(parents=True)
    k.path().write_bytes(b"x")
    fake_net(monkeypatch, eng, TAGS, {**FILES, "koboldcpp/k0/src/llama-arch.cpp": '{ LLM_ARCH_L, "llama" },'})
    k._mark_installed("k0")
    eng.refresh_support(online=True)
    u = eng.check_updates()
    assert u == {"koboldcpp": {"installed": "k0", "latest": "k1", "update_available": True}}


def test_question_flow(eng):
    m = M()
    q = eng.pending_question(m)
    assert q.id == "strata"
    assert "not installed yet" in eng.question_text(q, m)
    eng.answer(m, "strata", False)
    assert eng.pending_question(m) is None
    assert eng.saved(m) == "llamacpp"


def test_prompt_off(eng):
    eng.config.update(engine_prompt=False)
    assert eng.pending_question(M()) is None


def test_chosen_never_installs(eng):
    m = M()
    eng.answer(m, "strata", True)
    assert eng.chosen(m).id == "llamacpp"  # not installed -> default


def test_set_engine(eng):
    eng.set_engine("m", "ik_llama")
    assert eng.saved(M()) == "ik_llama"
    eng.set_engine("m", "")
    assert eng.saved(M()) is None
    with pytest.raises(ValueError):
        eng.set_engine("m", "nope")


def test_strata_command_all_gpus(eng, monkeypatch):
    s = eng.ENGINES["strata"]
    monkeypatch.setattr(s, "exe", lambda: Path("C:/s/strata.exe"))
    cmd = s.command(M(), 11436, 1048576, {"cache_type": "q8_0"})
    assert cmd[cmd.index("--kv") + 1] == "int8"
    assert cmd[cmd.index("--access") + 1] == "local" and "--no-api-key" in cmd
    assert "--gpu" not in cmd  # Strata refuses --gpu together with --gpu-roles
    assert cmd[cmd.index("--gpu-roles") + 1] == "0=main,1=helper"
    assert cmd[cmd.index("--context") + 1] == "1048576"


def test_kobold_command_all_gpus(eng):
    k = eng.ENGINES["koboldcpp"]
    cmd = k.command(M(mmproj="C:/m/p.gguf"), 11436, 32768, {"cache_type": "f16"})
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    i = cmd.index("--usecublas")
    assert cmd[i + 1] == "normal" and (i + 2 == len(cmd) or not cmd[i + 2].isdigit())  # no single-GPU id
    assert cmd[cmd.index("--tensor_split") + 1: cmd.index("--tensor_split") + 3] == ["15", "15"]
    assert "--mmproj" in cmd


def test_ik_command_all_gpus(eng, monkeypatch):
    k = eng.ENGINES["ik_llama"]
    monkeypatch.setattr(k, "exe", lambda: Path("C:/ik/llama-server.exe"))
    cmd = k.command(M(), 11436, 1048576, {"cache_type": "q8_0"})
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("-c") + 1] == "1048576"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0" and "-fa" in cmd
    assert cmd[cmd.index("--split-mode") + 1] == "layer"
    assert cmd[cmd.index("-ts") + 1] == "15,15"
    assert cmd[cmd.index("-mg") + 1] == "0"  # x16 card is main
    assert "-nkvo" in cmd
    assert "CUDA_VISIBLE_DEVICES" not in k.env(M(), 1, 1, {})


def test_ik_install_both_zips(eng, monkeypatch):
    import zipfile
    k = eng.ENGINES["ik_llama"]
    tag = "main-b1-abc"
    names = k._asset_names(tag)
    rel = {"tag_name": tag, "assets": [{"name": n, "browser_download_url": "https://github.com/x/" + n, "digest": "sha256:" + n[:8]} for n in names]}
    monkeypatch.setattr(eng.net, "get", lambda url, **kw: Resp(js=rel))
    shas = []
    def dl(url, dest, **kw):
        shas.append(kw["sha256"])
        with zipfile.ZipFile(dest, "w") as z:
            if "cudart" in url:
                z.writestr("cudart64_12.dll", b"d")
            else:
                z.writestr("bin/llama-server.exe" if eng.os.name == "nt" else "bin/llama-server", b"e")
        return Path(dest)
    monkeypatch.setattr(eng.net, "download", dl)
    k.install()
    assert shas == [n[:8] for n in names]
    assert k.installed() and k.installed_version() == tag
    if eng.os.name == "nt":
        assert (k.exe().parent / "cudart64_12.dll").exists()


def test_kobold_install_checks_sha(eng, monkeypatch):
    k = eng.ENGINES["koboldcpp"]
    rel = {"tag_name": "k1", "assets": [{"name": "koboldcpp.exe", "browser_download_url": "https://github.com/x/koboldcpp.exe", "digest": "sha256:abc"}]}
    monkeypatch.setattr(eng.net, "get", lambda url, **kw: Resp(js=rel))
    got = {}
    def dl(url, dest, **kw):
        got.update(kw, url=url)
        Path(dest).write_bytes(b"exe")
        return Path(dest)
    monkeypatch.setattr(eng.net, "download", dl)
    real_os = eng.os
    class _NtOs:
        name = "nt"
        def __getattr__(self, k):
            return getattr(real_os, k)
    monkeypatch.setattr(eng, "os", _NtOs())
    k.install()
    assert got["sha256"] == "abc" and k.installed() and k.installed_version() == "k1"


def test_kobold_missing_asset(eng, monkeypatch):
    monkeypatch.setattr(eng.net, "get", lambda url, **kw: Resp(js={"tag_name": "k1", "assets": []}))
    with pytest.raises(RuntimeError):
        eng.ENGINES["koboldcpp"].install()


def test_status(eng):
    ids = [s["id"] for s in eng.status()]
    assert ids == ["llamacpp", "strata", "koboldcpp", "ik_llama"]


def test_strata_command_full_quality():
    from minillama import engines
    src = open(engines.__file__, encoding="utf-8").read()
    assert '"STRATA_ROUTE_TAIL_SKIP=0"' in src and '"STRATA_ROUTE_PRIOR=0"' in src


def _strata_ready(eng, monkeypatch, ver):
    s = eng.ENGINES["strata"]
    monkeypatch.setattr(type(s), "exe", lambda self: Path("C:/s/bin/strata.cmd"))
    monkeypatch.setattr(type(s), "version", lambda self: ver[0])
    eng.set_engine("m", "strata")
    return s


def test_strata_tune_asks_once_per_version(eng, monkeypatch):
    from minillama import config
    ver = ["0.2.23"]
    s = _strata_ready(eng, monkeypatch, ver)
    m = M(arch="qwen4exp")
    assert "0.2.23" in eng.tune_question(m)
    assert "--tune" not in s.command(m, 1, 8192, config.load())  # never tunes unasked
    eng.tune_answer(m, False)
    assert eng.tune_question(m) is None
    assert "--tune" not in s.command(m, 1, 8192, config.load())
    ver[0] = "0.2.24"  # Strata updated -> ask again
    assert "updated" in eng.tune_question(m)
    eng.tune_answer(m, True)
    assert eng.tune_question(m) is None
    cmd = s.command(m, 1, 8192, config.load())
    assert cmd[cmd.index("--tune") + 1] == "quick" and "--retune" in cmd
    assert "--tune-allow-small" not in cmd and "--turbo" not in cmd
    eng._tune_done(m, config.load())  # successful start
    cmd = s.command(m, 1, 8192, config.load())
    assert "--tune" in cmd and "--retune" not in cmd  # reuse, no measuring
    assert eng.tune_question(m) is None
    ver[0] = "0.2.25"
    assert eng.tune_question(m) is not None


def test_strata_tune_not_asked_for_other_engines(eng, monkeypatch):
    _strata_ready(eng, monkeypatch, ["0.2.23"])
    eng.set_engine("m", "llamacpp")
    assert eng.tune_question(M(arch="qwen4exp")) is None


def test_strata_inkling_never_tunes(eng, monkeypatch):
    from minillama import config
    s = _strata_ready(eng, monkeypatch, ["0.2.23"])
    m = M()  # inkling2_loop: Strata sets its speed itself
    assert eng.tune_question(m) is None
    eng.tune_answer(m, True)
    assert "--tune" not in s.command(m, 1, 8192, config.load())


# --- Unified updater, ComfyUI helper, auto-update, and puller tests ----------

def _make_fake_comfy(eng, *, with_git: bool = True, version_py: str | None = None, head_sha: str | None = None) -> Path:
    from minillama import comfy
    home = comfy.home()
    py = comfy._python()
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"py")
    repo = home / "ComfyUI"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "main.py").write_text("# comfy\n", encoding="utf-8")
    if version_py is not None:
        (repo / "comfyui_version.py").write_text(f'__version__ = "{version_py}"\n', encoding="utf-8")
    if with_git:
        git_dir = repo / ".git" / "refs" / "heads"
        git_dir.mkdir(parents=True, exist_ok=True)
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
        (git_dir / "master").write_text((head_sha or "abc1234567890") + "\n", encoding="utf-8")
    return repo


def _make_fake_llamacpp(eng, tag: str = "b12633") -> Path:
    from minillama import config, engine
    d = config.engine_dir() / tag
    d.mkdir(parents=True, exist_ok=True)
    exe = d / engine.SERVER_NAME
    exe.write_bytes(b"llama")
    return exe


def test_all_status_offline_and_online(eng, monkeypatch):
    from minillama import engine as llama_engine

    # Offline must never touch the network.
    def boom(url, **kw):
        raise AssertionError(f"unexpected network call: {url}")

    monkeypatch.setattr(eng.net, "get", boom)
    offline = eng.all_status(online=False)
    assert [r["id"] for r in offline] == ["llamacpp", "strata", "koboldcpp", "ik_llama", "comfyui"]
    required_keys = {"id", "name", "installed", "version", "latest", "update_available", "kind", "can_update"}
    for row in offline:
        assert required_keys.issubset(row.keys())
        assert row["kind"] == ("media" if row["id"] == "comfyui" else "llm")

    # Install llamacpp, koboldcpp, and git-backed ComfyUI.
    _make_fake_llamacpp(eng, "b12633")
    k = eng.ENGINES["koboldcpp"]
    k.path().parent.mkdir(parents=True, exist_ok=True)
    k.path().write_bytes(b"k")
    c = eng._read_cache()
    c.setdefault("_installed", {})["koboldcpp"] = "k0"
    eng._write_cache(c)
    _make_fake_comfy(eng, with_git=True, version_py="0.3.25")

    tags_all = {**TAGS, "comfyanonymous/ComfyUI": "v0.3.26"}
    fake_net(monkeypatch, eng, tags_all, FILES)
    monkeypatch.setattr(llama_engine, "latest_build", lambda: "b12640")

    online = {r["id"]: r for r in eng.all_status(online=True)}
    assert online["llamacpp"]["installed"] is True
    assert online["llamacpp"]["version"] == "b12633"
    assert online["llamacpp"]["latest"] == "b12640"
    assert online["llamacpp"]["update_available"] is True
    assert online["llamacpp"]["can_update"] is True

    assert online["koboldcpp"]["installed"] is True
    assert online["koboldcpp"]["version"] == "k0"
    assert online["koboldcpp"]["latest"] == "k1"
    assert online["koboldcpp"]["update_available"] is True

    assert online["strata"]["installed"] is False
    assert online["strata"]["update_available"] is False
    assert online["strata"]["latest"] == "v1"

    assert online["comfyui"]["installed"] is True
    assert online["comfyui"]["version"] == "0.3.25"
    assert online["comfyui"]["latest"] == "v0.3.26"
    assert online["comfyui"]["update_available"] is True
    assert online["comfyui"]["can_update"] is True
    assert online["comfyui"]["kind"] == "media"

    # Cached latest tags remain available offline.
    monkeypatch.setattr(eng.net, "get", boom)
    cached = {r["id"]: r for r in eng.all_status(online=False)}
    assert cached["llamacpp"]["latest"] == "b12640"
    assert cached["comfyui"]["latest"] == "v0.3.26"


def test_comfyui_portable_and_git_update(eng, monkeypatch):
    # Portable (no .git): cannot git pull, clearly reports portable status.
    _make_fake_comfy(eng, with_git=False)
    st = eng.COMFYUI_ENGINE.status(latest="v0.3.26", online=False)
    assert st["installed"] is True
    assert st["can_update"] is False
    assert st["portable"] is True
    assert st["version"] == "portable"
    assert st["update_available"] is False
    res = eng.COMFYUI_ENGINE.update()
    assert res["updated"] is False
    assert res["status"] == "portable"
    assert "portable" in res["message"].lower()

    # Now add .git with a HEAD ref (no comfyui_version.py) and mock git pull --ff-only.
    repo = _make_fake_comfy(eng, with_git=True, head_sha="deadbeef12345")
    assert eng.COMFYUI_ENGINE.can_update() is True
    assert eng.COMFYUI_ENGINE.installed_version() == "deadbee"

    cmds = []
    def fake_run(cmd, **kw):
        cmds.append(cmd)
        if "describe" in cmd:
            return types.SimpleNamespace(returncode=128, stdout="", stderr="no tag")
        if "rev-parse" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="cafebab\n", stderr="")
        if "pull" in cmd:
            assert "--ff-only" in cmd
            return types.SimpleNamespace(returncode=0, stdout="Updating deadbee..cafebab\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(eng.shutil, "which", lambda n: "git" if n == "git" else None)
    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    upd = eng.COMFYUI_ENGINE.update()
    assert upd["updated"] is True
    assert upd["status"] == "updated"
    assert upd["version"] == "cafebab"
    assert any("pull" in c and "--ff-only" in c for c in cmds)

    # Non-zero git pull raises RuntimeError.
    monkeypatch.setattr(
        eng.subprocess,
        "run",
        lambda cmd, **kw: types.SimpleNamespace(returncode=1, stdout="", stderr="not fast-forward"),
    )
    with pytest.raises(RuntimeError, match="ff-only"):
        eng.COMFYUI_ENGINE.update()


def test_comfyui_detached_head_update(eng, monkeypatch):
    repo = _make_fake_comfy(eng, with_git=True, head_sha="1111111111111111")
    (repo / ".git" / "HEAD").write_text("1111111111111111111111111111111111111111\n", encoding="utf-8")

    state = {"tag": "v0.42.1", "sha": "1111111"}
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        if "symbolic-ref" in cmd and "HEAD" in cmd and "origin" not in " ".join(cmd):
            return types.SimpleNamespace(returncode=1, stdout="", stderr="")
        if "describe" in cmd:
            return types.SimpleNamespace(returncode=0, stdout=state["tag"] + "\n", stderr="")
        if "fetch" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        if "rev-parse" in cmd and "--verify" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="2222222\n", stderr="")
        if "rev-parse" in cmd and "HEAD" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="1111111\n", stderr="")
        if "rev-parse" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="2222222\n", stderr="")
        if "checkout" in cmd and "--detach" in cmd:
            state["tag"] = "v0.43.0"
            state["sha"] = "2222222"
            return types.SimpleNamespace(returncode=0, stdout="HEAD is now at 2222222 v0.43.0\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(eng.shutil, "which", lambda n: "git" if n == "git" else None)
    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    monkeypatch.setattr(eng.COMFYUI_ENGINE, "latest_tag", lambda: "v0.43.0")

    res = eng.COMFYUI_ENGINE.update()
    assert res["updated"] is True
    assert res["status"] == "updated"
    assert res["version"] == "v0.43.0"
    assert any("fetch" in c and "--tags" in c for c in cmds)
    assert any("checkout" in c and "--detach" in c and "v0.43.0" in c for c in cmds)


def test_comfyui_update_installs_requirements_and_stops_running(eng, monkeypatch):
    from minillama import comfy, config
    repo = _make_fake_comfy(eng, with_git=True, head_sha="1111111111111111")
    req = repo / "requirements.txt"
    req.write_text("comfy-aimdo==0.6.0\n", encoding="utf-8")

    stopped = []
    monkeypatch.setattr(comfy, "running", lambda: True)
    monkeypatch.setattr(comfy, "stop", lambda: stopped.append(True))

    cmds = []
    pull_out = ["Updating 1111111..2222222\n"]

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        if "describe" in cmd:
            return types.SimpleNamespace(returncode=128, stdout="", stderr="no tag")
        if "rev-parse" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="2222222\n", stderr="")
        if "pull" in cmd:
            return types.SimpleNamespace(returncode=0, stdout=pull_out[0], stderr="")
        if "-m" in cmd and "pip" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="Successfully installed comfy-aimdo-0.6.0\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(eng.shutil, "which", lambda n: "git" if n == "git" else None)
    monkeypatch.setattr(eng.subprocess, "run", fake_run)

    res = eng.COMFYUI_ENGINE.update()
    assert res["updated"] is True
    assert stopped == [True]
    pip_cmds = [c for c in cmds if "-m" in c and "pip" in c]
    assert pip_cmds == [[str(comfy._python()), "-s", "-m", "pip", "install", "-r", str(req)]]
    log_txt = (config.logs_dir() / "comfyui-update.log").read_text(encoding="utf-8")
    assert "comfy-aimdo-0.6.0" in log_txt

    # Already up to date with force=False skips stop and pip install.
    cmds.clear()
    stopped.clear()
    pull_out[0] = "Already up to date.\n"
    res2 = eng.COMFYUI_ENGINE.update()
    assert res2["updated"] is False
    assert stopped == []
    assert not any("pip" in c for c in cmds)


def test_start_update_all_sequential(eng, monkeypatch):
    from minillama import engine as llama_engine

    _make_fake_llamacpp(eng, "b12633")
    k = eng.ENGINES["koboldcpp"]
    k.path().parent.mkdir(parents=True, exist_ok=True)
    k.path().write_bytes(b"k")
    _make_fake_comfy(eng, with_git=True, version_py="0.3.25")

    order = []

    def fake_llama_install(progress=None, **kw):
        order.append("llamacpp")
        if progress:
            progress(50, 100)
            progress(100, 100)
        return _make_fake_llamacpp(eng, "b12640")

    def fake_kobold_update(progress=None):
        order.append("koboldcpp")
        if progress:
            progress(10, 20)
            progress(20, 20)
        c = eng._read_cache()
        c.setdefault("_installed", {})["koboldcpp"] = "k2"
        eng._write_cache(c)

    def fake_comfy_update(progress=None, force=False):
        order.append("comfyui")
        if progress:
            progress(1, 1)
        return {"updated": True, "status": "updated", "version": "0.3.26", "message": "ComfyUI updated to 0.3.26"}

    monkeypatch.setattr(llama_engine, "install", fake_llama_install)
    monkeypatch.setattr(k, "update", fake_kobold_update)
    monkeypatch.setattr(eng.COMFYUI_ENGINE, "update", fake_comfy_update)

    initial = eng.start_update("all")
    assert initial["state"] in ("running", "done")
    final = eng.wait_update(timeout=10)
    assert order == ["llamacpp", "koboldcpp", "comfyui"]
    assert final["state"] == "done"
    assert final["progress"] == 100
    assert final["current_engine"] is None
    assert final["error"] is None
    assert set(final["results"]) == {"llamacpp", "koboldcpp", "comfyui"}
    assert all(r["ok"] for r in final["results"].values())
    assert final["results"]["llamacpp"]["version"] == "b12640"
    assert final["results"]["koboldcpp"]["version"] == "k2"
    assert final["results"]["comfyui"]["version"] == "0.3.26"


def test_start_update_validation_empty_and_partial_error(eng, monkeypatch):
    with pytest.raises(ValueError):
        eng.start_update("not_an_engine")

    # No installed engines -> finishes immediately cleanly.
    st = eng.start_update("all")
    assert st["state"] == "done"
    assert st["progress"] == 100
    assert st["results"] == {}

    # Partial failure during "all" still updates the remaining installed engines.
    _make_fake_llamacpp(eng, "b12633")
    k = eng.ENGINES["koboldcpp"]
    k.path().parent.mkdir(parents=True, exist_ok=True)
    k.path().write_bytes(b"k")

    from minillama import engine as llama_engine
    monkeypatch.setattr(llama_engine, "install", lambda progress=None, **kw: (_ for _ in ()).throw(RuntimeError("net down")))
    monkeypatch.setattr(k, "update", lambda progress=None: None)

    eng.start_update("all")
    final = eng.wait_update(timeout=10)
    assert final["state"] == "error"
    assert "llamacpp" in (final["error"] or "")
    assert final["results"]["llamacpp"]["ok"] is False
    assert final["results"]["koboldcpp"]["ok"] is True


def test_set_auto_update_and_run_auto_update(eng, monkeypatch):
    assert eng.auto_update_mode() == "check"
    assert eng.set_auto_update("off") == "off"
    assert eng.auto_update_mode() == "off"
    assert eng.set_auto_update("AUTO") == "auto"
    assert eng.auto_update_mode() == "auto"
    assert eng.set_auto_update("check") == "check"
    with pytest.raises(ValueError):
        eng.set_auto_update("weekly")

    # Mode "off" does not check online or start updates.
    eng.set_auto_update("off")
    r_off = eng.run_auto_update()
    assert r_off == {"mode": "off", "checked": False, "started": False, "outdated": []}

    # Mode "check" checks online but does not auto-start updates.
    eng.set_auto_update("check")
    monkeypatch.setattr(
        eng,
        "all_status",
        lambda online=False: [
            {"id": "llamacpp", "installed": True, "update_available": True, "can_update": True},
        ],
    )
    started_calls = []
    monkeypatch.setattr(eng, "start_update", lambda eid: started_calls.append(eid) or {})
    r_chk = eng.run_auto_update()
    assert r_chk == {"mode": "check", "checked": True, "started": False, "outdated": ["llamacpp"]}
    assert started_calls == []

    # Mode "auto" checks online and triggers start_update("all").
    eng.set_auto_update("auto")
    r_auto = eng.run_auto_update()
    assert r_auto == {"mode": "auto", "checked": True, "started": True, "outdated": ["llamacpp"]}
    assert started_calls == ["all"]


def test_puller_start_pull_progress_and_errors(eng, monkeypatch):
    import threading
    from minillama import models, puller

    assert puller.pull_status()["state"] == "idle"

    with pytest.raises(ValueError):
        puller.start_pull("")
    with pytest.raises(ValueError):
        puller.start_pull("not-a-valid-repo-spec")

    gate = threading.Event()
    seen_specs = []

    def fake_pull(spec, progress=None, mmproj=True, confirm_over=None):
        seen_specs.append((spec, mmproj))
        if progress:
            progress(500 * 1024 * 1024, 1000 * 1024 * 1024)
        gate.wait(timeout=5)
        if progress:
            progress(1000 * 1024 * 1024, 1000 * 1024 * 1024)
        return models.ModelInfo(
            name="hf.co-user-repo-Q4_K_M",
            path="C:/models/hf.co-user-repo-Q4_K_M.gguf",
            arch="llama",
            size=1000 * 1024 * 1024,
        )

    monkeypatch.setattr(models, "pull", fake_pull)
    st = puller.start_pull("user/repo:Q4_K_M")
    assert st["state"] == "running"
    assert st["spec"] == "user/repo:Q4_K_M"

    # Concurrent call returns current running status and does not launch a duplicate pull.
    st2 = puller.start_pull("other/repo:Q8_0")
    assert st2["state"] == "running"
    assert st2["spec"] == "user/repo:Q4_K_M"

    gate.set()
    done = puller.wait_pull(timeout=5)
    assert seen_specs == [("user/repo:Q4_K_M", True)]
    assert done["state"] == "done"
    assert done["progress"] == 100
    assert done["error"] is None
    assert done["model"]["name"] == "hf.co-user-repo-Q4_K_M"
    assert done["model"]["arch"] == "llama"

    # Error handling when models.pull raises.
    monkeypatch.setattr(models, "pull", lambda *a, **kw: (_ for _ in ()).throw(LookupError("no .gguf matching 'Q9'")))
    puller.start_pull("user/repo:Q9")
    err = puller.wait_pull(timeout=5)
    assert err["state"] == "error"
    assert "Q9" in (err["error"] or "")
    assert err["model"] is None


def test_no_personal_references_in_owned_modules():
    import re
    from minillama import engine, engines, puller
    personal_pat = re.compile(r"\bL" + r"ex\b|[A-Z]:\\Users\\[^\\\s]+")
    for mod in (engines, engine, puller):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert not personal_pat.search(src), f"personal reference found in {mod.__file__}"
