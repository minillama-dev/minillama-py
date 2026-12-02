import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ml_helpers import iso, make_gguf  # noqa: F401
from helpers import http_json, wait_port
from test_server import srv, req, CTL  # noqa: F401  (fake llama-server fixture)
from minillama import cli, config, models, net, procs, server, userpath


def run(argv, capsys, inputs=None, monkeypatch=None):
    if inputs is not None:
        it = iter(inputs)
        monkeypatch.setattr("builtins.input", lambda *a: next(it))
    try:
        rc = cli.main(argv)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        print(e.code if isinstance(e.code, str) else "", file=sys.stderr)
    out = capsys.readouterr()
    return rc, out.out, out.err


# -------------------------------------------------------------------- parser
@pytest.mark.parametrize("argv", [
    ["serve"], ["serve", "--no-tray"], ["daemon"], ["run", "m"], ["run", "m", "hello", "--ctx", "4096"],
    ["unload"], ["unload", "m"], ["stop"], ["restart"], ["kill"], ["ps"], ["status"], ["list"],
    ["pull", "a/b:Q8_0"], ["pull", "a/b", "--draft", "-y"], ["rm", "m"], ["rm", "m", "--yes", "--trash"],
    ["trash", "list"], ["trash", "empty", "-y"], ["import", "ollama"], ["import", "lmstudio"],
    ["takeover", "ollama"], ["update"], ["version"], ["net", "list"], ["net", "allow", "x.org"],
    ["net", "deny", "x.org"], ["net", "firewall"], ["mtp", "off", "m"], ["autostart", "on"],
    ["autostart", "off"], ["logs", "clear"], ["path", "add"], ["path", "remove"], ["install"],
])
def test_every_command_parses(argv):
    a = cli.build_parser().parse_args(argv)
    assert callable(a.fn)


def test_status_is_alias_of_ps():
    p = cli.build_parser()
    assert p.parse_args(["status"]).fn is p.parse_args(["ps"]).fn


# --------------------------------------------------------- daemon down / up
def test_ps_stop_unload_when_daemon_not_running(iso, capsys):
    rc, out, _ = run(["ps"], capsys)
    assert rc == 0 and "NOT running" in out
    assert "not running" in run(["stop"], capsys)[1].lower()
    assert "not running" in run(["unload"], capsys)[1].lower()


def test_ps_unload_stop_against_running_daemon(srv, capsys):
    mgr, port, stopped = srv
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    rc, out, _ = run(["status"], capsys)
    assert "running on 127.0.0.1" in out and "Model:   m" in out and "Context: 32768 of GGUF max 32768 (kept at original size)" in out
    rc, out, _ = run(["unload", "other"], capsys)           # a different model: not loaded, nothing happens
    assert "not loaded" in out and mgr._alive()
    rc, out, _ = run(["unload"], capsys)
    assert "Unloaded m" in out and not mgr._alive()
    assert "No model loaded" in run(["unload"], capsys)[1]
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    rc, out, _ = run(["stop"], capsys)
    assert "stopped MiniLlama" in out and stopped.wait(5) and not mgr._alive()


def test_restart_stops_spawns_and_reloads_same_model(iso, monkeypatch, capsys):
    calls = []
    state = {"up": True}
    monkeypatch.setattr(cli, "_need_daemon", lambda spawn=False: (calls.append(("spawn" if spawn else "check")) or True))
    def fake_call(method, path, body=None, timeout=5):
        calls.append((method, path, body))
        if path == "/minillama/ps":
            return {"running": True, "model": "m", "ctx": 8192, "fixed_ctx": True}
        return {}
    monkeypatch.setattr(cli, "_call", fake_call)
    monkeypatch.setattr(cli, "_wait_port_closed", lambda *a, **k: True)
    rc, out, _ = run(["restart", "--daemon"], capsys)
    assert rc == 0 and "Reloaded" in out
    names = [c if isinstance(c, str) else c[1] for c in calls]
    assert names == ["check", "/minillama/ps", "/minillama/stop", "spawn", "/minillama/load"]
    assert calls[-1][2] == {"model": "m", "ctx": 8192}


def test_restart_reloads_llama_server_with_new_process(srv, capsys):
    mgr, port, _ = srv
    assert "nothing to restart" in run(["restart"], capsys)[1]
    req(port, "POST", "/minillama/load", {"model": "m", "ctx": 4096}, CTL)
    old = mgr.lp.proc.pid
    rc, out, _ = run(["restart"], capsys)
    assert rc == 0 and "Reloaded m (ctx 4096)" in out
    assert mgr._alive() and mgr.lp.proc.pid != old and mgr.info.name == "m" and mgr.fixed


def test_server_survives_stale_listener_on_internal_port(srv):
    """If the configured internal port is still held (e.g. a lingering socket) a free one is used."""
    import socket
    mgr, port, _ = srv
    s = socket.socket()
    s.bind(("127.0.0.1", server.internal_port()))
    s.listen(1)
    try:
        ps = req(port, "POST", "/minillama/load", {"model": "m"}, CTL)[1]
        assert ps["running"] and ps["internal_port"] != server.internal_port()
        assert req(port, "POST", "/v1/chat/completions", {"model": "m", "messages": []})[0] == 200
    finally:
        s.close()


def test_restart_with_daemon_down_just_starts_it(iso, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, "_need_daemon", lambda spawn=False: seen.append(spawn) or spawn)
    monkeypatch.setattr(cli, "_call", lambda *a, **k: pytest.fail("no control call expected"))
    rc, out, _ = run(["restart"], capsys)
    assert rc == 0 and "restarted" in out and seen == [False, True]


# ---------------------------------------------------------------- rm / trash
def _mk(name="m", link_other=False, mm=True):
    d = models.models_dir()
    p = make_gguf(d / f"{name}.gguf")
    if mm:
        make_gguf(d / f"{name}.mmproj.gguf")
    return p


def test_rm_confirms_with_name_and_size_then_deletes(iso, monkeypatch, capsys):
    _mk()
    asked = []
    monkeypatch.setattr("builtins.input", lambda q="": asked.append(q) or "n")
    rc, out, _ = run(["rm", "m"], capsys)
    assert rc == 1 and "Cancelled" in out and (models.models_dir() / "m.gguf").exists()
    assert asked[0].startswith("Delete m (") and asked[0].endswith("[y/N] ")
    monkeypatch.setattr("builtins.input", lambda q="": "y")
    rc, out, _ = run(["rm", "m"], capsys)
    assert rc == 0 and "Deleted 2 file(s)" in out
    assert not list(models.models_dir().glob("m*.gguf"))
    assert models.trash_list() == []                       # really deleted, not trashed


def test_rm_trash_flag_moves_to_trash(iso, monkeypatch, capsys):
    _mk()
    rc, out, _ = run(["rm", "m", "--trash", "--yes"], capsys)
    assert rc == 0 and "Moved 2" in out
    assert len(models.trash_list()) == 2 and not (models.models_dir() / "m.gguf").exists()


def test_rm_notes_when_other_hard_links_exist(iso, capsys):
    import os
    src = make_gguf(iso / "elsewhere.gguf")
    os.link(src, models.models_dir() / "m.gguf")
    rc, out, _ = run(["rm", "m", "-y"], capsys)
    assert rc == 0 and "no disk space was freed" in out and src.exists()


def test_rm_refuses_loaded_model_and_deletes_nothing(srv, monkeypatch, capsys):
    mgr, port, _ = srv
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("must not even ask"))
    rc, out, _ = run(["rm", "m", "--yes"], capsys)
    assert rc == 1 and "Refusing" in out and "minillama unload" in out
    assert (models.models_dir() / "m.gguf").exists() and mgr._alive()
    run(["unload"], capsys)
    assert run(["rm", "m", "-y"], capsys)[0] == 0


def test_rm_unknown_model(iso, capsys):
    rc, out, err = run(["rm", "ghost", "-y"], capsys)
    assert rc != 0 and "not found" in err


def test_trash_list_and_empty_asks_confirmation(iso, monkeypatch, capsys):
    _mk()
    run(["rm", "m", "--trash", "-y"], capsys)
    rc, out, _ = run(["trash", "list"], capsys)
    assert "m.gguf" in out and "m.mmproj.gguf" in out
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)     # confirmation is asked on a terminal
    rc, out, _ = run(["trash", "empty"], capsys, ["n"], monkeypatch)
    assert rc == 1 and "Cancelled" in out and len(models.trash_list()) == 2
    rc, out, _ = run(["trash", "empty"], capsys, ["y"], monkeypatch)
    assert rc == 0 and models.trash_list() == []
    assert "empty" in run(["trash", "list"], capsys)[1]


def test_trash_empty_without_terminal_does_not_hang_on_prompt(iso, monkeypatch, capsys):
    _mk()
    run(["rm", "m", "--trash", "-y"], capsys)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("no prompt without a terminal"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert run(["trash", "empty"], capsys)[0] == 0 and models.trash_list() == []


# ---------------------------------------------------------------------- kill
def _sleeper(*extra):
    # Use the real interpreter, not the venv launcher (which would leave an orphaned child behind).
    py = getattr(sys, "_base_executable", None) or sys.executable
    return subprocess.Popen([py, "-c", "import time; time.sleep(60)", *extra])


def _reap(p):
    import psutil
    try:
        for k in psutil.Process(p.pid).children(recursive=True):
            k.kill()
    except psutil.Error:
        pass
    if p.poll() is None:
        p.kill()
    p.wait(10)


def test_kill_only_terminates_tracked_minillama_pids(iso):
    daemon_like = _sleeper("-m", "minillama", "daemon")
    stranger = _sleeper()
    try:
        procs.write_pid("daemon", daemon_like.pid)
        procs.write_pid("llama-server", stranger.pid)      # a pid that is not our llama-server
        res = {r["name"]: r for r in procs.kill_tracked(timeout=5)}
        assert res["daemon"]["result"] in ("terminated", "killed")
        daemon_like.wait(10)
        assert daemon_like.poll() is not None
        assert "different program" in res["llama-server"]["result"]
        assert stranger.poll() is None                      # never touched
        assert procs.read_pid("daemon") is None and procs.read_pid("llama-server") is None
    finally:
        for p in (daemon_like, stranger):
            _reap(p)


def test_kill_handles_stale_and_missing_pid_files(iso, capsys):
    rc, out, _ = run(["kill"], capsys)
    assert rc == 0 and "No tracked" in out
    procs.write_pid("daemon", 99999999)
    rc, out, _ = run(["kill"], capsys)
    assert "not running" in out and procs.read_pid("daemon") is None


def test_kill_stops_a_real_fake_llama_pid_file_but_not_if_path_differs(srv, capsys):
    mgr, port, _ = srv
    req(port, "POST", "/minillama/load", {"model": "m"}, CTL)
    pid = mgr.lp.proc.pid
    rc, out, _ = run(["kill"], capsys)                      # python.exe is not engine\llama-server.exe
    assert "different program" in out and mgr.lp.proc.poll() is None and procs.read_pid("llama-server") is None
    assert pid == mgr.lp.proc.pid


# ---------------------------------------------------------------------- PATH
@pytest.fixture
def fakepath(monkeypatch, tmp_path):
    store = {"v": r"C:\Windows;%USERPROFILE%\bin", "t": 2, "sets": []}
    monkeypatch.setattr(userpath, "get", lambda: (store["v"], store["t"]))
    def _set(v, t):
        store["v"], store["t"] = v, t
        store["sets"].append(v)
    monkeypatch.setattr(userpath, "_set", _set)
    monkeypatch.setattr(userpath, "project_dir", lambda: tmp_path / "proj")
    return store


@pytest.mark.skipif(os.name != "nt", reason="Windows user PATH registry test")
def test_path_add_is_idempotent_backs_up_and_keeps_type(iso, fakepath, capsys, tmp_path):
    from minillama import config
    rc, out, _ = run(["path", "add"], capsys)
    assert rc == 0 and "Added" in out
    proj = str(tmp_path / "proj")
    assert fakepath["v"] == r"C:\Windows;%USERPROFILE%\bin;" + proj and fakepath["t"] == 2
    bk = Path(config.data_dir()) / "backups" / "path_before.txt"
    assert bk.read_text() == r"C:\Windows;%USERPROFILE%\bin"
    rc, out, _ = run(["path", "add"], capsys)
    assert "already" in out and len(fakepath["sets"]) == 1
    fakepath["v"] = fakepath["v"].replace(proj, proj.upper() + "\\")      # same folder, other spelling
    assert "already" in run(["path", "add"], capsys)[1]


@pytest.mark.skipif(os.name != "nt", reason="Windows user PATH registry test")
def test_path_remove(fakepath, capsys, tmp_path):
    assert "was not on" in run(["path", "remove"], capsys)[1]
    run(["path", "add"], capsys)
    rc, out, _ = run(["path", "remove"], capsys)
    assert "Removed" in out and fakepath["v"] == r"C:\Windows;%USERPROFILE%\bin"


# ------------------------------------------------------------------ misc cmds
def test_pull_blocked_host_prints_exact_fix(iso, monkeypatch, capsys):
    def boom(*a, **k):
        raise net.WhitelistError("https://us.aws.cdn.hf.co/x", "us.aws.cdn.hf.co")
    monkeypatch.setattr(models, "pull", boom)
    rc, out, err = run(["pull", "a/b:Q8_0"], capsys)
    assert rc != 0 and "minillama net allow us.aws.cdn.hf.co" in err


def test_update_blocked_host_prints_exact_fix(iso, monkeypatch, capsys):
    from minillama import engine
    def boom():
        raise net.WhitelistError("https://api.github.com/x", "api.github.com")
    monkeypatch.setattr(engine, "check_update", boom)
    rc, out, err = run(["update"], capsys)
    assert rc != 0 and "minillama net allow api.github.com" in err


def test_update_installs_when_newer(iso, monkeypatch, capsys):
    from minillama import engine
    monkeypatch.setattr(engine, "check_update", lambda: {"current": "b1", "latest": "b2", "update_available": True,
                                                         "available": True, "cuda_version": "13.5"})
    got = []
    monkeypatch.setattr(engine, "install", lambda tag=None, progress=None, **k: got.append(tag) or Path("C:/e/b2/llama-server.exe"))
    rc, out, _ = run(["update"], capsys)
    assert rc == 0 and got == ["b2"] and "now b2" in out


def test_version_prints_engine(iso, monkeypatch, capsys):
    from minillama import engine
    monkeypatch.setattr(engine, "current", lambda: "b12633")
    monkeypatch.setattr(engine, "server_exe", lambda: Path("C:/e/b12633/llama-server.exe"))
    rc, out, _ = run(["version"], capsys)
    assert "MiniLlama 0." in out and "llama.cpp b12633" in out


def test_takeover_with_no_ollama_never_says_safe(iso, capsys):
    rc, out, _ = run(["takeover", "ollama"], capsys)
    assert rc == 0 and "No Ollama models found" in out and "safe to uninstall" not in out


def test_codex_hint(iso, capsys):
    import os
    d = Path(os.environ["USERPROFILE"]) / ".codex"
    d.mkdir()
    (d / "config.toml").write_text('base_url = "http://127.0.0.1:11434/api/codex/v1"')
    rc, out, _ = run(["version"], capsys)
    assert "http://127.0.0.1:11434/v1" in out


def test_mtp_toggle_saved_per_model(iso, capsys):
    make_gguf(models.models_dir() / "m.gguf")
    assert run(["mtp", "off", "m"], capsys)[0] == 0
    from minillama import mtp
    assert mtp.mode_for("m") == "off" and mtp.mode_for("other") == "auto"


def test_net_allow_deny_list(iso, capsys):
    run(["net", "allow", "example.org"], capsys)
    assert "example.org" in run(["net", "list"], capsys)[1]
    run(["net", "deny", "example.org"], capsys)
    assert "example.org" not in run(["net", "list"], capsys)[1]


@pytest.mark.skipif(os.name != "nt", reason="Windows Startup .lnk shortcut test")
def test_autostart_off_moves_shortcut_to_trash_not_delete(iso, capsys):
    from minillama import autostart
    autostart.startup_dir().mkdir(parents=True)
    autostart.lnk_path().write_text("x")
    rc, out, _ = run(["autostart", "off"], capsys)
    assert "moved to _trash" in out and not autostart.lnk_path().exists()
    assert list((Path(config.data_dir()) / "_trash").glob("*MiniLlama.lnk"))


def test_serve_uses_alternate_port_when_preferred_is_taken(iso, capsys):
    import socket
    import threading
    from minillama import daemon

    preferred = server.public_port()
    occupied = socket.socket()
    occupied.bind(("127.0.0.1", preferred))
    occupied.listen(1)
    thread = threading.Thread(target=lambda: daemon.main(tray=False), daemon=True)
    alternate = None
    try:
        thread.start()
        alternate = None
        for _ in range(80):
            current = config.load().get("port")
            if current != preferred:
                alternate = int(current)
                break
            time.sleep(0.1)
        assert alternate is not None, "daemon should persist an available fallback port"
        wait_port(alternate, timeout=8)
        st, ps, _ = http_json("GET", f"http://127.0.0.1:{alternate}/minillama/ps",
                              headers={"X-MiniLlama": "1"})
        assert st == 200 and ps["state"] == "idle"
        assert occupied.fileno() >= 0, "MiniLlama must not close the other program's socket"
        daemon.control("POST", "/minillama/stop", port=alternate, timeout=5)
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert f"127.0.0.1:{alternate}" in capsys.readouterr().out
    finally:
        if alternate is not None and daemon.is_running(alternate):
            try:
                daemon.control("POST", "/minillama/stop", port=alternate, timeout=2)
            except Exception:
                pass
        occupied.close()
