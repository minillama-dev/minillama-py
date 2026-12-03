"""MiniLlama command line. Teammate modules are imported lazily so help/list work early."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import __version__

DETACHED = 0x00000008 | 0x00000200 | 0x08000000   # DETACHED_PROCESS | NEW_PROCESS_GROUP | NO_WINDOW


# ------------------------------------------------------------------ helpers
def _daemon():
    from . import daemon
    return daemon


def _fmt_size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def _table(rows: list[list[str]], head: list[str]) -> str:
    cols = list(zip(head, *rows)) if rows else [(h,) for h in head]
    w = [max(len(str(x)) for x in c) for c in cols]
    line = lambda r: "  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)).rstrip()  # noqa: E731
    return "\n".join([line(head)] + [line(r) for r in rows])


class Progress:
    """Callable(done, total) -> one-line progress bar on stderr."""

    def __init__(self, label=""):
        self.label, self.t0, self.last = label, time.time(), 0.0

    def __call__(self, done, total=None, *rest):
        now = time.time()
        if now - self.last < 0.2 and not (total and done >= total):
            return
        self.last = now
        speed = done / max(now - self.t0, 0.001)
        if total:
            pct = done / total
            bar = "#" * int(pct * 24)
            msg = f"\r{self.label} [{bar:<24}] {pct * 100:5.1f}%  {_fmt_size(done)}/{_fmt_size(total)}  {_fmt_size(speed)}/s"
        else:
            msg = f"\r{self.label} {_fmt_size(done)}  {_fmt_size(speed)}/s"
        sys.stderr.write(msg + "   ")
        sys.stderr.flush()
        if total and done >= total:
            sys.stderr.write("\n")


def _hints() -> None:
    cc = Path(os.environ.get("USERPROFILE", Path.home())) / ".codex" / "config.toml"
    try:
        if "/api/codex" in cc.read_text("utf-8", "replace"):
            print("Hint: Codex still uses http://127.0.0.1:11434/api/codex/v1 (Ollama-only). "
                  "Switch it to http://127.0.0.1:11434/v1 in ~/.codex/config.toml (not edited for you).")
    except OSError:
        pass


def _need_daemon(spawn: bool = False) -> bool:
    d = _daemon()
    if d.is_running():
        return True
    if not spawn:
        return False
    from . import server
    if server.port_open(server.public_port()):
        raise SystemExit(f"Port {server.public_port()} is used by another program (Ollama?), not MiniLlama.")
    py = Path(sys.executable).with_name("pythonw.exe")
    py = py if py.exists() else Path(sys.executable)
    subprocess.Popen([str(py), "-m", "minillama", "daemon"], cwd=str(Path(__file__).resolve().parent.parent),
                     creationflags=DETACHED if os.name == "nt" else 0, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, close_fds=True)
    for _ in range(60):
        time.sleep(0.5)
        if d.is_running():
            return True
    raise SystemExit("daemon did not start (run `python -m minillama serve` to see why)")


def _blocked(e) -> "SystemExit":
    """Turn net.WhitelistError into a clear message with the exact fix."""
    host = getattr(e, "host", None) or str(e)
    return SystemExit(f"error: blocked outbound host '{host}' (not on the whitelist).\n"
                      f"If you trust it, run:  minillama net allow {host}\n"
                      f"(Hugging Face CDN hosts vary by region, e.g. us.aws.cdn.hf.co.)")


def _call(method, path, body=None, timeout=5):
    st, data = _daemon().control(method, path, body, timeout=timeout)
    if st >= 400:
        msg = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else data.get("error")
        raise SystemExit(f"error: {msg or data}")
    return data


# ----------------------------------------------------------------- commands
def cmd_serve(a):
    _hints()
    return _daemon().main(tray=not getattr(a, "no_tray", False))


def cmd_daemon(a):
    return _daemon().main(tray=True)



def _ask_engine(info) -> None:
    """Ask y/n about a faster engine before loading. Skipped when stdin is not a tty."""
    if not sys.stdin.isatty():
        return
    try:
        from . import engines
    except Exception as exc:  # noqa: BLE001
        print(f"(engine question skipped: {exc})", file=sys.stderr)
        return
    pending = getattr(engines, "pending_question", None)
    if not callable(pending):
        return
    try:
        eng = pending(info)
    except Exception as exc:  # noqa: BLE001
        print(f"(engine question skipped: {exc})", file=sys.stderr)
        return
    if eng is None:
        return
    try:
        if hasattr(engines, "question_text"):
            prompt = engines.question_text(eng, info)
        else:
            prompt = f"{getattr(eng, 'name', eng)} supports this model. Use it instead of llama.cpp?"
        print(prompt, file=sys.stderr)
        if not _confirm("Install and use it?" if not getattr(eng, "installed", lambda: True)() else "Use it?"):
            engines.answer(info, getattr(eng, "id", ""), False)
            print("Keeping llama.cpp for this model.", file=sys.stderr)
            return
        if callable(getattr(eng, "installed", None)) and not eng.installed():
            print(f"Installing {getattr(eng, 'name', eng)} ...", file=sys.stderr)
            eng.install(progress=Progress(getattr(eng, "name", "engine")))
        engines.answer(info, getattr(eng, "id", ""), True)
        print(f"Will use {getattr(eng, 'name', eng)} for {info.name}.", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        print(f"(engine question skipped: {exc})", file=sys.stderr)


def cmd_load(a):
    from . import models
    try:
        info = models.resolve(a.model)
    except KeyError as e:
        raise SystemExit(f"error: {e.args[0]}")
    _hints()
    _ask_engine(info)
    _need_daemon(spawn=True)
    print(f"Loading {info.name} ...", file=sys.stderr)
    t0 = time.time()
    try:
        ps = _call("POST", "/minillama/load", {"model": info.name, "ctx": getattr(a, "ctx", None)}, timeout=1800)
    except OSError as e:
        raise SystemExit(f"error: {e}")
    print(f"Loaded {info.name} in {time.time() - t0:.0f}s (ctx {ps.get('ctx')}, engine {ps.get('engine_name') or ps.get('engine') or 'llama.cpp'}).")
    return 0


def cmd_run(a):
    from . import models
    try:
        info = models.resolve(a.model)
    except KeyError as e:
        raise SystemExit(f"error: {e.args[0]}")
    _hints()
    _ask_engine(info)
    _need_daemon(spawn=True)
    print(f"Loading {info.name} ...", file=sys.stderr)
    t0 = time.time()
    try:
        ps = _call("POST", "/minillama/load", {"model": info.name, "ctx": a.ctx}, timeout=1800)
    except OSError as e:
        raise SystemExit(f"error: {e}")
    print(f"Loaded in {time.time() - t0:.0f}s (ctx {ps['ctx']}). Type /bye to exit, /clear to reset.", file=sys.stderr)
    history: list[dict] = []
    if a.prompt:
        _chat_turn(info.name, [{"role": "user", "content": " ".join(a.prompt)}])
        return 0
    while True:
        try:
            text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text == "/bye":
            return 0
        if text == "/clear":
            history.clear()
            continue
        history.append({"role": "user", "content": text})
        reply = _chat_turn(info.name, history)
        if reply is None:
            history.pop()
        else:
            history.append({"role": "assistant", "content": reply})


def _chat_turn(model, messages):
    from . import server
    c = http.client.HTTPConnection("127.0.0.1", server.public_port(), timeout=3600)
    try:
        c.request("POST", "/v1/chat/completions",
                  json.dumps({"model": model, "messages": messages, "stream": True}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            print(f"error {r.status}: {r.read()[:300].decode('utf-8', 'replace')}")
            return None
        out, buf, thinking = [], b"", False
        while True:
            chunk = r.read1(8192)
            if not chunk:
                break
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                line = line.strip()
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                try:
                    obj = json.loads(line[5:])
                except ValueError:
                    continue
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("reasoning_content"):
                        if not thinking:
                            sys.stdout.write("\x1b[2m")
                            thinking = True
                        sys.stdout.write(d["reasoning_content"])
                    if d.get("content"):
                        if thinking:
                            sys.stdout.write("\x1b[0m\n")
                            thinking = False
                        sys.stdout.write(d["content"])
                        out.append(d["content"])
                    sys.stdout.flush()
        if thinking:
            sys.stdout.write("\x1b[0m")
        print()
        return "".join(out)
    except KeyboardInterrupt:
        print("\n[interrupted]")
        return "".join(out) if "out" in dir() and out else None
    except OSError as e:
        print(f"error: {e}")
        return None
    finally:
        c.close()


def cmd_unload(a):
    if not _need_daemon():
        print("MiniLlama is not running; nothing is loaded.")
        return 0
    cur = _call("GET", "/minillama/ps")
    if a.model and cur.get("model"):
        from . import models
        try:
            if models.resolve(a.model).name != cur["model"]:
                print(f"{a.model} is not loaded (loaded: {cur['model']}).")
                return 0
        except KeyError as e:
            raise SystemExit(f"error: {e.args[0]}")
    if not cur.get("running"):
        print("No model loaded.")
        return 0
    _call("POST", "/minillama/unload", timeout=60)
    print(f"Unloaded {cur['model']}. MiniLlama keeps running; the next request reloads a model.")
    return 0


def cmd_stop(a):
    if not _need_daemon():
        print("MiniLlama is not running.")
        return 0
    _call("POST", "/minillama/stop", timeout=60)
    print("Unloaded the model and stopped MiniLlama.")
    return 0


def _port_hint(ps=None) -> int:
    from . import server
    return (ps or {}).get("port") or server.public_port()


def cmd_ps(a):
    from . import server
    up = _need_daemon()
    port = server.public_port()
    if not up:
        print(f"MiniLlama daemon: NOT running (port {port})")
        ps = None
    else:
        ps = _call("GET", "/minillama/ps")
        print(f"MiniLlama daemon: running on 127.0.0.1:{ps.get('port', port)} (pid {ps.get('daemon_pid')}), state {ps['state']}")
    if ps and ps["running"]:
        print(f"Model:   {ps['model']}  ({ps['arch']}{', MoE' if ps['is_moe'] else ''}, {_fmt_size(ps['size'])})")
        cap = f"  (capped by {ps['ctx_cap_reason']} at {ps['ctx_cap']})" if ps.get("ctx_cap") else ""
        print(f"Context: {ps['ctx']} of GGUF max {ps['max_ctx']} (kept at original size)")
        eng = ps.get("engine_name") or ps.get("engine") or "llama.cpp"
        print(f"Engine:  {eng}")
        print(f"Server:  pid {ps['pid']} on 127.0.0.1:{ps['internal_port']}")
        q = ps.get("engine_question") or {}
        if q.get("text"):
            print(f"Ask:     {q['text'].splitlines()[0]}")
        tq = ps.get("tune_question") or {}
        if tq.get("text"):
            print(f"Tune:    {tq['text'].splitlines()[0]}")
        tun = ps.get("engine_tune") or {}
        if tun.get("state") and tun.get("state") not in ("idle",):
            print(f"Tuning:  {tun.get('state')} {tun.get('model') or ''} {tun.get('message') or tun.get('error') or ''}".rstrip())
        inst = ps.get("engine_install") or {}
        if inst.get("state") in ("installing", "error"):
            print(f"Install: {inst.get('engine')} {inst.get('state')} {inst.get('progress', 0)}% {inst.get('error') or ''}".rstrip())
        updates = ps.get("engine_updates") or {}
        due = [f"{k} ({(v or {}).get('installed') or '?'} -> {(v or {}).get('latest')})"
               for k, v in updates.items() if isinstance(v, dict) and v.get("update_available")]
        if due:
            print("Updates: " + ", ".join(due) + "  (run `minillama engine update <id>`)")
        print(f"Specul.: {ps['speculative'] or 'none'}")
        st = (ps.get("stats") or {}).get("current") or {}
        last = ps.get("last_gen_tps") or st.get("last_tps")
        peak = st.get("gen_tps")
        if last or peak:
            def _fmt(v):
                try:
                    from . import stats
                    return stats.fmt(v) if v else "–"
                except Exception:
                    return f"{v:.1f} tok/s" if v else "–"
            print(f"Speed:   last {_fmt(last)}  peak {_fmt(peak)}"
                  + (f"  (prompt peak {_fmt(st.get('prompt_tps'))})" if st.get("prompt_tps") else ""))
        if ps["is_moe"]:
            print(f"Experts to CPU: {int(ps['expert_cpu_fraction'] * 100)}% of non-looped layers (on top of --fit)")
        ll = ps.get("llama") or {}
        if ll.get("offloaded"):
            print(f"GPU layers: {ll['offloaded'][0]}/{ll['offloaded'][1]}")
        for l in ll.get("fit", []):
            print("  fit:", l)
    elif ps:
        print("Model:   none loaded")
        tq = ps.get("tune_question") or {}
        if tq.get("text"):
            print(f"Tune:    {tq['text'].splitlines()[0]}")
        tun = ps.get("engine_tune") or {}
        if tun.get("state") and tun.get("state") not in ("idle",):
            print(f"Tuning:  {tun.get('state')} {tun.get('model') or ''} {tun.get('message') or tun.get('error') or ''}".rstrip())
    for g in server.gpu_info():
        print(f"GPU {g['index']}: {g['name']}  {g['used_mb']}/{g['total_mb']} MiB used")
    print()
    _print_endpoints()
    return 0


def _print_endpoints():
    from . import server
    print("Point your apps here:")
    eps = server.endpoints()
    w = max(len(n) for n, _, _ in eps)
    for name, url, note in eps:
        print(f"  {name.ljust(w)}  {url}")
        print(f"  {' ' * w}  {note}")


def cmd_endpoints(a):
    _print_endpoints()
    return 0


def cmd_list(a):
    from . import models
    ms = models.list_models()
    if not ms:
        print("No models. Try `minillama pull <user>/<repo>:<quant>` or `minillama import lmstudio`.")
        return 0
    print(_table([[m.name, _fmt_size(m.size), m.arch + (" MoE" if m.is_moe else ""), str(m.max_ctx),
                   "yes" if m.mmproj else "-"] for m in ms], ["NAME", "SIZE", "ARCH", "MAX CTX", "VISION"]))
    return 0


def cmd_pull(a):
    from . import models, net
    def confirm(total):
        if a.yes:
            return True
        return input(f"Download {_fmt_size(total)}? [y/N] ").strip().lower() == "y"
    try:
        if a.draft:
            return _pull_draft(a, confirm)
        info = models.pull(a.spec, progress=Progress("pull"), confirm_over=confirm)
    except net.WhitelistError as e:
        raise _blocked(e)
    except (LookupError, ValueError, OSError, PermissionError) as e:
        raise SystemExit(f"error: {e}")
    except KeyboardInterrupt:
        raise SystemExit("cancelled")
    print(f"Pulled {info.name} ({_fmt_size(info.size)}, {info.arch}, ctx {info.max_ctx}"
          f"{', vision' if info.mmproj else ''})")
    return 0


def _pull_draft(a, confirm):
    """Look in the same HF repo for a small 'draft' GGUF."""
    from . import models
    repo, _ = models.parse_repo_spec(a.spec)
    files = [f for f in models.hf_files(repo) if "draft" in f["name"].lower() and f["name"].endswith(".gguf")]
    if not files:
        raise SystemExit(f"No draft GGUF found in {repo}.")
    f = files[0]
    if f["size"] > 2 << 30 and not confirm(f["size"]):
        raise SystemExit("cancelled")
    q = f["name"].rsplit("/", 1)[-1][:-5]
    info = models.pull(f"{repo}:{q}", progress=Progress("draft"), mmproj=False)
    print(f"Pulled draft model {info.name}")
    return 0


def _confirm(q: str, yes: bool = False) -> bool:
    if yes:
        return True
    try:
        return input(q + " [y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def cmd_rm(a):
    from . import models
    try:
        info = models.resolve(a.model)
    except KeyError as e:
        raise SystemExit(f"error: {e.args[0]}")
    if _need_daemon():
        ps = _call("GET", "/minillama/ps")
        if ps.get("running") and ps.get("model") == info.name:
            print(f"Refusing to remove {info.name}: it is loaded. Run `minillama unload` first, then try again.")
            return 1
    verb = "Move to _trash" if a.trash else "Delete"
    if not _confirm(f"{verb} {info.name} ({_fmt_size(info.size)})?", a.yes):
        print("Cancelled.")
        return 1
    shared = models.shared_links(info) > 1
    res = models.rm(info.name, trash=a.trash)
    print(f"{'Moved' if a.trash else 'Deleted'} {len(res['files'])} file(s), {_fmt_size(res['bytes'])}.")
    if shared:
        print("Note: these files have other hard links (e.g. an Ollama or LM Studio copy), "
              "so no disk space was freed until the other copies are removed.")
    elif a.trash:
        print("Disk space is freed when you run `minillama trash empty`.")
    return 0


def cmd_trash(a):
    from . import models
    items = models.trash_list()
    if a.action == "list":
        if not items:
            print("_trash is empty.")
        else:
            print(_table([[i["name"], _fmt_size(i["size"])] for i in items], ["FILE", "SIZE"]))
        return 0
    if not items:
        print("_trash is empty.")
        return 0
    total = sum(i["size"] for i in items)
    interactive = bool(sys.stdin) and sys.stdin.isatty()
    if interactive and not _confirm(f"Permanently delete {len(items)} file(s) ({_fmt_size(total)}) from _trash?", a.yes):
        print("Cancelled.")
        return 1
    models.trash_empty()
    print("_trash emptied.")
    return 0


def _wait_port_closed(port, secs=30) -> bool:
    from . import server
    for _ in range(int(secs * 2)):
        if not server.port_open(port):
            return True
        time.sleep(0.5)
    return False


def cmd_restart(a):
    """Restart llama-server and reload the same model (same ctx if it was fixed).
    With --daemon, restart the whole daemon process instead (stop, start, reload)."""
    from . import server
    port = server.public_port()
    up = _need_daemon()
    if up and not a.daemon:
        ps = _call("GET", "/minillama/ps")
        if not ps.get("running"):
            print("MiniLlama is running; no model was loaded, so nothing to restart.")
            return 0
        print(f"Restarting llama-server and reloading {ps['model']} ...")
        ps = _call("POST", "/minillama/restart", timeout=1800)
        print(f"Reloaded {ps['model']} (ctx {ps['ctx']}).")
        return 0
    prev = None
    if up:
        ps = _call("GET", "/minillama/ps")
        if ps.get("running"):
            prev = {"model": ps["model"], "ctx": ps["ctx"] if ps.get("fixed_ctx") else None}
        _call("POST", "/minillama/stop", timeout=60)
        if not _wait_port_closed(port):
            raise SystemExit("error: daemon did not stop; try `minillama kill`")
    _need_daemon(spawn=True)
    print(f"MiniLlama daemon restarted on 127.0.0.1:{port}.")
    if prev:
        print(f"Reloading {prev['model']} ...")
        _call("POST", "/minillama/load", prev, timeout=1800)
        print("Reloaded.")
    return 0


def cmd_kill(a):
    """Last resort: terminate only the PIDs MiniLlama recorded (daemon, llama-server)."""
    from . import procs
    res = procs.kill_tracked()
    if not res:
        print("No tracked MiniLlama processes (no pid files).")
    for r in res:
        print(f"{r['name']} pid {r['pid']}: {r['result']}")
    return 0


def cmd_path(a):
    from . import userpath
    d = userpath.project_dir()
    if a.action == "add":
        ok, bk = userpath.add()
        print(f"Added {d} to your user PATH (old value saved to {bk}). Open a NEW terminal to use `minillama`."
              if ok else f"{d} is already on your user PATH.")
    else:
        ok, bk = userpath.remove()
        print(f"Removed {d} from your user PATH (old value saved to {bk})." if ok else f"{d} was not on your user PATH.")
    return 0


def cmd_import(a):
    from . import models
    if a.source == "ollama":
        return _takeover(a)
    res = models.import_lmstudio(progress=Progress("copy"))
    if not res:
        print("No LM Studio GGUF files found.")
    for r in res:
        print(f"{'FAIL' if r['error'] else r['mode']:6} {r['name']}  {r['error'] or ''}")
    return 0 if all(not r["error"] for r in res) else 1


def _ollama_running() -> bool:
    try:
        import psutil
        return any((p.info["name"] or "").lower().startswith("ollama") for p in psutil.process_iter(["name"]))
    except Exception:  # noqa: BLE001
        return False


def _takeover(a):
    from . import models, server, config
    res = models.takeover_ollama(progress=Progress("copy"))
    print(f"Ollama store: {res['store']}  ({res['found']} model(s) found)")
    if res["found"] == 0:
        print("No Ollama models found, so there is nothing to take over. "
              "(Ollama may already be uninstalled; MiniLlama keeps the models it already has.)")
        return 0
    if _need_daemon():
        _call("POST", "/minillama/unload", timeout=60)    # free VRAM for the tests
    rows, passed = [], 0
    for m in res["models"]:
        if m["error"]:
            rows.append([m["name"], m["mode"] or "-", "FAIL", m["error"][:60]])
            continue
        if a.no_test:
            rows.append([m["name"], m["mode"], "skipped", ""])
            continue
        info = models.resolve(m["name"])
        print(f"Test-loading {info.name} ...", file=sys.stderr)
        ok, msg = server.test_load(info)
        passed += ok
        rows.append([m["name"], m["mode"], "PASS" if ok else "FAIL", "" if ok else msg[:80]])
    print(_table(rows, ["MODEL", "LINK", "TEST", "NOTE"]))
    n = res["found"]
    if a.no_test:
        print("Tests skipped, so I can't say it's safe to uninstall Ollama.")
        return 0
    if passed == n:
        msg = f"All {n} Ollama models work in MiniLlama. It's safe to uninstall Ollama now."
        print(msg)
        if _need_daemon():
            try:
                _call("POST", "/minillama/notify", {"text": msg})
            except SystemExit:
                pass
        if not _ollama_running() and not server.port_open(11434):
            cfg = config.load()
            if cfg.get("port") != 11434:
                cfg["port"] = 11434
                config.save(cfg)
                print("Switched MiniLlama's port to 11434 (restart it to apply).")
        return 0
    bad = [r[0] for r in rows if r[2] != "PASS"]
    print("NOT safe to uninstall Ollama yet. Failed: " + ", ".join(bad))
    return 1


def cmd_update(a):
    from . import engine, net
    try:
        info = engine.check_update()
    except net.WhitelistError as e:
        raise _blocked(e)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"error: update check failed: {e}")
    print(f"Installed: {info['current'] or 'none'}   Latest: {info['latest']} (CUDA {info['cuda_version']})")
    if not info["update_available"]:
        cleanup = engine.prune_versions(keep=2)
        print("llama.cpp is up to date.")
        if cleanup["removed"]:
            print("Removed older builds: " + ", ".join(cleanup["removed"]))
        return 0
    print(f"Installing llama.cpp {info['latest']} ... (newest two builds will be retained)")
    try:
        exe = engine.install(info["latest"], progress=Progress("engine"))
    except net.WhitelistError as e:
        raise _blocked(e)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"error: {e}")
    print(f"llama.cpp is now {exe.parent.name}. The newest two builds are retained. Reload a model to use it.")
    try:
        from . import server
        server.notify_engine_changed()
    except Exception as exc:  # noqa: BLE001
        print(f"(runtime cache invalidate: {exc})", file=sys.stderr)
    return 0


def cmd_selftest(a):
    """Phone link, unload-first switch, and media page self-test. Uses a temp config."""
    from . import selftest
    return selftest.main()


def cmd_version(a):
    print(f"MiniLlama {__version__}")
    try:
        from . import engine
        versions = engine.installed_versions()
        print(f"llama.cpp {engine.current()}  ({engine.server_exe()})")
        print("Retained builds: " + (", ".join(versions[:2]) if versions else "none"))
    except FileNotFoundError:
        print("llama.cpp not installed (run `minillama update`)")
    except Exception as e:  # noqa: BLE001
        print(f"llama.cpp: unknown ({e})")
    _hints()
    return 0


def cmd_net(a):
    from . import net
    if a.action == "list":
        for h in net.list_hosts():
            print(h)
    elif a.action == "allow":
        net.allow(a.host)
        print(f"allowed {a.host}")
    elif a.action == "deny":
        net.deny(a.host)
        print(f"denied {a.host}")
    elif a.action == "firewall":
        return _firewall()
    return 0


def _firewall():
    """Block outbound for llama-server/llama-cli in every engine\\<tag>. ONE UAC prompt, only on request."""
    from . import config
    exes = [p for p in Path(config.engine_dir()).glob("*/llama-*.exe") if p.name in ("llama-server.exe", "llama-cli.exe")]
    if not exes:
        print("No llama.cpp installed yet.")
        return 1
    lines = []
    for p in exes:
        n = f"MiniLlama block {p.parent.name} {p.name}"
        lines.append(f"Get-NetFirewallRule -DisplayName '{n}' -ErrorAction SilentlyContinue | Remove-NetFirewallRule; "
                     f"New-NetFirewallRule -DisplayName '{n}' -Direction Outbound -Program '{p}' -Action Block | Out-Null")
    print("This creates Windows Firewall rules blocking outbound traffic for:")
    for p in exes:
        print("  ", p)
    print("Windows will ask for administrator approval once. Python traffic stays gated by net.py's whitelist.")
    if input("Continue? [y/N] ").strip().lower() != "y":
        return 1
    script = Path(os.environ["TEMP"]) / "minillama_firewall.ps1"
    script.write_text("\n".join(lines), "utf-8")
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"Start-Process powershell -Verb RunAs -Wait -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','{script}'"])
    print("Firewall rules applied." if r.returncode == 0 else "Firewall step was cancelled or failed.")
    return r.returncode


def cmd_mtp(a):
    from . import models, mtp
    try:
        info = models.resolve(a.model)
    except KeyError as e:
        raise SystemExit(f"error: {e.args[0]}")
    mtp.set_mode(info.name, a.mode)
    print(f"mtp for {info.name}: {a.mode} (applies on next load)")
    return 0


def cmd_autostart(a):
    from . import autostart
    if a.state == "on":
        print(f"Autostart on: {autostart.enable()}")
    else:
        print("Autostart off (shortcut moved to _trash)." if autostart.disable() else "Autostart was already off.")
    return 0


def cmd_logs(a):
    from . import logs
    n = len(logs.cleanup(max_age_hours=0))
    print(f"Cleared {n} log file(s).")
    return 0


def cmd_install(a):
    """Install/update llama.cpp and optionally configure the firewall."""
    # Use the same verified update path as the explicit `update` command, so
    # a re-run of install also refreshes the engine and prunes older builds.
    result = cmd_update(a)
    if result:
        return result
    if _confirm("Create firewall rules for llama.cpp (one admin prompt)?"):
        _firewall()
    return 0



def cmd_engine(a):
    """List engines, set one for a model, update one or all, or configure auto-updates."""
    from . import engines, models
    action = getattr(a, "action", None) or "list"
    if action in ("list", "status"):
        rows = []
        try:
            if hasattr(engines, "all_status"):
                rows = engines.all_status(online=True)
            elif hasattr(engines, "status"):
                rows = engines.status()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"error: {exc}")
        if not rows:
            print("No engine status available.")
            return 0
        updates = {}
        try:
            if not hasattr(engines, "all_status"):
                if hasattr(engines, "refresh_support"):
                    engines.refresh_support(online=True)
                if hasattr(engines, "check_updates"):
                    updates = engines.check_updates() or {}
        except Exception as exc:  # noqa: BLE001
            print(f"(engine update check skipped: {exc})", file=sys.stderr)
        def _upd(r):
            if "update_available" in r:
                return "yes" if r.get("update_available") else "no"
            u = updates.get(r.get("id")) or {}
            if u.get("update_available"):
                return f"yes ({u.get('installed') or r.get('version') or '?'} -> {u.get('latest') or r.get('latest')})"
            if r.get("id") and r.get("installed") and r.get("latest") and r.get("version") and r.get("version") != r.get("latest"):
                return "yes"
            return "no"
        print(_table(
            [[str(r.get("id") or ""), str(r.get("name") or ""),
              str(r.get("kind") or "llm"),
              "yes" if r.get("installed") else "no",
              str(r.get("version") or "-"), str(r.get("latest") or "-"),
              _upd(r)]
             for r in rows],
            ["id", "name", "kind", "installed", "version", "latest", "update"]))
        if hasattr(engines, "auto_update_mode"):
            print(f"\nAuto-update mode: {engines.auto_update_mode()} (change with: minillama engine auto-update <off|check|auto>)")
        return 0
    if action == "auto-update":
        mode = (getattr(a, "model", None) or getattr(a, "engine_id", None) or "").strip().lower()
        if not mode:
            print(f"Current auto-update mode: {engines.auto_update_mode()}")
            print("Usage: minillama engine auto-update <off|check|auto>")
            return 0
        try:
            saved = engines.set_auto_update(mode)
        except ValueError as e:
            print(e)
            return 2
        print(f"Auto-update mode set to: {saved}")
        return 0
    if action == "update":
        eid = (getattr(a, "model", None) or getattr(a, "engine_id", None) or "").strip()
        if not eid:
            print("Usage: minillama engine update <id|all>")
            return 2
        if eid.lower() in ("all", "comfyui", "llamacpp", "llama.cpp", "llama") and hasattr(engines, "start_update"):
            target = "llamacpp" if eid.lower() in ("llama.cpp", "llama") else eid.lower()
            print(f"Updating {target} ...")
            try:
                engines.start_update(target)
                res = engines.wait_update(timeout=1800)
            except ValueError as e:
                print(e)
                return 2
            except Exception as e:  # noqa: BLE001
                raise SystemExit(f"error: {e}")
            for k, info in (res.get("results") or {}).items():
                status = info.get("status") or ("ok" if info.get("ok") else "error")
                msg = info.get("message") or info.get("error") or ""
                print(f"  {k}: {status}" + (f" — {msg}" if msg else ""))
            if res.get("state") == "error":
                raise SystemExit(f"error: {res.get('error') or 'update failed'}")
            try:
                from . import server
                server.notify_engine_changed()
            except Exception:  # noqa: BLE001
                pass
            _prompt_tune_after_change()
            return 0
        default = getattr(engines, "LLAMACPP", "llamacpp")
        if eid == default or eid.lower() in ("llamacpp", "llama.cpp", "llama"):
            print("llama.cpp is updated with `minillama update`, not `minillama engine update`.")
            return 2
        known = getattr(engines, "ENGINES", {}) or {}
        eng = known.get(eid)
        if eng is None:
            print(f"unknown engine {eid}; choose from {', '.join(known) or 'the installed engines'}, comfyui, or all")
            return 2
        if getattr(eng, "id", None) == default:
            print("llama.cpp is updated with `minillama update`, not `minillama engine update`.")
            return 2
        name = getattr(eng, "name", None) or eid
        try:
            if hasattr(engines, "refresh_support"):
                engines.refresh_support(online=True)
        except Exception as exc:  # noqa: BLE001
            print(f"(engine support refresh: {exc})", file=sys.stderr)
        print(f"Updating {name} ...")
        try:
            from . import net
            upd = getattr(eng, "update", None)
            if not callable(upd):
                raise SystemExit(f"error: {name} has no update()")
            upd(progress=Progress(name))
        except net.WhitelistError as e:
            raise _blocked(e)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"error: {e}")
        print(f"{name} is up to date. Reload the model (`minillama restart`) to use it.")
        try:
            from . import server
            server.notify_engine_changed()
        except Exception as exc:  # noqa: BLE001
            print(f"(runtime cache invalidate: {exc})", file=sys.stderr)
        _prompt_tune_after_change()
        return 0
    if action == "tune":
        return cmd_engine_tune(a)
    if action == "set":
        model, eid = getattr(a, "model", None), getattr(a, "engine_id", None)
        if not model or eid is None:
            print("Usage: minillama engine set <model> <id|auto>")
            return 2
        try:
            info = models.resolve(model)
            model = info.name
        except KeyError as e:
            # still allow setting by the typed name if the file is not on disk yet
            print(f"note: {e.args[0]}; saving the choice under '{model}'")
        if eid.strip().lower() in ("auto", "clear", "default", "none"):
            eid = ""
        try:
            engines.set_engine(model, eid)
        except ValueError as e:
            print(e)
            return 2
        if eid:
            print(f"{model}: engine set to {eid} (applies on the next model load; `minillama restart` reloads now)")
        else:
            print(f"{model}: engine choice cleared; MiniLlama will ask again if a faster engine supports it")
        return 0
    print("Usage: minillama engine [list|status] | engine set <model> <id|auto> | engine update <id|all> | engine auto-update <off|check|auto> | engine tune <model>")
    return 2





def _prompt_tune_after_change() -> None:
    """After a tty engine install/update, ask per model via engines.tune_question."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return
    from . import engines, models
    fn = getattr(engines, "tune_question", None)
    ans = getattr(engines, "tune_answer", None)
    if not callable(fn) or not callable(ans):
        return
    try:
        found = list(models.list_models())
    except Exception:  # noqa: BLE001
        return
    for info in found:
        try:
            text = fn(info)
        except Exception:  # noqa: BLE001
            continue
        if not text:
            continue
        print(text)
        yes = _confirm("Run Strata speed tuning now? Takes a few minutes at full GPU load", yes=False)
        try:
            ans(info, yes)
        except Exception as exc:  # noqa: BLE001
            print(f"(could not save the answer: {exc})", file=sys.stderr)
            continue
        if yes:
            print(f"Saved. The next Strata start of {info.name} will tune, then later starts will reuse the settings.")
        else:
            print("Keeping the previous settings. MiniLlama will ask again after the next update.")


def cmd_engine_tune(a) -> int:
    """Mark a model to be tuned on the next Strata start (engines.tune_answer)."""
    from . import engines, models
    ans = getattr(engines, "tune_answer", None)
    fn = getattr(engines, "tune_question", None)
    tune_fn = getattr(engines, "tune", None)
    name = (getattr(a, "model", None) or getattr(a, "engine_id", None) or "").strip()
    if not name:
        print("Usage: minillama engine tune <model>")
        return 2
    if not callable(ans) and not callable(tune_fn):
        print("This MiniLlama build has no engine tuner to run.")
        return 2
    try:
        info = models.resolve(name)
    except KeyError as e:
        raise SystemExit(f"error: {e.args[0]}")
    # Direct eng.tune() only if the engine exposes it; otherwise a yes is "tune on next start".
    eng = None
    try:
        chosen = getattr(engines, "chosen", None)
        if callable(chosen):
            eng = chosen(info)
        tune_fn = getattr(eng, "tune", None) if eng is not None else tune_fn
    except Exception:  # noqa: BLE001
        pass
    if callable(ans):
        ans(info, True)
        print(f"Saved. The next Strata start of {info.name} will tune for a few minutes at full GPU load.")
        return 0
    print("This MiniLlama build has no engine tuner to run.")
    return 2


def cmd_cache(a):
    """Force a rebuild of model, runtime, GPU, and engine-support caches."""
    action = getattr(a, "action", None)
    if action != "rebuild":
        print("Usage: minillama cache rebuild")
        return 2
    print("Rebuilding MiniLlama caches (models, runtime plans, engine support, GPUs)...")
    from . import models
    result = models.rebuild_cache()
    try:
        from . import server
        server.invalidate_runtime_cache()
    except Exception as exc:  # noqa: BLE001
        print(f"(runtime cache: {exc})", file=sys.stderr)
    try:
        from . import hw
        gpus = hw.detect_gpus(fresh=True)
        print(f"GPU list refreshed ({len(gpus)} device(s)).")
    except Exception as exc:  # noqa: BLE001
        print(f"(GPU detect: {exc})", file=sys.stderr)
    try:
        from . import engines
        fn = getattr(engines, "refresh_support", None)
        if callable(fn):
            report = fn(force=True)
            if report:
                for eid, msg in report.items():
                    print(f"  {eid}: {msg}")
            else:
                print("Engine support lists rebuilt.")
    except Exception as exc:  # noqa: BLE001
        print(f"(engine support: {exc})", file=sys.stderr)
    names = ", ".join(result.get("names") or []) or "(none)"
    print(f"Scanned {result.get('models', 0)} model(s) in {result.get('seconds', 0)}s: {names}")
    return 0


def cmd_stats(a):
    """Show peak / last tokens/s, or reset them."""
    from . import stats
    action = getattr(a, "action", None)
    if action == "reset":
        model = getattr(a, "model", None) or None
        stats.reset(model)
        print(f"Stats reset for {model}." if model else "All speed stats reset.")
        return 0
    peaks = stats.peaks() if hasattr(stats, "peaks") else {}
    if not peaks:
        print("No speed stats yet. They appear after a reply of at least 16 generated tokens.")
        return 0
    rows = []
    for model, d in sorted(peaks.items()):
        d = d or {}
        rows.append([
            model,
            str(d.get("engine") or "-"),
            stats.fmt(d.get("gen_tps")),
            stats.fmt(d.get("prompt_tps")),
            stats.fmt(d.get("last_tps")),
            str(d.get("runs") or 0),
        ])
    print(_table(rows, ["model", "engine", "peak gen", "peak prompt", "last gen", "runs"]))
    return 0


# --------------------------------------------------------------- config
_BOOL = {"on": True, "true": True, "yes": True, "1": True, "off": False, "false": False, "no": False, "0": False}
# key: (kind, help). kind: bool | int | str | choice tuple. Changes apply on the next model load.
CONFIG_KEYS = {
    "fa": ("bool", "flash attention (on/off)"),
    "cache_type": (("f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"), "KV cache quant, K and V"),
    "performance_profile": (("turbo", "balanced", "ram_safe"), "speed/memory profile (GPU KV with RAM-safe OOM fallback)"),
    "cache_reuse": ("int", "minimum prompt-cache reuse chunk; 0 = disabled"),
    "threads": ("int", "CPU generation threads; 0 = llama.cpp automatic"),
    "threads_batch": ("int", "CPU prompt/batch threads; 0 = llama.cpp automatic"),
    "batch_size": ("int", "logical batch size; 0 = llama.cpp automatic"),
    "ubatch_size": ("int", "physical micro-batch size; 0 = llama.cpp automatic"),
    "ctx": ("int", "explicit context override; 0 = exact GGUF maximum (never auto-shrinks)"),
    "op_offload": ("bool", "host-op offload (off for Inkling avoids the '???' bug)"),
    "parallel": ("int", "parallel request slots (-np)"),
    "webui": ("bool", "llama.cpp web chat page"),
    "idle_unload_minutes": ("int", "unload the model after N idle minutes, 0 = never"),
    "keep_alive": ("bool", "keep the model loaded between requests"),
    "logs": (("on", "off"), "write llama-server logs"),
    "engine_prompt": ("bool", "ask before installing a faster engine for a supported model"),
    "toasts": ("bool", "tray toast notifications (on/off)"),
    "boot_splash": ("bool", "show a startup progress window (on/off)"),
}


def _parse_value(key, raw):
    kind = CONFIG_KEYS[key][0]
    v = str(raw).strip().lower()
    if kind == "bool":
        if v not in _BOOL:
            raise ValueError(f"{key} takes on/off")
        return _BOOL[v]
    if kind == "int":
        number = int(v)
        if key in ("threads", "threads_batch") and number != 0 and not 1 <= number <= 256:
            raise ValueError(f"{key} takes 0 (automatic) or a value from 1 to 256")
        if key == "batch_size" and number != 0 and not 32 <= number <= 32768:
            raise ValueError("batch_size takes 0 (automatic) or a value from 32 to 32768")
        if key == "ubatch_size" and number != 0 and not 16 <= number <= 8192:
            raise ValueError("ubatch_size takes 0 (automatic) or a value from 16 to 8192")
        if key == "cache_reuse" and number != 0 and not 32 <= number <= 4096:
            raise ValueError("cache_reuse takes 0 (disabled) or a value from 32 to 4096")
        return number
    if isinstance(kind, tuple):
        if v not in kind:
            raise ValueError(f"{key} takes one of: {', '.join(kind)}")
        return v
    return raw


_SHOWN_DEFAULTS = {"op_offload": False, "parallel": 1, "toasts": True, "boot_splash": True}


def _show_value(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    return "auto" if v in (None, "") else str(v)


def cmd_config(a):
    from . import config
    cfg = config.load()
    if a.action in (None, "show", "list"):
        print(f"Config file: {config.config_path()}\n")
        for k, (_, h) in CONFIG_KEYS.items():
            print(f"  {k:<20} {_show_value(cfg.get(k, _SHOWN_DEFAULTS.get(k))):<8} {h}")
        print("\nChange with: minillama config set <key> <value>   (reset: minillama config reset <key>)")
        print("Changes apply the next time a model loads (minillama restart reloads it now).")
        return 0
    key = (a.key or "").lower()
    if key not in CONFIG_KEYS:
        print(f"Unknown key '{a.key}'. Keys: {', '.join(CONFIG_KEYS)}")
        return 2
    if a.action == "get":
        print(_show_value(cfg.get(key)))
        return 0
    if a.action == "reset":
        val = config.default_config().get(key)
    else:
        if a.value is None:
            print("Usage: minillama config set <key> <value>")
            return 2
        try:
            val = _parse_value(key, a.value)
        except ValueError as e:
            print(e)
            return 2
        if key == "gpu_main" and val < 0:
            val = None
        if key == "ctx" and val <= 0:
            val = None
    changes = {key: val}
    if key == "cache_type":
        changes["cache_type_custom"] = True
    config.update(**changes)
    print(f"{key} = {_show_value(val)}  (applies on the next model load; `minillama restart` reloads now)")
    return 0


def _upload_multipart(port: int, path: str, field: str, file_path: Path) -> dict:
    import uuid
    import requests
    if not file_path.is_file():
        raise SystemExit(f"error: file not found: {file_path}")
    boundary = "----MiniLlamaCLI" + uuid.uuid4().hex
    raw = file_path.read_bytes()
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{file_path.name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    r = requests.post(
        f"http://127.0.0.1:{port}{path}",
        data=head + raw + tail,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "X-MiniLlama": "1"},
        timeout=120,
    )
    data = r.json() if r.content else {}
    if r.status_code >= 400:
        msg = (data.get("error") or {}).get("message") or data.get("message") or r.text
        raise SystemExit(f"error: {msg}")
    return data


def _run_media_cli(kind: str, body: dict, image_path: str | None = None, audio_path: str | None = None) -> int:
    from . import server
    _need_daemon(spawn=True)
    port = server.public_port()
    if image_path:
        up = _upload_multipart(port, "/api/media/upload", "image", Path(image_path))
        body["image_id"] = up["id"]
    if audio_path:
        up = _upload_multipart(port, "/api/media/upload-audio", "audio", Path(audio_path))
        body["audio_id"] = up["id"]
    job = _call("POST", "/api/media/generate", body, timeout=30)
    jid = job["id"]
    last_line = ""
    while True:
        cur = _call("GET", f"/api/media/jobs/{jid}", timeout=10)
        line = f"[{cur.get('status')}] {cur.get('step') or ''} ({cur.get('progress') or 0}%)"
        if line != last_line:
            print(line, flush=True)
            last_line = line
        if cur.get("status") == "done":
            if cur.get("warning"):
                print(f"warning: {cur['warning']}", file=sys.stderr)
            for f in cur.get("files") or []:
                print(f"{f.get('name') or 'output'}  http://127.0.0.1:{port}{f.get('url')}")
            return 0
        if cur.get("status") == "error":
            raise SystemExit(f"error: {cur.get('error') or 'generation failed'}")
        time.sleep(1.5)


def cmd_lan(a):
    """Manage Phone Link (LAN access, daily token rotation, and 6-digit pairing codes)."""
    from . import lan
    action = getattr(a, "action", None) or "status"
    running = _need_daemon()
    if action in ("on", "off"):
        want = action == "on"
        rot = getattr(a, "rotation", None)
        if getattr(a, "manual", False):
            rot = "manual"
        elif getattr(a, "daily", False):
            rot = "daily"
        payload = {"enabled": want}
        if rot:
            payload["rotation"] = rot
        data = _call("POST", "/minillama/lan", payload, timeout=10) if running else lan.set_enabled(want, rotation=rot)
        print(f"Phone link: {'ON' if data.get('enabled') else 'OFF'}")
        if data.get("enabled"):
            if data.get("url"):
                print(f"LAN URL:    {data['url']}")
            if data.get("mdns_url"):
                print(f"mDNS URL:   {data['mdns_url']}")
            pc = data.get("pairing_code") or {}
            if pc.get("code"):
                print(f"Pair code:  {pc['code']} (expires in {pc.get('ttl', 600)}s)")
        return 0
    if action == "rotate":
        data = _call("POST", "/minillama/lan", {"enabled": True, "rotate_token": True}, timeout=10) if running else lan.set_enabled(True, rotate_token=True)
        print("Rotated LAN access token.")
        if data.get("url"):
            print(f"LAN URL:    {data['url']}")
        return 0
    if action == "rotation":
        mode = (getattr(a, "value", None) or "").strip().lower()
        if mode not in ("daily", "manual"):
            print("Usage: minillama lan rotation <daily|manual>")
            return 2
        if running:
            _call("POST", "/minillama/lan", {"rotation": mode}, timeout=10)
        else:
            lan.set_rotation(mode)
        print(f"LAN token rotation set to: {mode}")
        return 0
    if action == "code":
        refresh = bool(getattr(a, "refresh", False))
        if running:
            pc = _call("GET", f"/minillama/lan/code{'?refresh=1' if refresh else ''}", timeout=5)
        else:
            pc = lan.pairing_code(refresh=refresh)
        print(f"Pairing code: {pc.get('code')} (valid for {pc.get('ttl', 0)}s)")
        return 0
    data = _call("GET", "/minillama/lan", timeout=5) if running else lan.status_payload(include_secrets=True)
    print(f"Phone link: {'ON' if data.get('enabled') else 'OFF'}")
    print(f"Rotation:   {data.get('rotation', 'daily')}")
    if data.get("enabled"):
        if data.get("url"):
            print(f"LAN URL:    {data['url']}")
        if data.get("mdns_url"):
            print(f"mDNS URL:   {data['mdns_url']}")
        pc = data.get("pairing_code") or {}
        if pc.get("code"):
            print(f"Pair code:  {pc['code']} ({pc.get('ttl', 0)}s remaining)")
    fw = data.get("firewall") or {}
    if fw.get("command"):
        print(f"Firewall:   {'active' if fw.get('present') else 'inactive'} ({fw.get('rule')})")
    return 0


def cmd_music(a):
    """Generate a song or music cover locally via YuE2 / ACE-Step."""
    lyrics = a.lyrics or ""
    if getattr(a, "lyrics_file", None):
        lyrics = Path(a.lyrics_file).read_text("utf-8")
    body = {
        "type": "music",
        "prompt": a.style,
        "lyrics": lyrics,
        "planning": a.planning,
        "duration": a.duration,
        "audio_format": a.format,
    }
    if a.model:
        body["model"] = a.model
    if a.audio:
        body["mode"] = "cover"
    params = {}
    if a.steps is not None:
        params["steps"] = a.steps
    if a.bpm is not None:
        params["bpm"] = a.bpm
    if a.seed is not None:
        params["seed"] = a.seed
    if params:
        body["params"] = params
    return _run_media_cli("music", body, audio_path=a.audio)


def cmd_image(a):
    """Generate an image locally via ComfyUI."""
    body = {"type": "image", "prompt": a.prompt, "negative": a.negative or ""}
    if a.model:
        body["model"] = a.model
    if a.aspect:
        body["aspect"] = a.aspect
    if a.lora:
        body["loras"] = list(a.lora)
    params = {}
    for k in ("width", "height", "steps", "cfg", "denoise", "seed"):
        v = getattr(a, k, None)
        if v is not None:
            params[k] = v
    if getattr(a, "upscale", False):
        params["upscale_to"] = 1080
    if params:
        body["params"] = params
    return _run_media_cli("image", body, image_path=a.image)


def cmd_video(a):
    """Generate a video locally via ComfyUI (Wan 2.2 / LTX-Video)."""
    body = {
        "type": "video",
        "prompt": a.prompt,
        "negative": a.negative or "",
        "resolution": a.res,
        "mode": "i2v" if a.image else "t2v",
    }
    if a.model:
        body["model"] = a.model
    if a.lora:
        body["loras"] = list(a.lora)
    params = {}
    for k in ("frames", "fps", "steps", "seed"):
        v = getattr(a, k, None)
        if v is not None:
            params[k] = v
    if params:
        body["params"] = params
    return _run_media_cli("video", body, image_path=a.image)


def cmd_gallery(a):
    """List or delete saved music, image, and video outputs."""
    from . import media
    action = getattr(a, "action", None) or "list"
    if action == "rm":
        if not getattr(a, "item_id", None):
            print("Usage: minillama gallery rm <id> [-y]")
            return 2
        if not _confirm(f"Delete gallery item {a.item_id}?", getattr(a, "yes", False)):
            print("Cancelled.")
            return 1
        try:
            res = media.delete_gallery_file(a.item_id)
        except KeyError as e:
            raise SystemExit(f"error: {e.args[0]}")
        print(f"Deleted {res.get('name')} ({res.get('id')}).")
        return 0
    items = media.list_gallery(kind=getattr(a, "kind", None), limit=int(getattr(a, "limit", 30) or 30))
    if not items:
        print("Gallery is empty.")
        return 0
    rows = [[it["id"], it["kind"], it["name"], _fmt_size(it["size"]),
             time.strftime("%Y-%m-%d %H:%M", time.localtime(it["mtime"]))] for it in items]
    print(_table(rows, ["ID", "KIND", "FILE", "SIZE", "MODIFIED"]))
    return 0


def cmd_search(a):
    """Run an explicit web search (offline unless invoked)."""
    from . import websearch
    q = " ".join(a.query or []).strip()
    if not q:
        print("Usage: minillama search <query>")
        return 2
    results = websearch.search(q, max_results=a.max_results)
    if not results:
        print("No results found.")
        return 0
    for i, r in enumerate(results, 1):
        print(f"{i}. {r.get('title') or r.get('url')}")
        print(f"   {r.get('url')}")
        if r.get("snippet"):
            print(f"   {r['snippet']}")
    return 0


# --------------------------------------------------------------- parser
def cmd_provider(a):
    from . import providers
    if a.action == "list":
        for p in providers.list_providers():
            st = "ON " if p["enabled"] else "off"
            key = p["key_preview"] or "(no key)"
            print(f"  {p['id']:12s} {st}  {p['kind']:9s}  {key:14s}  {p['base_url']}")
        return 0
    if a.action == "set":
        if not a.id:
            raise SystemExit("provider set requires an id (e.g. gemini, anthropic, openai, custom)")
        payload = {"id": a.id, "enabled": not a.disable}
        if a.key is not None:
            payload["api_key"] = a.key
        if a.url:
            payload["base_url"] = a.url
        if a.kind:
            payload["kind"] = a.kind
        if a.models:
            payload["models"] = a.models
        res = providers.upsert_provider(payload)
        print(f"Saved provider {res['id']} ({res['base_url']}, enabled={res['enabled']})")
        return 0
    if a.action == "rm":
        if not a.id:
            raise SystemExit("provider rm requires an id")
        providers.delete_provider(a.id)
        print(f"Removed provider {a.id}")
        return 0
    return 0


def cmd_mcp(a):
    from . import mcp_client
    if a.action == "list":
        rows = mcp_client.list_servers()
        if not rows:
            print("No MCP servers configured. Add one with `minillama mcp add` or import with `minillama plugins import`.")
            return 0
        for s in rows:
            target = s["url"] if s["transport"] == "http" else f"{s['command']} {' '.join(s['args'])}"
            print(f"  {s['id']:16s} {s['transport']:5s}  tools={s['tool_count']}  {target}")
        return 0
    if a.action == "add":
        if not a.id:
            raise SystemExit("mcp add requires a server id")
        payload = {"id": a.id, "name": a.id}
        if a.url:
            payload["transport"] = "http"
            payload["url"] = a.url
        else:
            if not a.command:
                raise SystemExit("mcp add requires --url or --command")
            payload["transport"] = "stdio"
            payload["command"] = a.command
            payload["args"] = a.arg or []
        res = mcp_client.upsert_server(payload)
        print(f"Added MCP server {res['id']} ({res['transport']})")
        return 0
    if a.action == "rm":
        mcp_client.delete_server(a.id)
        print(f"Removed MCP server {a.id}")
        return 0
    if a.action == "refresh":
        res = mcp_client.refresh_server(a.id)
        print(f"Connected {res['id']}: {len(res['tools'])} tool(s)")
        return 0
    return 0


def cmd_plugins(a):
    from . import extensions
    ws = a.workspace or str(Path.cwd())
    if a.action == "import":
        res = extensions.import_from_harnesses(workspace=ws)
        print(f"Detected harnesses: {', '.join(res['harnesses']) or 'none'}")
        print(f"Imported MCP servers: {', '.join(res['imported_mcp']) or 'none'}")
        print(f"Imported skills: {', '.join(res['imported_skills']) or 'none'}")
        return 0
    summary = extensions.extensions_summary(workspace=ws)
    print(f"Plugins dir: {summary['plugins_dir']}")
    print(f"Skills dir:  {summary['skills_dir']}")
    print(f"Native plugins ({len(summary['plugins'])}): {', '.join(p['name'] for p in summary['plugins']) or 'none'}")
    print(f"Installed skills ({len(summary['skills'])}): {', '.join(s['name'] for s in summary['skills']) or 'none'}")
    print(f"MCP servers ({len(summary['mcp_servers'])}): {', '.join(s['id'] for s in summary['mcp_servers']) or 'none'}")
    print(f"Detected external harnesses: {', '.join(summary['detected_harnesses']) or 'none'}")
    return 0


def cmd_app(a):
    from . import desktop_app
    return desktop_app.launch_app(port=a.port, view=a.view)


def cmd_modules(a):
    from . import modules
    if a.action == "install":
        if not a.module_id:
            raise SystemExit("modules install requires a module id (llm, comfyui, desktop_app, android_apk)")
        mid = a.module_id.strip().lower()
        consent = bool(getattr(a, "consent", False))
        meta = modules.MODULES.get(mid)
        if meta and meta.get("requires_consent") and not consent:
            if sys.stdin.isatty():
                ans = input(f"{meta.get('consent_prompt')}\nProceed? [y/N]: ").strip().lower()
                if ans not in ("y", "yes"):
                    print("Cancelled (consent not given).")
                    return 1
                consent = True
            else:
                raise SystemExit(f"error: installing {mid} requires explicit consent (--consent)")
        def _cli_prog(pct: int, msg: str) -> None:
            p_i = max(0, min(100, int(pct)))
            fill = int(p_i * 20 / 100)
            bar = "#" * fill + "-" * (20 - fill)
            end = "\n" if p_i >= 100 else ""
            sys.stdout.write(f"\r[{bar}] {p_i:3d}%  {msg:<60s}{end}")
            sys.stdout.flush()

        modules._install_module_sync(
            mid,
            _cli_prog,
            consent=consent,
            force=bool(getattr(a, "force", False)),
        )
        return 0
    for m in modules.list_modules():
        st = "INSTALLED" if m["installed"] else f"not installed ({m['size_label']})"
        note = " [consent required]" if m.get("requires_consent") and not m["installed"] else ""
        print(f"  {m['id']:12s}  {st:26s}  {m['name']}{note} — {m['description']}")
    return 0


def cmd_apk(a):
    from . import modules
    if a.action == "build":
        modules.start_apk_build(clean=bool(getattr(a, "clean", False)))
        while True:
            cur = modules.apk_build_status()
            pct = max(0, min(100, int(cur.get("progress") or 0)))
            fill = int(pct * 20 / 100)
            bar = "#" * fill + "-" * (20 - fill)
            msg = str(cur.get("message") or "Building MiniLlama.apk...")
            end = "\n" if cur["state"] != "running" else ""
            sys.stdout.write(f"\r[{bar}] {pct:3d}%  {msg:<60s}{end}")
            sys.stdout.flush()
            if cur["state"] != "running":
                if cur["state"] == "done":
                    print(f"Built APK: {cur.get('apk_path')}")
                    return 0
                raise SystemExit(f"error: {cur.get('error') or cur.get('message')}")
            time.sleep(0.4)
    st = modules.apk_build_status()
    print(f"APK Builder installed : {'yes' if st['installed'] else 'no (minillama modules install android_apk)'}")
    print(f"Gradle ready          : {'yes' if st['gradle_ready'] else 'no'}")
    print(f"JDK 17 ready          : {'yes' if st['jdk_ready'] else 'no'}")
    print(f"Android SDK found     : {'yes' if st['sdk_found'] else 'no'}")
    print(f"APK built             : {st['apk_path'] if st['apk_ready'] else 'no'}")
    return 0


def cmd_pull_media(a):
    from . import media_puller
    st = media_puller.start_media_pull(
        a.source,
        target_type=a.type,
        filename=a.filename,
        api_key=a.civitai_key,
        hf_token=getattr(a, "hf_token", None),
    )
    print(st.get("message") or "Downloading...")
    while True:
        cur = media_puller.media_pull_status()
        if cur["state"] != "running":
            if cur["state"] == "done":
                print(cur["message"])
                return 0
            raise SystemExit(f"error: {cur.get('error') or cur.get('message')}")
        time.sleep(0.5)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="minillama", description="Small private llama.cpp manager")
    s = p.add_subparsers(dest="cmd", metavar="command")

    def add(name, fn, help, **kw):
        sp = s.add_parser(name, help=help, **kw)
        sp.set_defaults(fn=fn)
        return sp

    sp = add("serve", cmd_serve, "run the daemon in this terminal (proxy + tray, loads no model)")
    sp.add_argument("--no-tray", action="store_true")
    add("daemon", cmd_daemon, "run the daemon (used by autostart)")
    sp = add("run", cmd_run, "load a model and chat")
    sp.add_argument("model")
    sp.add_argument("prompt", nargs="*", help="optional one-shot prompt")
    sp.add_argument("--ctx", type=int, help="explicit context override (default: full GGUF context)")
    sp = add("load", cmd_load, "load a model without opening a chat")
    sp.add_argument("model")
    sp.add_argument("--ctx", type=int, help="explicit context override (default: full GGUF context)")
    sp = add("unload", cmd_unload, "free the model from VRAM/RAM, keep the daemon")
    sp.add_argument("model", nargs="?")
    add("stop", cmd_stop, "unload and stop the daemon")
    sp = add("restart", cmd_restart, "restart llama-server and reload the same model (--daemon: restart the daemon too)")
    sp.add_argument("--daemon", action="store_true")
    add("kill", cmd_kill, "last resort: kill only MiniLlama's own tracked PIDs")
    add("ps", cmd_ps, "daemon + model + VRAM status")
    add("status", cmd_ps, "same as ps")
    add("endpoints", cmd_endpoints, "show the OpenAI / Claude / Ollama addresses to point apps at")
    add("list", cmd_list, "list local models")
    sp = add("pull", cmd_pull, "download a model (and mmproj) from Hugging Face")
    sp.add_argument("spec", help="[hf.co/]<user>/<repo>[:<quant>]")
    sp.add_argument("--draft", action="store_true", help="download a draft model from the same repo")
    sp.add_argument("-y", "--yes", action="store_true")
    sp = add("rm", cmd_rm, "delete a model (and mmproj); --trash moves it to _trash instead")
    sp.add_argument("model")
    sp.add_argument("-y", "--yes", action="store_true")
    sp.add_argument("--trash", action="store_true")
    sp = add("trash", cmd_trash, "trash list | empty")
    sp.add_argument("action", choices=["list", "empty"])
    sp.add_argument("-y", "--yes", action="store_true")
    sp = add("path", cmd_path, "add/remove the MiniLlama folder on your user PATH")
    sp.add_argument("action", choices=["add", "remove"])
    sp = add("import", cmd_import, "import ollama|lmstudio models (hard links)")
    sp.add_argument("source", choices=["ollama", "lmstudio"])
    sp.add_argument("--no-test", action="store_true")
    sp = add("takeover", cmd_import, "alias: takeover ollama")
    sp.add_argument("source", choices=["ollama"])
    sp.add_argument("--no-test", action="store_true")
    add("update", cmd_update, "install the newest llama.cpp build (retain two versions)")
    add("version", cmd_version, "show versions")
    add("selftest", cmd_selftest, "phone link, unload-first, and media page self-test")
    add("install", cmd_install, "first-time setup (llama.cpp, optional firewall)")
    sp = add("net", cmd_net, "outbound whitelist: list | allow <host> | deny <host> | firewall")
    sp.add_argument("action", choices=["list", "allow", "deny", "firewall"])
    sp.add_argument("host", nargs="?")
    sp = add("mtp", cmd_mtp, "speculative decoding per model: on|off|auto")
    sp.add_argument("mode", choices=["on", "off", "auto"])
    sp.add_argument("model")
    sp = add("autostart", cmd_autostart, "start the daemon at login (loads no model)")
    sp.add_argument("state", choices=["on", "off"])
    sp = add("logs", cmd_logs, "logs clear (delete MiniLlama's log files)")
    sp.add_argument("action", choices=["clear"])
    sp = add("config", cmd_config, "show or change settings: config | config set <key> <value> | get | reset")
    sp.add_argument("action", nargs="?", choices=["show", "list", "get", "set", "reset"])
    sp.add_argument("key", nargs="?")
    sp.add_argument("value", nargs="?")
    sp = add("engine", cmd_engine, "list engines, set one for a model, update one/all, configure auto-update, or queue a tune")
    sp.add_argument("action", nargs="?", choices=["list", "status", "set", "update", "auto-update", "tune"], default="list")
    sp.add_argument("model", nargs="?", help="model name for set/tune, engine id/all for update, or mode for auto-update")
    sp.add_argument("engine_id", nargs="?")
    sp = add("lan", cmd_lan, "Phone Link: status | on | off | rotate | rotation <daily|manual> | code [--refresh]")
    sp.add_argument("action", nargs="?", choices=["status", "on", "off", "rotate", "rotation", "code"], default="status")
    sp.add_argument("value", nargs="?", help="daily|manual for `lan rotation`")
    sp.add_argument("--rotation", choices=["daily", "manual"])
    sp.add_argument("--daily", action="store_true", help="set daily token rotation")
    sp.add_argument("--manual", action="store_true", help="set manual token rotation")
    sp.add_argument("--refresh", action="store_true", help="generate a new 6-digit pairing code")
    sp = add("music", cmd_music, "generate music or a music cover via YuE2 / ACE-Step")
    sp.add_argument("style", help="musical style, genre, instruments, mood")
    sp.add_argument("--lyrics", default="", help="song lyrics (leave blank for instrumental)")
    sp.add_argument("--lyrics-file", help="read lyrics from a text file")
    sp.add_argument("--audio", help="reference audio file for YuE2 music cover")
    sp.add_argument("--model", help="music model name")
    sp.add_argument("--planning", choices=["full", "melody", "off"], default="full")
    sp.add_argument("--duration", type=float, default=120.0, help="max duration in seconds")
    sp.add_argument("--format", choices=["mp3", "flac"], default="mp3")
    sp.add_argument("--bpm", type=int)
    sp.add_argument("--steps", type=int)
    sp.add_argument("--seed", type=int)
    sp = add("image", cmd_image, "generate an image via ComfyUI")
    sp.add_argument("prompt")
    sp.add_argument("--negative", default="")
    sp.add_argument("--model")
    sp.add_argument("--image", help="start image for img2img")
    sp.add_argument("--aspect", choices=["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"])
    sp.add_argument("--width", type=int)
    sp.add_argument("--height", type=int)
    sp.add_argument("--steps", type=int)
    sp.add_argument("--cfg", type=float)
    sp.add_argument("--denoise", type=float)
    sp.add_argument("--lora", action="append", help="LoRA name (repeatable)")
    sp.add_argument("--upscale", action="store_true", help="upscale output to 1080p")
    sp.add_argument("--seed", type=int)
    sp = add("video", cmd_video, "generate a video via ComfyUI (Wan 2.2 / LTX-Video)")
    sp.add_argument("prompt")
    sp.add_argument("--negative", default="")
    sp.add_argument("--model")
    sp.add_argument("--image", help="start image for image-to-video")
    sp.add_argument("--res", choices=["720", "1080"], default="720")
    sp.add_argument("--frames", type=int)
    sp.add_argument("--fps", type=int)
    sp.add_argument("--steps", type=int)
    sp.add_argument("--lora", action="append", help="LoRA name (repeatable)")
    sp.add_argument("--seed", type=int)
    sp = add("gallery", cmd_gallery, "list or remove saved music/image/video outputs")
    sp.add_argument("action", nargs="?", choices=["list", "rm"], default="list")
    sp.add_argument("item_id", nargs="?", help="gallery item id for `gallery rm`")
    sp.add_argument("--kind", choices=["music", "image", "video"])
    sp.add_argument("--limit", type=int, default=30)
    sp.add_argument("-y", "--yes", action="store_true")
    sp = add("search", cmd_search, "explicit DuckDuckGo web search")
    sp.add_argument("query", nargs="+")
    sp.add_argument("--max-results", type=int, default=5)
    sp = add("stats", cmd_stats, "show peak tokens/s, or reset: stats | stats reset [model]")
    sp.add_argument("action", nargs="?", choices=["reset", "show", "list"])
    sp.add_argument("model", nargs="?")
    sp = add("cache", cmd_cache, "force a cache rebuild: cache rebuild")
    sp.add_argument("action", nargs="?", choices=["rebuild"], default="rebuild")
    sp = add("provider", cmd_provider, "manage Cloud & custom LLM providers: list | set | rm")
    sp.add_argument("action", nargs="?", choices=["list", "set", "rm"], default="list")
    sp.add_argument("id", nargs="?", help="provider id (gemini, anthropic, openai, openrouter, deepseek, groq, xai, custom)")
    sp.add_argument("--key", help="API key")
    sp.add_argument("--url", help="base URL")
    sp.add_argument("--kind", choices=["openai", "gemini", "anthropic"])
    sp.add_argument("--models", help="comma-separated model IDs")
    sp.add_argument("--disable", action="store_true")
    sp = add("mcp", cmd_mcp, "manage MCP servers: list | add | rm | refresh")
    sp.add_argument("action", nargs="?", choices=["list", "add", "rm", "refresh"], default="list")
    sp.add_argument("id", nargs="?", help="server id")
    sp.add_argument("--url", help="Streamable HTTP MCP server URL")
    sp.add_argument("--command", help="stdio MCP executable command")
    sp.add_argument("--arg", action="append", help="stdio arg (repeatable)")
    sp = add("plugins", cmd_plugins, "list native plugins/skills or import from Claude/Cursor/OpenCode/Pi/Codex/Cline/Gemini")
    sp.add_argument("action", nargs="?", choices=["list", "import"], default="list")
    sp.add_argument("--workspace", help="workspace directory to scan")
    sp = add("app", cmd_app, "launch MiniLlama as a native desktop app (no browser required)")
    sp.add_argument("--port", type=int, help="MiniLlama HTTP port")
    sp.add_argument("--view", help="initial tab (chat, image, video, music)")
    sp = add("modules", cmd_modules, "list or install optional MiniLlama modules with disk space estimates")
    sp.add_argument("action", nargs="?", choices=["list", "install"], default="list")
    sp.add_argument("module_id", nargs="?", help="module id for install: llm | comfyui | desktop_app | android_apk")
    sp.add_argument("--consent", action="store_true", help="explicitly consent to installing optional toolchains like android_apk (Gradle + JDK 17)")
    sp.add_argument("--force", action="store_true", help="re-download and reinstall the module even if already installed")
    sp = add("apk", cmd_apk, "check Android APK build readiness or build MiniLlama.apk locally")
    sp.add_argument("action", nargs="?", choices=["status", "build"], default="status")
    sp.add_argument("--clean", action="store_true", help="run gradle clean before assembleDebug")
    sp = add("pull-media", cmd_pull_media, "download an image, video (Wan/LTX), or music (YuE2/ACE-Step) ComfyUI model from Civitai, Hugging Face, or URL")
    sp.add_argument("source", help="Civitai URL/ID (civitai:12345), hf:user/repo:file.safetensors, or direct URL")
    sp.add_argument("--type", choices=["checkpoint", "lora", "diffusion_model", "vae", "text_encoder", "upscaler", "audio_encoder", "controlnet"])
    sp.add_argument("--filename", help="optional target filename")
    sp.add_argument("--civitai-key", help="optional Civitai API key")
    sp.add_argument("--hf-token", help="optional Hugging Face token for gated repos")
    return p


def main(argv=None) -> int:
    p = build_parser()
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        p.print_help()
        return 0
    if a.cmd == "net" and a.action in ("allow", "deny") and not a.host:
        p.error("net allow/deny needs a host")
    try:
        return a.fn(a) or 0
    except (ConnectionError, http.client.HTTPException) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())