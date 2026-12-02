"""System tray icon (pystray)."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import webbrowser

import pystray
from PIL import Image, ImageDraw

from . import config, models, server


def confirm_dialog(text: str, title: str = "MiniLlama") -> bool:
    """Cross-platform Yes/No dialog (MessageBoxW on Windows, osascript on macOS, zenity/kdialog on Linux)."""
    if sys.platform.startswith("win"):
        return ctypes.windll.user32.MessageBoxW(0, text, title, 0x4 | 0x30 | 0x100 | 0x40000) == 6
    if sys.platform == "darwin":
        try:
            script = 'display dialog (system attribute "ML_TEXT") with title (system attribute "ML_TITLE") buttons {"Cancel", "Delete"} default button "Cancel"'
            r = subprocess.run(["osascript", "-e", script], env={**os.environ, "ML_TEXT": text, "ML_TITLE": title},
                               capture_output=True, check=False)
            return r.returncode == 0
        except OSError:
            return False
    for cmd in (["zenity", "--question", "--title", title, "--text", text],
                ["kdialog", "--title", title, "--yesno", text]):
        try:
            return subprocess.run(cmd, capture_output=True, check=False).returncode == 0
        except OSError:
            continue
    return False


def delete_model(mgr: "server.Manager", name: str, ask=confirm_dialog) -> bool:
    """Confirm, unload if it is the loaded model, then really delete it (+ mmproj)."""
    info = models.resolve(name)
    shared = models.shared_links(info) > 1
    msg = f"Delete {info.name} ({info.size / 1e9:.1f} GB)?\n\nThis cannot be undone."
    if shared:
        msg += "\n\nAnother hard link to the file exists (e.g. Ollama), so no disk space will be freed."
    loaded = mgr.ps()
    if loaded["running"] and loaded["model"] == info.name:
        msg += "\n\nIt is loaded and will be unloaded first."
    if not ask(msg, "Delete model"):
        return False
    if loaded["running"] and loaded["model"] == info.name:
        mgr.unload()
    models.rm(info.name)
    return True


ICON_PNG = os.path.join(os.path.dirname(__file__), "assets", "minillama.png")


def make_icon(loaded: bool) -> Image.Image:
    """Green "ml" logo; shown greyed out while no model is loaded."""
    try:
        img = Image.open(ICON_PNG).convert("RGBA").resize((64, 64), Image.LANCZOS)
        if not loaded:
            r, g, b, a = img.split()
            grey = Image.merge("RGB", (r, g, b)).convert("L").convert("RGB")
            img = Image.merge("RGBA", (*grey.split(), a))
        return img
    except OSError:
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((2, 2, 62, 62), fill=(1, 168, 99, 255) if loaded else (90, 90, 100, 255))
        d.line([(16, 46), (16, 18), (32, 36), (48, 18), (48, 46)], fill="white", width=6, joint="curve")
        return img

def copy_text(text: str) -> None:
    if os.name == "nt":
        subprocess.run(["clip"], input=text.encode("utf-16-le"), creationflags=0x08000000, check=False)
        return
    if sys.platform == "darwin":
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=False)
        return
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        try:
            subprocess.run(cmd, input=text.encode("utf-8"), check=False)
            return
        except OSError:
            continue


def _bar_text(percent, step) -> str:
    try:
        from . import boot
        return boot.progress_text(int(percent or 0), step or "")
    except Exception:  # noqa: BLE001
        return f"{int(percent or 0)}% {step or ''}".strip()


def status_text(mgr: "server.Manager", ps: dict | None = None) -> str:
    ps = ps if ps is not None else mgr.ps()
    boot_st = ps.get("boot") or {}
    if boot_st and not boot_st.get("ready"):
        return _bar_text(boot_st.get("percent"), boot_st.get("step") or "Starting…")
    if ps["state"] in ("loading", "reloading"):
        lp = ps.get("load_progress") or {}
        if lp.get("percent") is not None:
            return _bar_text(lp.get("percent"), lp.get("step") or "Loading…")
        return f"{ps['state'].capitalize()}..."
    tun = ps.get("engine_tune") or {}
    if tun.get("state") == "running":
        return _bar_text(tun.get("progress"), tun.get("message") or "Tuning, first start takes a few minutes")
    if not ps["running"]:
        return "No model loaded"
    used = sum(g["used_mb"] for g in ps.get("gpus") or []) / 1024
    eng = ps.get("engine_name") or ps.get("engine")
    suffix = f" | {eng}" if eng else ""
    st = (ps.get("stats") or {}).get("current") or {}
    last = ps.get("last_gen_tps") or st.get("last_tps")
    if last:
        try:
            from . import stats
            suffix += f" | {stats.fmt(last)}"
        except Exception:  # noqa: BLE001
            suffix += f" | {float(last):.1f} tok/s"
    return f"{ps['model']} | ctx {ps['ctx']} | {used:.1f} GB VRAM{suffix}"


def _snapshot(ps: dict) -> tuple:
    """Fields that change the tray icon or menu structure. Cheap; no list_models()."""
    q = ps.get("engine_question") or {}
    tq = ps.get("tune_question") or {}
    tun = ps.get("engine_tune") or {}
    inst = ps.get("engine_install") or {}
    updates = ps.get("engine_updates") or {}
    due = tuple(sorted(k for k, v in updates.items() if isinstance(v, dict) and v.get("update_available")))
    boot_st = ps.get("boot") or {}
    lp = ps.get("load_progress") or {}
    return (ps.get("running"), ps.get("state"), ps.get("model"), ps.get("ctx"),
            ps.get("engine"), q.get("engine"), tq.get("model"), tun.get("state"), tun.get("progress"),
            inst.get("state"), inst.get("progress"), due,
            boot_st.get("ready"), boot_st.get("percent"), lp.get("percent"), lp.get("step"))


def run(mgr: "server.Manager", on_quit, holder: dict) -> None:
    try:
        from . import boot as boot_mod
        boot_mod.show_splash_until_ready()
        if boot_mod.shutting_down():
            return
    except Exception:  # noqa: BLE001
        pass

    def threaded(fn, *a):
        def go(icon=None, item=None):
            def work():
                try:
                    fn(*a)
                except Exception as e:  # noqa: BLE001
                    icon_.notify(str(e)[:200], "MiniLlama")
            threading.Thread(target=work, daemon=True).start()
        return go

    def load_items():
        ms = models.list_models()
        if not ms:
            yield pystray.MenuItem("(no models, run `minillama pull`)", None, enabled=False)
        for m in ms:
            yield pystray.MenuItem(m.name, threaded(mgr.load, m.name),
                                   checked=lambda item, n=m.name: bool(mgr.ps()["model"] == n))

    def delete_items():
        ms = models.list_models()
        if not ms:
            yield pystray.MenuItem("(no models)", None, enabled=False)
        for m in ms:
            yield pystray.MenuItem(m.name, threaded(delete_model, mgr, m.name))

    def open_chat(icon, item):
        # The dashboard is served by MiniLlama's public proxy port and works
        # independently of whether a model is currently loaded.
        webbrowser.open(f"http://127.0.0.1:{server.public_port()}/")

    def open_app():
        from . import desktop_app
        desktop_app.spawn_app(port=server.public_port())

    def open_view(view: str):
        def _go(icon=None, item=None):
            webbrowser.open(f"http://127.0.0.1:{server.public_port()}/?view={view}")
        return _go

    def open_phone_page(icon, item):
        webbrowser.open(f"http://127.0.0.1:{server.public_port()}/?view=phone")

    def set_lan(want: bool):
        from . import lan
        lan.set_enabled(bool(want))
        server.schedule_rebind()
        # Do not notify the phone URL: it contains the access token.

    def rotate_lan_token():
        from . import lan
        lan.set_enabled(True, rotate_token=True)
        icon_.notify("Rotated phone link access token.", "MiniLlama")

    def set_lan_rotation(mode: str):
        from . import lan
        lan.set_rotation(mode)
        icon_.notify(f"Phone link token rotation: {mode}", "MiniLlama")

    def copy_phone_url(icon=None, item=None):
        from . import lan
        url = lan.phone_url() if lan.is_enabled() else None
        if url:
            copy_text(url)
        else:
            raise RuntimeError("Turn on the phone link first")

    def copy_mdns_url(icon=None, item=None):
        from . import lan
        url = lan.mdns_url() if lan.is_enabled() else None
        if url:
            copy_text(url)
        else:
            raise RuntimeError("Turn on the phone link first")

    def copy_pairing_code(icon=None, item=None):
        from . import lan
        if not lan.is_enabled():
            raise RuntimeError("Turn on the phone link first")
        code = (lan.pairing_code() or {}).get("code")
        if code:
            copy_text(code)
            icon_.notify(f"Pairing code {code} copied.", "MiniLlama")

    def new_pairing_code():
        from . import lan
        pc = lan.pairing_code(refresh=True)
        icon_.notify(f"New pairing code: {pc.get('code')}", "MiniLlama")

    def phone_menu():
        from . import lan
        return pystray.Menu(
            pystray.MenuItem(
                (lambda item: "LAN: on" if lan.is_enabled() else "LAN: off"),
                None, enabled=False),
            pystray.MenuItem("Turn on", threaded(set_lan, True),
                             checked=lambda item: lan.is_enabled()),
            pystray.MenuItem("Turn off", threaded(set_lan, False),
                             checked=lambda item: not lan.is_enabled()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                (lambda item: f"Pairing code: {(lan.pairing_code() or {}).get('code') or '------'} (copy)" if lan.is_enabled() else "Pairing code (turn on first)"),
                copy_pairing_code, enabled=lambda item: lan.is_enabled()),
            pystray.MenuItem("Generate new pairing code", threaded(new_pairing_code),
                             enabled=lambda item: lan.is_enabled()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                (lambda item: url if (url := (lan.phone_url() if lan.is_enabled() else None)) else "LAN URL (turn on first)"),
                copy_phone_url, enabled=lambda item: lan.is_enabled()),
            pystray.MenuItem(
                (lambda item: murl if (murl := (lan.mdns_url() if lan.is_enabled() else None)) else ".local URL (turn on first)"),
                copy_mdns_url, enabled=lambda item: lan.is_enabled()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Daily token rotation", threaded(set_lan_rotation, "daily"),
                             checked=lambda item: lan.rotation_mode() == "daily"),
            pystray.MenuItem("Manual token rotation", threaded(set_lan_rotation, "manual"),
                             checked=lambda item: lan.rotation_mode() == "manual"),
            pystray.MenuItem("Rotate token now", threaded(rotate_lan_token),
                             enabled=lambda item: lan.is_enabled()),
            pystray.MenuItem("Open QR / phone link page", open_phone_page),
        )

    def check_update():
        from . import engines
        rows = engines.all_status(online=True)
        due = [f"{r['name']} ({r.get('version') or '?'} -> {r.get('latest')})" for r in rows if r.get("update_available")]
        if due:
            icon_.notify("Updates available: " + ", ".join(due), "MiniLlama")
        else:
            icon_.notify("All installed engines are up to date.", "MiniLlama")

    def update_all_engines():
        from . import engines
        engines.start_update("all")
        res = engines.wait_update(timeout=1800)
        if res.get("state") == "error":
            icon_.notify(f"Engine update error: {res.get('error') or 'failed'}", "MiniLlama")
        else:
            summary = ", ".join(f"{k}: {v.get('status') or ('ok' if v.get('ok') else 'error')}" for k, v in (res.get("results") or {}).items())
            icon_.notify(f"Engines updated ({summary or 'done'})", "MiniLlama")

    def set_auto_update(mode: str):
        from . import engines
        engines.set_auto_update(mode)
        icon_.notify(f"Engine auto-update: {mode}", "MiniLlama")

    def engines_menu():
        from . import engines
        return pystray.Menu(
            pystray.MenuItem("Check all engines for updates", threaded(check_update)),
            pystray.MenuItem("Update all installed engines", threaded(update_all_engines)),
            pystray.MenuItem("Auto-update mode", pystray.Menu(
                pystray.MenuItem("Off", threaded(set_auto_update, "off"),
                                 checked=lambda item: engines.auto_update_mode() == "off"),
                pystray.MenuItem("Check only", threaded(set_auto_update, "check"),
                                 checked=lambda item: engines.auto_update_mode() == "check"),
                pystray.MenuItem("Auto", threaded(set_auto_update, "auto"),
                                 checked=lambda item: engines.auto_update_mode() == "auto"),
            )),
            pystray.MenuItem("Open Engine Manager", open_view("engine")),
        )

    def studios_menu():
        return pystray.Menu(
            pystray.MenuItem("Chat", open_view("chat")),
            pystray.MenuItem("Music Studio (YuE2 / ACE-Step)", open_view("music")),
            pystray.MenuItem("Image Studio", open_view("image")),
            pystray.MenuItem("Video Studio", open_view("video")),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Overview", open_view("overview")),
            pystray.MenuItem("Model Library", open_view("models")),
            pystray.MenuItem("Performance Lab", open_view("performance")),
            pystray.MenuItem("Engine Manager", open_view("engine")),
        )

    def open_logs(icon, item):
        folder = str(config.logs_dir())
        if os.name == "nt":
            os.startfile(folder)  # noqa: S606 - local folder
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])

    def _answer(yes: bool):
        ps = mgr.ps()
        q = ps.get("engine_question") or {}
        model = ps.get("model")
        engine = q.get("engine")
        if not model or not engine:
            return
        fn = getattr(mgr, "answer_engine", None)
        if callable(fn):
            fn(model, engine, yes)
            return
        # Fallback if this daemon was started before answer_engine existed
        import json, http.client
        c = http.client.HTTPConnection("127.0.0.1", server.public_port(), timeout=30)
        c.request("POST", "/minillama/engine-answer",
                  json.dumps({"model": model, "engine": engine, "yes": yes}),
                  {"Content-Type": "application/json", "X-MiniLlama": "1"})
        c.getresponse().read()
        c.close()

    def _answer_tune(yes: bool):
        ps = mgr.ps()
        q = ps.get("tune_question") or {}
        model = q.get("model") or ps.get("model")
        if not model:
            return
        fn = getattr(server, "answer_tune", None)
        if callable(fn):
            fn(mgr, model, yes)
            return
        import json, http.client
        c = http.client.HTTPConnection("127.0.0.1", server.public_port(), timeout=30)
        c.request("POST", "/minillama/tune-answer",
                  json.dumps({"model": model, "yes": yes}),
                  {"Content-Type": "application/json", "X-MiniLlama": "1"})
        c.getresponse().read()
        c.close()

    def build_menu():
        items = [
            pystray.MenuItem(lambda item: status_text(mgr), None, enabled=False),
            pystray.Menu.SEPARATOR,
        ]
        try:
            ps = mgr.ps()
            q = ps.get("engine_question") or {}
            inst = ps.get("engine_install") or {}
            if inst.get("state") == "installing":
                items.append(pystray.MenuItem(
                    f"Installing {inst.get('engine') or 'engine'}… {inst.get('progress') or 0}%",
                    None, enabled=False))
            elif ps.get("running") and q.get("engine"):
                name = q.get("name") or q.get("engine")
                items.append(pystray.MenuItem(
                    f"Use {name} for this model? (faster)",
                    pystray.Menu(
                        pystray.MenuItem("Yes", threaded(_answer, True)),
                        pystray.MenuItem("No", threaded(_answer, False)),
                    )))
            tq = ps.get("tune_question") or {}
            tun = ps.get("engine_tune") or {}
            if tun.get("state") == "running":
                items.append(pystray.MenuItem(
                    tun.get("message") or "Tuning, first start takes a few minutes",
                    None, enabled=False))
            elif tq.get("model") and tq.get("text"):
                label = (tq.get("text") or "").splitlines()[0]
                items.append(pystray.MenuItem(
                    label[:80] or f"Tune {tq.get('model')} now?",
                    pystray.Menu(
                        pystray.MenuItem("Yes", threaded(_answer_tune, True)),
                        pystray.MenuItem("No", threaded(_answer_tune, False)),
                    )))
            for eid, info in (ps.get("engine_updates") or {}).items():
                if isinstance(info, dict) and info.get("update_available"):
                    cmd = f"minillama engine update {eid}"
                    items.append(pystray.MenuItem(
                        f"{eid} update available — run `{cmd}`",
                        None, enabled=False))
            if ps.get("running"):
                st = (ps.get("stats") or {}).get("current") or {}
                try:
                    from . import stats as stats_mod
                    last = stats_mod.fmt(ps.get("last_gen_tps") or st.get("last_tps"))
                    peak = stats_mod.fmt(st.get("gen_tps"))
                    items.append(pystray.MenuItem(
                        f"Speed: last {last}  peak {peak}", None, enabled=False))
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        items += [
            pystray.MenuItem("Load model", pystray.Menu(load_items)),
            pystray.MenuItem("Unload", threaded(mgr.unload)),
            pystray.MenuItem("Delete model...", pystray.Menu(delete_items)),
            pystray.MenuItem("Server addresses (click to copy)", pystray.Menu(*[
                pystray.MenuItem(f"{n}: {u}", (lambda u: lambda icon, item: copy_text(u))(u))
                for n, u, _ in server.endpoints()])),
            pystray.MenuItem("Phone link", phone_menu()),
            pystray.MenuItem("Open APP", threaded(open_app), default=True),
            pystray.MenuItem("Open dashboard", open_chat),
            pystray.MenuItem("Studios", studios_menu()),
            pystray.MenuItem("Engines & updates", engines_menu()),
            pystray.MenuItem("Open logs folder", open_logs),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Restart server", threaded(mgr.restart)),
            pystray.MenuItem("Stop server", lambda icon, item: on_quit()),
            pystray.MenuItem("Quit", lambda icon, item: on_quit()),
        ]
        return pystray.Menu(*items)

    icon_ = pystray.Icon("MiniLlama", make_icon(False), "MiniLlama", build_menu())
    holder["icon"] = icon_
    def _toast(msg):
        try:
            icon_.notify(msg[:250], "MiniLlama")
        except Exception:  # noqa: BLE001
            pass
    mgr.notify = _toast
    try:
        from . import boot as boot_mod
        boot_mod.set_notifier(_toast)
        if boot_mod.toasts_enabled() and boot_mod.is_ready():
            _toast("MiniLlama is ready")
    except Exception:  # noqa: BLE001
        pass

    def refresher():
        last = None
        stop = threading.Event()
        holder["_stop"] = stop
        while not stop.wait(3):
            try:
                try:
                    mgr.reap_if_dead()
                except Exception:  # noqa: BLE001
                    pass
                ps = mgr.ps()
                cur = _snapshot(ps)
                if cur != last:
                    icon_.icon = make_icon(bool(ps.get("running")))
                    icon_.menu = build_menu()
                    icon_.update_menu()
                    last = cur
                icon_.title = "MiniLlama: " + status_text(mgr, ps)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=refresher, daemon=True).start()
    icon_.run()
    if holder.get("_stop"):
        holder["_stop"].set()
