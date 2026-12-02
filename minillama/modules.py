"""Modular installation catalog & on-demand module installer with disk space estimates."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

from . import config, net

_LOG = logging.getLogger("minillama.modules")
_LOCK = threading.Lock()
_THREAD: Optional[threading.Thread] = None
_INSTALL_STATE: dict[str, Any] = {
    "state": "idle",
    "module": None,
    "progress": 0,
    "message": "",
    "error": None,
}

_APK_LOCK = threading.RLock()
_APK_THREAD: Optional[threading.Thread] = None
_APK_STATE: dict[str, Any] = {
    "state": "idle",
    "progress": 0,
    "message": "",
    "task": None,
    "logs": [],
    "apk_path": None,
    "error": None,
}

GRADLE_VERSION = "8.10.2"
GRADLE_ZIP_URL = f"https://services.gradle.org/distributions/gradle-{GRADLE_VERSION}-bin.zip"

MODULES: dict[str, dict[str, Any]] = {
    "core": {
        "id": "core",
        "name": "MiniLlama Core",
        "description": "Local server, dashboard UI, Phone Link (LAN + HTTPS PWA), and OpenAI/Ollama API.",
        "size_mb": 45,
        "size_label": "~45 MB",
        "required": True,
        "requires_consent": False,
    },
    "llm": {
        "id": "llm",
        "name": "Local LLM Inference",
        "description": "llama.cpp server engine for running local GGUF models with auto multi-GPU placement.",
        "size_mb": 180,
        "size_label": "~180 MB",
        "required": False,
        "requires_consent": False,
    },
    "comfyui": {
        "id": "comfyui",
        "name": "Media Studio (ComfyUI)",
        "description": "Local Image (SDXL/Flux), Video (Wan 2.2/LTX), Music (YuE2/ACE-Step), and Civitai/HF model puller.",
        "size_mb": 4600,
        "size_label": "~4.5 GB",
        "required": False,
        "requires_consent": False,
    },
    "desktop_app": {
        "id": "desktop_app",
        "name": "Native Desktop App",
        "description": "Standalone native desktop window via pywebview (no web browser required).",
        "size_mb": 25,
        "size_label": "~25 MB",
        "required": False,
        "requires_consent": False,
    },
    "android_apk": {
        "id": "android_apk",
        "name": "Android APK Builder (Gradle + JDK 17)",
        "description": "Portable Gradle 8.10.2 (+ Temurin JDK 17 if needed) inside MiniLlama's private tools folder to build MiniLlama.apk locally. Installed only with your consent.",
        "size_mb": 340,
        "size_label": "~340 MB",
        "required": False,
        "requires_consent": True,
        "consent_prompt": (
            "Download portable Gradle 8.10.2 (from services.gradle.org) and portable Adoptium Temurin JDK 17 "
            "(if no JDK 17+ is installed) into MiniLlama's private engines/android-tools/ directory (~340 MB)? "
            "Nothing is added to your system PATH or registry."
        ),
    },
}


def android_tools_dir() -> Path:
    return config.data_dir() / "engines" / "android-tools"


def android_project_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "mobile" / "android"


_APK_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def android_release_apk_path() -> Path:
    return android_project_dir() / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"


def android_debug_apk_path() -> Path:
    return android_project_dir() / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"


def android_apk_path() -> Path:
    rel = android_release_apk_path()
    if rel.is_file():
        return rel
    dbg = android_debug_apk_path()
    if dbg.is_file():
        return dbg
    return rel


def _sha256_file_cached(path: Path) -> str:
    st = path.stat()
    key = (str(path), int(st.st_size), int(st.st_mtime_ns))
    cached = _APK_SHA_CACHE.get(key)
    if cached:
        return cached
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    _APK_SHA_CACHE.clear()
    _APK_SHA_CACHE[key] = digest
    return digest


def _gradle_default_apk_version() -> tuple[int, str]:
    vc, vn = 2, "1.1.0"
    gradle_file = android_project_dir() / "app" / "build.gradle.kts"
    try:
        txt = gradle_file.read_text("utf-8")
        m_vc = re.search(r'minillamaVersionCode[^?]*\?\:\s*(\d+)', txt) or re.search(r'\bversionCode\s*=\s*(\d+)', txt)
        m_vn = re.search(r'minillamaVersionName[^?]*\?\:\s*"([^"]+)"', txt) or re.search(r'\bversionName\s*=\s*"([^"]+)"', txt)
        if m_vc:
            vc = int(m_vc.group(1))
        if m_vn:
            vn = m_vn.group(1)
    except OSError:
        pass
    return vc, vn


def apk_meta_path(apk: Optional[Path] = None) -> Path:
    target = apk or android_apk_path()
    return target.with_name("apk-meta.json")


def apk_version_info() -> dict[str, Any]:
    """Return metadata for the currently built Android APK (used by APK auto-updater)."""
    apk = android_apk_path()
    def_vc, def_vn = _gradle_default_apk_version()
    if not apk.is_file():
        return {
            "built": False,
            "version_code": def_vc,
            "version_name": def_vn,
            "sha256": "",
            "size_bytes": 0,
            "size_mb": 0.0,
            "mtime": 0.0,
            "signed_release": False,
            "filename": "MiniLlama.apk",
            "download_url": "/api/android/minillama.apk",
        }
    st = apk.stat()
    sha = _sha256_file_cached(apk)
    vc, vn = def_vc, def_vn
    signed_release = apk.name == "app-release.apk"
    meta_file = apk_meta_path(apk)
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text("utf-8"))
            if isinstance(meta, dict):
                if int(meta.get("version_code") or 0) > 0:
                    vc = int(meta["version_code"])
                if str(meta.get("version_name") or "").strip():
                    vn = str(meta["version_name"]).strip()
                if "signed_release" in meta:
                    signed_release = bool(meta["signed_release"])
        except (OSError, ValueError, TypeError):
            pass
    return {
        "built": True,
        "version_code": vc,
        "version_name": vn,
        "sha256": sha,
        "size_bytes": int(st.st_size),
        "size_mb": round(st.st_size / (1 << 20), 2),
        "mtime": round(st.st_mtime, 2),
        "signed_release": signed_release,
        "filename": "MiniLlama.apk",
        "download_url": "/api/android/minillama.apk",
    }


def ensure_android_keystore(jdk_home: Path) -> Optional[dict[str, str]]:
    """Ensure a persistent local release signing keystore exists so APK updates keep the same signature."""
    cfg_dir = config.app_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ks_path = cfg_dir / "android-release.jks"
    meta_path = cfg_dir / "android-release.json"

    if ks_path.is_file() and meta_path.is_file():
        try:
            info = json.loads(meta_path.read_text("utf-8"))
            if all(str(info.get(k) or "").strip() for k in ("store_password", "key_alias", "key_password")):
                return {
                    "store_file": str(ks_path),
                    "store_password": str(info["store_password"]),
                    "key_alias": str(info["key_alias"]),
                    "key_password": str(info["key_password"]),
                }
        except (OSError, ValueError):
            pass

    keytool = jdk_home / "bin" / ("keytool.exe" if os.name == "nt" else "keytool")
    if not keytool.is_file():
        return None
    if ks_path.exists():
        try:
            ks_path.unlink()
        except OSError:
            pass

    pw = secrets.token_urlsafe(24)
    alias = "minillama"
    r = subprocess.run(
        [
            str(keytool),
            "-genkeypair",
            "-v",
            "-storetype", "PKCS12",
            "-keystore", str(ks_path),
            "-storepass", pw,
            "-alias", alias,
            "-keypass", pw,
            "-keyalg", "RSA",
            "-keysize", "2048",
            "-sigalg", "SHA256withRSA",
            "-validity", "10000",
            "-dname", "CN=MiniLlama Local, OU=MiniLlama, O=MiniLlama, C=US",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if r.returncode != 0 or not ks_path.is_file():
        _LOG.warning("keytool failed to create release keystore: %s", (r.stderr or r.stdout or "")[:300])
        return None
    payload = {"store_password": pw, "key_alias": alias, "key_password": pw}
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if os.name != "nt":
        for p in (ks_path, meta_path):
            try:
                p.chmod(0o600)
            except OSError:
                pass
    return {"store_file": str(ks_path), **payload}


def _next_apk_version() -> tuple[int, str]:
    def_vc, _ = _gradle_default_apk_version()
    cfg = config.load()
    cur = int(cfg.get("android_apk_version_code") or 0)
    nxt = max(def_vc, cur + 1)
    cfg["android_apk_version_code"] = nxt
    config.save(cfg)
    minor_patch = max(0, nxt - 2)
    return nxt, f"1.1.{minor_patch}"


def find_gradle() -> Optional[Path]:
    exe = "gradle.bat" if os.name == "nt" else "gradle"
    portable = android_tools_dir() / f"gradle-{GRADLE_VERSION}" / "bin" / exe
    if portable.is_file():
        return portable
    found = shutil.which("gradle")
    return Path(found) if found else None


def _is_jdk_root(p: Path) -> bool:
    javac = "javac.exe" if os.name == "nt" else "javac"
    java = "java.exe" if os.name == "nt" else "java"
    return (p / "bin" / javac).is_file() and (p / "bin" / java).is_file()


def find_jdk_home() -> Optional[Path]:
    jdk_base = android_tools_dir() / "jdk-17"
    if jdk_base.is_dir():
        if _is_jdk_root(jdk_base):
            return jdk_base
        for child in sorted(jdk_base.iterdir()):
            if child.is_dir():
                if _is_jdk_root(child):
                    return child
                mac_home = child / "Contents" / "Home"
                if _is_jdk_root(mac_home):
                    return mac_home
    for env_key in ("JAVA_HOME", "JDK_HOME"):
        raw = os.environ.get(env_key, "").strip()
        if raw and _is_jdk_root(Path(raw)):
            return Path(raw)
    studio_candidates = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Android" / "Android Studio" / "jbr",
        Path("/Applications/Android Studio.app/Contents/jbr/Contents/Home"),
    ]
    for cand in studio_candidates:
        if _is_jdk_root(cand):
            return cand
    found = shutil.which("javac")
    if found:
        home = Path(found).resolve().parent.parent
        if _is_jdk_root(home):
            return home
    return None


def find_android_sdk() -> Optional[Path]:
    candidates: list[Path] = []
    for k in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        v = os.environ.get(k, "").strip()
        if v:
            candidates.append(Path(v))
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Android" / "Sdk")
        candidates.append(Path.home() / "AppData" / "Local" / "Android" / "Sdk")
    elif sys.platform == "darwin":
        candidates.append(Path.home() / "Library" / "Android" / "sdk")
    else:
        candidates.append(Path.home() / "Android" / "Sdk")
    for p in candidates:
        if p.is_dir() and ((p / "platforms").is_dir() or (p / "platform-tools").is_dir() or (p / "cmdline-tools").is_dir()):
            return p
    return None


def _adoptium_jdk17_url() -> tuple[str, str]:
    mach = (platform.machine() or "").lower()
    arch = "aarch64" if mach in ("arm64", "aarch64") else "x64"
    if sys.platform.startswith("win"):
        os_id, ext = "windows", "zip"
    elif sys.platform == "darwin":
        os_id, ext = "mac", "tar.gz"
    else:
        os_id, ext = "linux", "tar.gz"
    url = f"https://api.adoptium.net/v3/binary/latest/17/ga/{os_id}/{arch}/jdk/hotspot/normal/eclipse?project=jdk"
    return url, ext


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            target = (root / member.filename).resolve()
            if target != root and not str(target).startswith(str(root) + os.sep):
                raise RuntimeError(f"Blocked unsafe zip path: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (root / member.name).resolve()
            if target != root and not str(target).startswith(str(root) + os.sep):
                raise RuntimeError(f"Blocked unsafe tar path: {member.name}")
        tf.extractall(root)


def _ensure_exec_bins(root: Path) -> None:
    if os.name == "nt" or not root.exists():
        return
    for p in root.rglob("*"):
        if p.is_file() and p.parent.name == "bin":
            try:
                p.chmod(p.stat().st_mode | 0o755)
            except OSError:
                pass


def _cfg_enabled_modules() -> set[str]:
    cfg = config.load()
    raw = cfg.get("installed_modules")
    if isinstance(raw, list) and raw:
        return {str(x).strip().lower() for x in raw}
    return {"core", "llm"}


def _mark_module_enabled(module_id: str) -> None:
    cfg = config.load()
    mods = _cfg_enabled_modules()
    mods.add(module_id)
    cfg["installed_modules"] = sorted(mods)
    config.save(cfg)


def is_installed(module_id: str) -> bool:
    mid = str(module_id or "").strip().lower()
    if mid == "core":
        return True
    if mid == "llm":
        try:
            from . import engine
            return engine.current() is not None
        except Exception:  # noqa: BLE001
            return False
    if mid == "comfyui":
        try:
            from . import comfy
            return bool(comfy.installed())
        except Exception:  # noqa: BLE001
            return False
    if mid == "desktop_app":
        return importlib.util.find_spec("webview") is not None
    if mid == "android_apk":
        return find_gradle() is not None and find_jdk_home() is not None
    return False


def list_modules() -> list[dict[str, Any]]:
    """Return all modules with install state, space estimate, and available disk space."""
    try:
        free_gb = round(shutil.disk_usage(config.data_dir()).free / (1 << 30), 1)
    except OSError:
        free_gb = None
    out = []
    for mid, meta in MODULES.items():
        out.append({
            **meta,
            "requires_consent": bool(meta.get("requires_consent", False)),
            "installed": is_installed(mid),
            "free_gb": free_gb,
        })
    return out


def install_status() -> dict[str, Any]:
    with _LOCK:
        return dict(_INSTALL_STATE)


def _fmt_mb(n: int) -> str:
    n = max(0, int(n or 0))
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.0f} KB"
    return f"{n} B"


def _install_module_sync(module_id: str, on_progress, *, consent: bool = False, force: bool = False) -> None:
    mid = module_id.lower()
    meta = MODULES.get(mid)
    if meta and meta.get("requires_consent") and not consent:
        raise ValueError(f"Installing '{mid}' requires explicit user consent (pass consent=True)")

    if mid == "core":
        on_progress(100, "Core is already installed")
        return
    if mid == "llm":
        on_progress(10, "Downloading latest llama.cpp build...")
        from . import engine
        engine.install(progress=lambda d, t=None: on_progress(
            min(95, max(10, int(d * 100 / t))) if t else 50,
            "Downloading llama.cpp...",
        ))
        _mark_module_enabled("llm")
        on_progress(100, "Local LLM inference ready")
        return
    if mid == "desktop_app":
        on_progress(15, "Installing pywebview into MiniLlama environment...")
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "pywebview"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout or "pip install pywebview failed").strip()[:300])
        _mark_module_enabled("desktop_app")
        on_progress(100, "Native Desktop App installed")
        return
    if mid == "comfyui":
        from . import comfy
        if comfy.installed():
            _mark_module_enabled("comfyui")
            on_progress(100, "ComfyUI is already installed")
            return
        on_progress(10, "Installing ComfyUI into MiniLlama engines directory...")
        dest = config.data_dir() / "engines" / "ComfyUI"
        git = shutil.which("git")
        if not git:
            raise RuntimeError("git is required to install ComfyUI automatically (or extract ComfyUI_windows_portable into engines/)")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            r = subprocess.run(
                [git, "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(dest)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
            )
            if r.returncode != 0:
                raise RuntimeError((r.stderr or r.stdout or "git clone ComfyUI failed").strip()[:300])
        on_progress(45, "Creating ComfyUI virtual environment...")
        venv_dir = dest / "venv"
        if not venv_dir.exists():
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True, timeout=180)
        vpy = venv_dir / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")
        on_progress(65, "Installing ComfyUI Python requirements...")
        r2 = subprocess.run(
            [str(vpy), "-s", "-m", "pip", "install", "-r", str(dest / "requirements.txt")],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200,
        )
        if r2.returncode != 0:
            raise RuntimeError((r2.stderr or r2.stdout or "ComfyUI requirements install failed").strip()[:300])
        _mark_module_enabled("comfyui")
        on_progress(100, "ComfyUI installed")
        return
    if mid == "android_apk":
        tools_dir = android_tools_dir()
        tools_dir.mkdir(parents=True, exist_ok=True)
        if force:
            on_progress(3, f"Removing previous portable Gradle / JDK 17...")
            shutil.rmtree(tools_dir / f"gradle-{GRADLE_VERSION}", ignore_errors=True)
            shutil.rmtree(tools_dir / "jdk-17", ignore_errors=True)

        if force or find_gradle() is None:
            on_progress(5, f"Downloading portable Gradle {GRADLE_VERSION}...")
            net.allow("services.gradle.org")
            net.allow("downloads.gradle.org")
            net.allow("*.gradle.org")
            net.allow("downloads.gradle-dn.com")
            gradle_zip = tools_dir / f"gradle-{GRADLE_VERSION}-bin.zip"
            gradle_part = tools_dir / f"gradle-{GRADLE_VERSION}-bin.zip.part"
            g_last = [0.0, -1]

            def _g_prog(done: int, total: Optional[int] = None) -> None:
                d_i = max(0, int(done or 0))
                t_i = max(0, int(total or 0))
                pct = min(42, max(5, 5 + int(d_i * 37 / t_i))) if t_i else 20
                now = time.monotonic()
                if now - g_last[0] < 0.15 and pct == g_last[1] and (not t_i or d_i < t_i):
                    return
                g_last[0], g_last[1] = now, pct
                size_txt = f"{_fmt_mb(d_i)} / {_fmt_mb(t_i)}" if t_i else _fmt_mb(d_i)
                on_progress(pct, f"Downloading Gradle {GRADLE_VERSION} ({size_txt})...")

            net.download(GRADLE_ZIP_URL, gradle_part, resume=True, progress=_g_prog)
            os.replace(gradle_part, gradle_zip)
            on_progress(44, f"Extracting Gradle {GRADLE_VERSION}...")
            _safe_extract_zip(gradle_zip, tools_dir)
            gradle_zip.unlink(missing_ok=True)
            _ensure_exec_bins(tools_dir / f"gradle-{GRADLE_VERSION}")

        if force or find_jdk_home() is None:
            jdk_url, ext = _adoptium_jdk17_url()
            on_progress(50, "Downloading portable Temurin JDK 17...")
            net.allow("api.adoptium.net")
            net.allow("*.github.com")
            net.allow("*.githubusercontent.com")
            net.allow("objects.githubusercontent.com")
            jdk_archive = tools_dir / f"jdk-17.{ext}"
            jdk_part = tools_dir / f"jdk-17.{ext}.part"
            j_last = [0.0, -1]

            def _j_prog(done: int, total: Optional[int] = None) -> None:
                d_i = max(0, int(done or 0))
                t_i = max(0, int(total or 0))
                pct = min(88, max(50, 50 + int(d_i * 38 / t_i))) if t_i else 68
                now = time.monotonic()
                if now - j_last[0] < 0.15 and pct == j_last[1] and (not t_i or d_i < t_i):
                    return
                j_last[0], j_last[1] = now, pct
                size_txt = f"{_fmt_mb(d_i)} / {_fmt_mb(t_i)}" if t_i else _fmt_mb(d_i)
                on_progress(pct, f"Downloading Temurin JDK 17 ({size_txt})...")

            net.download(jdk_url, jdk_part, resume=True, progress=_j_prog)
            os.replace(jdk_part, jdk_archive)
            on_progress(92, "Extracting Temurin JDK 17...")
            jdk_dest = tools_dir / "jdk-17"
            if ext == "zip":
                _safe_extract_zip(jdk_archive, jdk_dest)
            else:
                _safe_extract_tar(jdk_archive, jdk_dest)
            jdk_archive.unlink(missing_ok=True)
            _ensure_exec_bins(jdk_dest)

        if not (find_gradle() and find_jdk_home()):
            raise RuntimeError("Gradle or JDK 17 binary was not found after extraction")

        _mark_module_enabled("android_apk")
        on_progress(100, "Android APK Builder (Gradle + JDK 17) installed")
        return
    raise ValueError(f"Unknown module '{module_id}'")


def start_install(module_id: str, *, consent: bool = False, force: bool = False) -> dict[str, Any]:
    global _THREAD
    mid = str(module_id or "").strip().lower()
    if mid not in MODULES:
        raise ValueError(f"Unknown module '{module_id}'. Valid: {', '.join(MODULES)}")
    if MODULES[mid].get("requires_consent") and not consent:
        raise ValueError(f"Installing '{mid}' requires explicit user consent (pass consent=True)")
    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return dict(_INSTALL_STATE)
        _INSTALL_STATE.update(state="running", module=mid, progress=5, message=f"{'Redownloading' if force else 'Installing'} {MODULES[mid]['name']}...", error=None)

        def _on_prog(pct: int, msg: str) -> None:
            with _LOCK:
                _INSTALL_STATE.update(progress=max(0, min(100, int(pct))), message=str(msg))

        def _worker() -> None:
            try:
                _install_module_sync(mid, _on_prog, consent=consent, force=force)
                with _LOCK:
                    _INSTALL_STATE.update(state="done", progress=100, error=None)
            except Exception as exc:  # noqa: BLE001
                _LOG.exception("Module install failed for %s", mid)
                with _LOCK:
                    _INSTALL_STATE.update(state="error", progress=0, message=f"Install failed: {exc}", error=str(exc))

        _THREAD = threading.Thread(target=_worker, name=f"minillama-mod-{mid}", daemon=True)
        _THREAD.start()
        return dict(_INSTALL_STATE)


def _parse_gradle_progress(line: str, tasks_done: int, current_pct: int) -> tuple[int, int, Optional[str], Optional[str]]:
    """Map streamed Gradle stdout lines onto (progress_pct, tasks_done, task_name, message)."""
    s = str(line or "").strip()
    if not s:
        return current_pct, tasks_done, None, None
    if s.startswith("> Task "):
        task = s[7:].strip().split()[0]
        short = task.rsplit(":", 1)[-1]
        next_done = tasks_done + 1
        pct = max(current_pct, 15 + min(79, int(next_done * 79 / 34)))
        milestones = {
            "compileDebugKotlin": 68,
            "compileReleaseKotlin": 68,
            "dexBuilderDebug": 80,
            "dexBuilderRelease": 80,
            "mergeProjectDexDebug": 86,
            "mergeDexRelease": 86,
            "packageDebug": 90,
            "packageRelease": 90,
            "assembleDebug": 96,
            "assembleRelease": 96,
        }
        if short in milestones:
            pct = max(pct, milestones[short])
        return min(98, pct), next_done, short, f"Building APK ({min(next_done, 34)}/34): {short}"
    low = s.lower()
    if "preparing \"install" in low or "installing android sdk" in low or "downloading " in low:
        pct = max(current_pct, 12)
        return min(25, pct + 2), tasks_done, None, s[:120]
    if s.startswith("BUILD SUCCESSFUL"):
        return 99, tasks_done, "done", "Finalizing MiniLlama.apk..."
    return current_pct, tasks_done, None, None


def apk_build_status() -> dict[str, Any]:
    """Return local Android APK build state plus Gradle/JDK/Android SDK readiness."""
    apk = android_apk_path()
    apk_ready = apk.is_file()
    apk_size_mb = round(apk.stat().st_size / (1 << 20), 2) if apk_ready else None
    gradle_bin = find_gradle()
    jdk_home = find_jdk_home()
    sdk_dir = find_android_sdk()
    with _APK_LOCK:
        st = dict(_APK_STATE)
        st["logs"] = list(_APK_STATE.get("logs") or [])
    ver_info = apk_version_info()
    st.update({
        "apk_ready": apk_ready,
        "apk_path": str(apk) if apk_ready else st.get("apk_path"),
        "apk_size_mb": apk_size_mb,
        "version_code": ver_info["version_code"],
        "version_name": ver_info["version_name"],
        "sha256": ver_info["sha256"],
        "signed_release": ver_info["signed_release"],
        "gradle_ready": gradle_bin is not None,
        "jdk_ready": jdk_home is not None,
        "sdk_found": sdk_dir is not None,
        "installed": gradle_bin is not None and jdk_home is not None,
        "download_url": "/api/android/minillama.apk",
        "log_path": str(config.logs_dir() / "apk-build.log"),
    })
    return st


def start_apk_build(*, clean: bool = False) -> dict[str, Any]:
    """Build signed mobile/android release APK in a background thread using consented Gradle + JDK."""
    global _APK_THREAD
    gradle_bin = find_gradle()
    jdk_home = find_jdk_home()
    if not gradle_bin or not jdk_home:
        raise RuntimeError("Install the Android APK Builder module first (with consent)")
    sdk_dir = find_android_sdk()
    if not sdk_dir:
        raise RuntimeError("Android SDK not found. Set ANDROID_HOME or install Android Studio SDK.")
    proj = android_project_dir()
    if not proj.is_dir():
        raise FileNotFoundError(f"Android project directory missing: {proj}")

    local_props = proj / "local.properties"
    if not local_props.exists():
        escaped_sdk = str(sdk_dir).replace("\\", "\\\\").replace(":", "\\:")
        local_props.write_text(f"sdk.dir={escaped_sdk}\n", encoding="utf-8")

    with _APK_LOCK:
        if _APK_THREAD is not None and _APK_THREAD.is_alive():
            return apk_build_status()
        version_code, version_name = _next_apk_version()
        _APK_STATE.update(
            state="running",
            progress=5,
            message="Starting clean Gradle release build of MiniLlama.apk..." if clean else "Starting signed release build of MiniLlama.apk...",
            task=None,
            logs=[],
            error=None,
        )

        def _worker() -> None:
            log_file = config.logs_dir() / "apk-build.log"
            try:
                log_file.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            try:
                ks = ensure_android_keystore(jdk_home)
                env = dict(os.environ)
                env["JAVA_HOME"] = str(jdk_home)
                env["ANDROID_HOME"] = str(sdk_dir)
                env["ANDROID_SDK_ROOT"] = str(sdk_dir)
                env["PATH"] = f"{jdk_home / 'bin'}{os.pathsep}{gradle_bin.parent}{os.pathsep}{env.get('PATH', '')}"
                with _APK_LOCK:
                    _APK_STATE.update(progress=10, message=f"Configuring release build v{version_name} (code {version_code})...")
                cmd = [str(gradle_bin)]
                if clean:
                    cmd.append("clean")
                cmd += [
                    "assembleRelease",
                    f"-PminillamaVersionCode={version_code}",
                    f"-PminillamaVersionName={version_name}",
                ]
                if ks:
                    cmd += [
                        f"-PminillamaStoreFile={ks['store_file']}",
                        f"-PminillamaStorePassword={ks['store_password']}",
                        f"-PminillamaKeyAlias={ks['key_alias']}",
                        f"-PminillamaKeyPassword={ks['key_password']}",
                    ]
                cmd += ["--no-daemon", "--console=plain"]
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(proj),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                tasks_done = 0
                cur_pct = 10
                tail: list[str] = []
                with open(log_file, "w", encoding="utf-8", errors="replace") as lf:
                    if proc.stdout is not None:
                        for raw_line in proc.stdout:
                            lf.write(raw_line)
                            lf.flush()
                            cleaned = raw_line.rstrip("\r\n")
                            if not cleaned.strip():
                                continue
                            tail.append(cleaned)
                            if len(tail) > 40:
                                tail = tail[-40:]
                            nxt_pct, tasks_done, task_name, msg = _parse_gradle_progress(cleaned, tasks_done, cur_pct)
                            cur_pct = nxt_pct
                            with _APK_LOCK:
                                _APK_STATE["logs"] = list(tail)
                                _APK_STATE["progress"] = cur_pct
                                if task_name:
                                    _APK_STATE["task"] = task_name
                                if msg:
                                    _APK_STATE["message"] = msg
                rc = proc.wait(timeout=900)
                if rc != 0:
                    err_tail = "\n".join(tail[-8:]) if tail else f"Gradle exited with code {rc}"
                    raise RuntimeError(err_tail[-400:])
                apk = android_release_apk_path()
                if not apk.is_file():
                    apk = android_apk_path()
                if not apk.is_file():
                    raise RuntimeError(f"Gradle completed but APK was not found at {apk}")
                sha = _sha256_file_cached(apk)
                try:
                    apk_meta_path(apk).write_text(
                        json.dumps({
                            "version_code": version_code,
                            "version_name": version_name,
                            "sha256": sha,
                            "signed_release": bool(ks),
                            "built_at": time.time(),
                        }, indent=2),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                with _APK_LOCK:
                    _APK_STATE.update(
                        state="done",
                        progress=100,
                        message=f"MiniLlama.apk v{version_name} (code {version_code}) built & signed!",
                        task="done",
                        apk_path=str(apk),
                        error=None,
                    )
            except Exception as exc:  # noqa: BLE001
                _LOG.exception("Android APK build failed")
                with _APK_LOCK:
                    _APK_STATE.update(
                        state="error",
                        progress=0,
                        message=f"APK build failed: {exc}",
                        error=str(exc),
                    )

        _APK_THREAD = threading.Thread(target=_worker, name="minillama-apk-build", daemon=True)
        _APK_THREAD.start()
    return apk_build_status()
