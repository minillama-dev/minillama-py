"""Download, install, and locate llama.cpp builds for any OS and GPU backend.

Supported targets (llama.cpp release asset naming):
    windows: win-cuda-<ver>-x64 (+ cudart zip), win-vulkan, win-rocm, win-sycl, win-cpu  (x64/arm64)
    linux:   ubuntu-cuda-<ver>-x64 (+ cudart tar), ubuntu-vulkan, ubuntu-rocm, ubuntu-sycl, ubuntu (CPU)
    macos:   macos-arm64 / macos-x64 (Metal is built in)

The backend comes from config "backend" ("auto" = hw.best_backend()). If a release
lacks that backend the next best is used (cuda/rocm/sycl -> vulkan -> cpu).
Do not use /releases/latest (that tag is v1.0.0 with no binaries); query
/releases?per_page=10 and take the newest b<NNNN> tag that has a matching asset.
CUDA builds pick the highest CUDA version the NVIDIA driver supports.
Only the newest two verified builds are retained. Older MiniLlama-managed build
folders are pruned after a successful install and during daemon startup.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from minillama import config, hw, net

RELEASES_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
TAG_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
MIN_BUILD = 12600
# Used only when the driver's CUDA version cannot be read (nvidia-smi missing).
MAX_SUPPORTED_CUDA = (13, 5)
SERVER_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
SERVER_NAMES = ("llama-server.exe", "llama-server")
BACKENDS = ("cuda", "rocm", "vulkan", "sycl", "metal", "cpu")
_FALLBACKS = {
    "cuda": ["cuda", "vulkan", "cpu"],
    "rocm": ["rocm", "vulkan", "cpu"],
    "sycl": ["sycl", "vulkan", "cpu"],
    "vulkan": ["vulkan", "cpu"],
    "metal": ["metal"],
    "cpu": ["cpu"],
}
_OS_TOKEN = {"windows": "win", "linux": "ubuntu", "macos": "macos"}
GITHUB_HEADERS = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "MiniLlama",
}

_TAG_RE = re.compile(r"^b(\d+)$", re.I)
_DIR_TAG_RE = re.compile(r"^b(\d+)(?:-[a-z0-9._-]+)?$", re.I)
_CUDA_VER_RE = re.compile(r"cuda-([0-9]+(?:\.[0-9]+)*)", re.I)
_ASSET_RE = re.compile(
    r"^llama-b\d+-bin-(?P<os>win|ubuntu|macos)-(?:(?P<var>[a-z0-9.\-]+?)-)?"
    r"(?P<arch>x64|arm64)\.(?P<ext>zip|tar\.gz)$",
    re.I,
)


class EngineError(RuntimeError):
    """Raised when a llama.cpp build cannot be found, downloaded, or verified."""


def _build_num(tag: str) -> int:
    match = _TAG_RE.match(tag.strip())
    return int(match.group(1)) if match else -1


def _version_tuple(ver: str) -> tuple[int, ...]:
    parts = []
    for piece in ver.split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    return tuple(parts) if parts else (0,)


def target() -> tuple[str, str, str]:
    """(os, arch, backend) this machine should download, e.g. ('windows', 'x64', 'cuda')."""
    wanted = str(config.get("backend", "auto") or "auto").lower()
    backend = wanted if wanted in BACKENDS else hw.best_backend()
    return hw.os_name(), hw.arch(), backend


def _cuda_limit() -> tuple[int, ...]:
    return hw.cuda_max_version() or MAX_SUPPORTED_CUDA


def _variant_backend(var: str | None, os_tok: str) -> str | None:
    v = (var or "").lower()
    if not v:
        return "metal" if os_tok == "macos" else "cpu"
    if v.startswith("cuda-"):
        return "cuda"
    if v.startswith("rocm"):
        return "rocm"
    if v in ("vulkan", "cpu"):
        return v
    if v in ("sycl", "sycl-fp32"):
        return "sycl"
    return None  # openvino, opencl-adreno, snapdragon, sycl-fp16, distro tags, ...


def parse_asset(name: str) -> dict[str, Any] | None:
    """Parse a llama.cpp binary asset name. cudart and UI archives return None."""
    m = _ASSET_RE.match(name or "")
    if not m:
        return None
    os_tok = m.group("os").lower()
    backend = _variant_backend(m.group("var"), os_tok)
    if backend is None:
        return None
    cuda = None
    if backend == "cuda":
        cm = _CUDA_VER_RE.search(name)
        cuda = cm.group(1) if cm else None
    return {"os": os_tok, "arch": m.group("arch").lower(), "backend": backend,
            "cuda": cuda, "ext": m.group("ext").lower()}


def _cuda_ver_from_bin_name(name: str) -> str | None:
    """Kept for compatibility: CUDA version of a Windows x64 CUDA zip, else None."""
    info = parse_asset(name)
    if not info or info["backend"] != "cuda" or info["os"] != "win" or info["arch"] != "x64":
        return None
    return info["cuda"]


def _pick_asset(release: dict[str, Any], os_name: str, arch: str, backend: str) -> dict[str, Any] | None:
    os_tok = _OS_TOKEN.get(os_name, os_name)
    candidates: list[dict[str, Any]] = []
    for asset in release.get("assets") or []:
        name = asset.get("name") or ""
        url = asset.get("browser_download_url")
        info = parse_asset(name)
        if not url or not info:
            continue
        if info["os"] != os_tok or info["arch"] != arch or info["backend"] != backend:
            continue
        candidates.append({"name": name, "url": url, **info})
    if not candidates:
        return None
    if backend != "cuda":
        return candidates[0]

    def key(item: dict[str, Any]) -> tuple[int, ...]:
        return _version_tuple(item["cuda"] or "0")

    limit = _cuda_limit()
    supported = [c for c in candidates if key(c) <= tuple(limit)]
    return max(supported or candidates, key=key)


def _pick_cuda_asset(release: dict[str, Any]) -> dict[str, Any] | None:
    """Kept for compatibility: the Windows x64 CUDA asset of a release."""
    return _pick_asset(release, "windows", "x64", "cuda")


def _pick_cudart_asset(release: dict[str, Any], cuda: str | None, os_name: str = "windows",
                       arch: str = "x64") -> dict[str, Any] | None:
    if not cuda:
        return None
    os_tok = _OS_TOKEN.get(os_name, os_name)
    for asset in release.get("assets") or []:
        name = (asset.get("name") or "").lower()
        url = asset.get("browser_download_url")
        if not url or not name.startswith("cudart"):
            continue
        if f"bin-{os_tok}-cuda-{cuda}-{arch}." not in name:
            continue
        return {"name": asset.get("name"), "url": url, "cuda": cuda}
    return None


def _json_get(url: str) -> Any:
    resp = net.get(url, headers=GITHUB_HEADERS)
    resp.raise_for_status()
    return resp.json()


def _list_releases() -> list[dict[str, Any]]:
    data = _json_get(RELEASES_URL)
    if not isinstance(data, list):
        raise EngineError("unexpected GitHub releases response")
    return data


def _release_for_tag(tag: str) -> dict[str, Any]:
    for release in _list_releases():
        if (release.get("tag_name") or "") == tag:
            return release
    data = _json_get(TAG_URL.format(tag=tag))
    if not isinstance(data, dict) or not data.get("tag_name"):
        raise EngineError(f"llama.cpp release {tag} not found")
    return data


def _latest_for(os_name: str, arch: str, backend: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Newest release with an asset for this target, walking the backend fallback chain."""
    releases = [r for r in _list_releases() if not r.get("draft") and _build_num(r.get("tag_name") or "") >= 0]
    releases.sort(key=lambda r: _build_num(r.get("tag_name") or ""), reverse=True)
    for be in _FALLBACKS.get(backend, [backend, "cpu"]):
        for release in releases:
            asset = _pick_asset(release, os_name, arch, be)
            if asset:
                return release["tag_name"], release, asset
    raise EngineError(f"no llama.cpp release has a build for {os_name}-{arch} ({backend})")


def _latest() -> tuple[str, dict[str, Any], dict[str, Any]]:
    return _latest_for(*target())


def _latest_win_cuda() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Kept for compatibility."""
    return _latest_for("windows", "x64", "cuda")


def _asset_for_release(release: dict[str, Any]) -> dict[str, Any] | None:
    os_name, arch, backend = target()
    for be in _FALLBACKS.get(backend, [backend, "cpu"]):
        asset = _pick_asset(release, os_name, arch, be)
        if asset:
            return asset
    return None


def _server_exe(build_dir: Path) -> Path | None:
    """llama-server inside *build_dir* (top level or up to two folders down)."""
    if not build_dir.is_dir():
        return None
    names = (SERVER_NAME,) + tuple(n for n in SERVER_NAMES if n != SERVER_NAME)
    for depth in range(3):
        pattern = "/".join(["*"] * depth)
        for name in names:
            for cand in sorted(build_dir.glob(f"{pattern}/{name}" if pattern else name)):
                if cand.is_file() and (os.name == "nt") == name.endswith(".exe"):
                    return cand
    return None


def _build_dir(tag: str) -> Path:
    return config.engine_dir() / tag


def _parse_dir_build_tag(dirname: str) -> tuple[int, str] | None:
    m = _DIR_TAG_RE.match((dirname or "").strip())
    if not m:
        return None
    num = int(m.group(1))
    return num, f"b{num}"


def _engine_search_roots() -> list[Path]:
    roots = [config.engine_dir(), config.data_dir() / "engines" / "llama.cpp"]
    seen: set[str] = set()
    out: list[Path] = []
    for r in roots:
        key = str(r).lower() if os.name == "nt" else str(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _find_existing_server(tag: str) -> Path | None:
    exe = _server_exe(_build_dir(tag))
    if exe is not None:
        return exe
    want_num = _build_num(tag)
    if want_num < 0:
        return None
    for root in _engine_search_roots():
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            parsed = _parse_dir_build_tag(entry.name)
            if parsed and parsed[0] == want_num:
                cand = _server_exe(entry)
                if cand is not None:
                    return cand
    return None


def installed_versions() -> list[str]:
    """Return installed build tags (e.g. 'b12633'), newest first.

    A directory counts as installed only if it contains llama-server.
    Scans both <data>/engine/bNNNN and <data>/engines/llama.cpp/bNNNN[-backend].
    """
    found: dict[int, str] = {}
    for root in _engine_search_roots():
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            parsed = _parse_dir_build_tag(entry.name)
            if parsed is None:
                continue
            num, norm_tag = parsed
            if num in found:
                continue
            if _server_exe(entry) is None:
                continue
            found[num] = norm_tag
    return [found[num] for num in sorted(found.keys(), reverse=True)]


def prune_versions(keep: int = 2) -> dict[str, list[str]]:
    """Keep only the newest *keep* valid builds and remove older build folders.

    This only touches direct child directories named like llama.cpp build tags
    (bNNNNN) inside MiniLlama's configured engine directory. Unrelated files and
    directories are left alone. Locked folders are reported and retried next run.
    """
    keep = max(1, int(keep))
    root = config.engine_dir()
    if not root.is_dir():
        return {"kept": [], "removed": [], "failed": []}
    versions = installed_versions()
    retained = versions[:keep]
    retained_set = set(retained)
    removed: list[str] = []
    failed: list[str] = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if not entry.is_dir() or _build_num(entry.name) < 0 or entry.name in retained_set:
            continue
        try:
            shutil.rmtree(entry)
            removed.append(entry.name)
        except OSError:
            failed.append(entry.name)
    return {"kept": retained, "removed": removed, "failed": failed}


def current() -> str | None:
    """Tag of the newest installed build (e.g. 'b12633'), or None if none."""
    versions = installed_versions()
    return versions[0] if versions else None


def server_exe() -> Path:
    """Path to llama-server of the newest installed build.

    Raises FileNotFoundError if no build is installed.
    """
    tag = current()
    if not tag:
        raise FileNotFoundError(
            f"no llama.cpp build installed in {config.engine_dir()}"
        )
    exe = _find_existing_server(tag)
    if exe is None:
        raise FileNotFoundError(
            f"{SERVER_NAME} missing in {config.engine_dir() / tag}"
        )
    return exe


def latest_build() -> str:
    """Newest tag on GitHub that has a build for this machine. Does not install."""
    tag, _release, _asset = _latest()
    return tag


def check_update() -> dict[str, Any]:
    """Look up the newest build for this machine without installing anything.

    Returns a dict with keys: current, latest, tag, available,
    update_available, cuda_version, asset_name, backend, os, arch.
    """
    current_tag = current()
    latest_tag, _release, asset = _latest()
    update_available = current_tag is None or _build_num(latest_tag) > _build_num(current_tag)
    return {
        "current": current_tag,
        "latest": latest_tag,
        "tag": latest_tag,
        "available": update_available,
        "update_available": update_available,
        "cuda_version": asset.get("cuda"),
        "asset_name": asset["name"],
        "backend": asset.get("backend"),
        "os": hw.os_name(),
        "arch": hw.arch(),
    }


def _safe_extract(archive: Path, dest: Path) -> None:
    """Extract a .zip or .tar.gz into *dest*, dropping a single top folder.

    Refuses paths (and symlink targets) that would land outside *dest*.
    Unix permission bits are kept so binaries stay executable.
    """
    if str(archive).lower().endswith((".tar.gz", ".tgz")):
        _safe_extract_tar(archive, dest)
    else:
        _safe_extract_zip(archive, dest)


def _inside(dest_resolved: Path, path: Path) -> bool:
    try:
        return os.path.commonpath([str(dest_resolved), str(path.resolve())]) == str(dest_resolved)
    except ValueError:  # different drives on Windows
        return False


def _safe_extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        bad = [n for n in names if _has_dotdot(n)]
        if bad:
            raise EngineError(f"unsafe path in zip: {bad[0]}")
        top = _common_root(names)
        for info in zf.infolist():
            rel = info.filename.replace("\\", "/")
            if rel.endswith("/"):
                continue
            if top and rel.startswith(top):
                rel = rel[len(top) :]
            rel = rel.lstrip("/")
            if not rel:
                continue
            out = dest / rel
            if not _inside(dest_resolved, out):
                raise EngineError(f"unsafe path in zip: {info.filename}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            mode = (info.external_attr >> 16) & 0o777
            if mode and os.name != "nt":
                os.chmod(out, mode | stat.S_IRUSR | stat.S_IWUSR)


def _safe_extract_tar(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    links: list[tuple[Path, str]] = []
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        bad = [m.name for m in members if _has_dotdot(m.name)]
        if bad:
            raise EngineError(f"unsafe path in tar: {bad[0]}")
        top = _common_root([m.name for m in members if not m.isdir()])
        for m in members:
            rel = m.name.replace("\\", "/")
            if top and rel.startswith(top):
                rel = rel[len(top) :]
            rel = rel.lstrip("/")
            if not rel or m.isdir():
                continue
            out = dest / rel
            if not _inside(dest_resolved, out):
                raise EngineError(f"unsafe path in tar: {m.name}")
            out.parent.mkdir(parents=True, exist_ok=True)
            if m.issym() or m.islnk():
                target_rel = m.linkname
                if m.islnk() and top and target_rel.startswith(top):
                    target_rel = target_rel[len(top):]
                links.append((out, target_rel if m.islnk() else m.linkname))
                if not _inside(dest_resolved, (dest / target_rel) if m.islnk() else (out.parent / m.linkname)):
                    raise EngineError(f"unsafe link in tar: {m.name} -> {m.linkname}")
                continue
            if not m.isfile():
                continue  # devices, fifos
            src = tf.extractfile(m)
            if src is None:
                continue
            with src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if os.name != "nt":
                os.chmod(out, (m.mode & 0o777) | stat.S_IRUSR | stat.S_IWUSR)
    # Links last, so their targets exist. Fall back to a copy where symlinks are not allowed.
    for out, link in links:
        target_path = (out.parent / link) if not os.path.isabs(link) else Path(link)
        if out.exists() or out.is_symlink():
            out.unlink()
        try:
            os.symlink(link, out)
        except (OSError, NotImplementedError):
            real = target_path if target_path.exists() else dest / link
            if real.is_file():
                shutil.copy2(real, out)


def _has_dotdot(name: str) -> bool:
    return ".." in name.replace("\\", "/").split("/")


def _common_root(names: list[str]) -> str:
    tops = set()
    for name in names:
        name = name.replace("\\", "/").lstrip("/")
        if not name:
            continue
        parts = name.split("/")
        if len(parts) > 1:
            tops.add(parts[0] + "/")
        else:
            return ""
    if len(tops) == 1:
        return next(iter(tops))
    return ""


def _verify_server(exe: Path) -> None:
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    result = subprocess.run(
        [str(exe), "--version"],
        capture_output=True,
        text=True,
        timeout=30,
        creationflags=flags,
    )
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        raise EngineError(f"{exe} --version failed (exit {result.returncode}): {err}")


def _normalize_tag(tag: str) -> str:
    tag = tag.strip()
    if tag.isdigit():
        return f"b{tag}"
    return tag


def install(tag: str | None = None, progress=None, **kwargs) -> Path:
    """Install *tag* (or the newest build for this machine if *tag* is None).

    If the requested newest/previous build is already present, it is reused.
    On every successful return, only the newest two verified build folders are
    retained. The newly downloaded build is kept only after `llama-server
    --version` succeeds; otherwise the previous build stays in place.
    *progress* is forwarded to net.download as progress(done, total).
    """
    if tag:
        tag = _normalize_tag(tag)
        existing = _find_existing_server(tag)
        if existing is not None:
            allowed = installed_versions()[:2]
            if tag not in allowed:
                raise EngineError(f"{tag} is older than MiniLlama's two retained llama.cpp builds")
            prune_versions(keep=2)
            return existing
        release = _release_for_tag(tag)
        asset = _asset_for_release(release)
        if asset is None:
            os_name, arch, backend = target()
            raise EngineError(f"{tag} has no build for {os_name}-{arch} ({backend})")
    else:
        tag, release, asset = _latest()
        existing = _find_existing_server(tag)
        if existing is not None:
            prune_versions(keep=2)
            return existing

    cudart = _pick_cudart_asset(release, asset.get("cuda"), hw.os_name(), asset.get("arch", "x64"))
    dest = _build_dir(tag)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.with_name(f"{dest.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        with tempfile.TemporaryDirectory(prefix="minillama-engine-", dir=str(dest.parent)) as tmp:
            tmp_path = Path(tmp)
            bin_zip = net.download(asset["url"], tmp_path / asset["name"], progress=progress)
            _safe_extract(bin_zip, staging)
            if cudart is not None:
                crt_zip = net.download(cudart["url"], tmp_path / cudart["name"], progress=progress)
                _safe_extract(crt_zip, staging)

        exe = _server_exe(staging)
        if exe is None:
            raise EngineError(
                f"{asset['name']} did not contain {SERVER_NAME}"
            )
        if os.name != "nt":
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        _verify_server(exe)
        if dest.exists():
            # Incomplete leftover of this same tag, not a kept previous build.
            shutil.rmtree(dest)
        staging.rename(dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    installed = _server_exe(dest)
    if installed is None:
        raise EngineError(f"install of {tag} did not produce {SERVER_NAME}")
    # The new executable has passed --version. Now that it is verified, keep
    # exactly the newest and previous build; never prune before verification.
    prune_versions(keep=2)
    return installed
