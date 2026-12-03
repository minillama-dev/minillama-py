"""Opt-in LAN / phone link for MiniLlama's own dashboard and API.

Engines stay bound to 127.0.0.1. This module never logs the access token.
"""
from __future__ import annotations

import hmac
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, time as dt_time, timedelta
from http.cookies import SimpleCookie
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from . import config


def _public_port() -> int:
    from . import server as server_mod
    return int(server_mod.public_port())


COOKIE_NAME = "minillama_lan"
FIREWALL_RULE = "MiniLlama LAN dashboard"
TOKEN_BYTES = 32

ROTATION_DAILY = "daily"
ROTATION_MANUAL = "manual"
VALID_ROTATIONS = (ROTATION_DAILY, ROTATION_MANUAL)
TOKEN_TTL_SECONDS = 24 * 60 * 60

PAIRING_TTL_SECONDS = 10 * 60
PAIRING_MAX_FAILURES = 10
PAIRING_WINDOW_SECONDS = 60

_TOKEN_LOCK = threading.RLock()
_PAIRING_LOCK = threading.Lock()
_PAIRING_STATE: dict[str, Any] = {"code": None, "expires_at": 0.0}
_PAIRING_FAILURES: list[float] = []


def is_loopback_ip(ip: str) -> bool:
    """True if *ip* is a loopback address (IPv4 or IPv6, including IPv4-mapped)."""
    text = (ip or "").strip().lower()
    if text.startswith("::ffff:"):
        text = text[7:]
    if text in ("127.0.0.1", "localhost", "::1", "[::1]", ""):
        return True
    if text.startswith("127."):
        return True
    try:
        packed = socket.inet_pton(socket.AF_INET6, text) if ":" in text else None
        if packed is not None:
            # ::1 and IPv4-mapped 127/8
            if packed == socket.inet_pton(socket.AF_INET6, "::1"):
                return True
            if packed[:12] == b"\x00" * 10 + b"\xff\xff" and packed[12] == 127:
                return True
    except OSError:
        pass
    return False


def is_enabled() -> bool:
    return bool(config.get("lan_mode", False))


def _normalize_rotation(value: Any) -> str:
    mode = str(value or ROTATION_DAILY).strip().lower()
    return mode if mode in VALID_ROTATIONS else ROTATION_DAILY


def _validate_rotation(mode: str) -> str:
    normalized = str(mode or "").strip().lower()
    if normalized not in VALID_ROTATIONS:
        raise ValueError(f"invalid rotation mode {mode!r}; expected 'daily' or 'manual'")
    return normalized


def rotation_mode() -> str:
    """Return the configured token rotation policy ('daily' or 'manual')."""
    return _normalize_rotation(config.get("lan_token_rotation", ROTATION_DAILY))


def set_rotation(mode: str) -> str:
    """Persist token rotation policy ('daily' or 'manual') and return it."""
    normalized = _validate_rotation(mode)
    with _TOKEN_LOCK:
        config.update(lan_token_rotation=normalized)
    return normalized


def _is_token_expired(created: float, now: float) -> bool:
    if now - created >= TOKEN_TTL_SECONDS:
        return True
    try:
        created_day = datetime.fromtimestamp(created).date()
        now_day = datetime.fromtimestamp(now).date()
        if created_day < now_day:
            return True
    except (OSError, OverflowError, ValueError):
        return True
    return False


def token_created_at() -> Optional[float]:
    """Unix timestamp when the current LAN token was created, or None."""
    raw = config.get("lan_token_created")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def token() -> Optional[str]:
    """Return the active LAN token, auto-rotating if daily rotation has elapsed."""
    with _TOKEN_LOCK:
        cfg = config.load()
        value = cfg.get("lan_token")
        text = str(value).strip() if value else ""
        if not text:
            return None
        mode = _normalize_rotation(cfg.get("lan_token_rotation", ROTATION_DAILY))
        raw_created = cfg.get("lan_token_created")
        now = time.time()
        if raw_created is None:
            config.update(lan_token_created=now)
            return text
        try:
            created = float(raw_created)
            expired = mode == ROTATION_DAILY and _is_token_expired(created, now)
        except (TypeError, ValueError):
            expired = mode == ROTATION_DAILY
        if expired:
            new = secrets.token_urlsafe(TOKEN_BYTES)
            config.update(lan_token=new, lan_token_created=now)
            return new
        return text


def token_expires_at() -> Optional[float]:
    """Unix timestamp when the current LAN token will auto-rotate, or None."""
    with _TOKEN_LOCK:
        current = token()
        if not current:
            return None
        if rotation_mode() != ROTATION_DAILY:
            return None
        created = token_created_at()
        if created is None:
            return None
        try:
            created_dt = datetime.fromtimestamp(created)
            next_midnight = datetime.combine(
                created_dt.date() + timedelta(days=1), dt_time.min
            ).timestamp()
            return min(created + TOKEN_TTL_SECONDS, next_midnight)
        except (OSError, OverflowError, ValueError):
            return created + TOKEN_TTL_SECONDS


def ensure_token(rotate: bool = False) -> str:
    with _TOKEN_LOCK:
        if not rotate:
            current = token()
            if current:
                return current
        new = secrets.token_urlsafe(TOKEN_BYTES)
        config.update(lan_token=new, lan_token_created=time.time())
        return new


def _generate_pairing_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def _reset_pairing_state() -> None:
    with _PAIRING_LOCK:
        _PAIRING_STATE["code"] = None
        _PAIRING_STATE["expires_at"] = 0.0
        _PAIRING_FAILURES.clear()


def pairing_code(refresh: bool = False) -> dict[str, Any]:
    """Return a short-lived 6-digit numeric pairing code valid for 10 minutes."""
    now = time.time()
    with _PAIRING_LOCK:
        current = _PAIRING_STATE.get("code")
        expires_at = float(_PAIRING_STATE.get("expires_at") or 0.0)
        if refresh or not current or now >= expires_at:
            current = _generate_pairing_code()
            expires_at = now + PAIRING_TTL_SECONDS
            _PAIRING_STATE["code"] = current
            _PAIRING_STATE["expires_at"] = expires_at
        ttl = max(0, int(expires_at - now))
        return {"code": current, "expires_at": expires_at, "ttl": ttl}


def verify_pairing_code(code: str) -> Optional[str]:
    """Verify a 6-digit pairing code and return the current LAN token on match.

    Rate-limited to a lockout after 10 bad attempts within 60 seconds.
    Uses constant-time comparison and rotates the pairing code after a match.
    """
    if not is_enabled():
        return None
    candidate = re.sub(r"[\s-]+", "", str(code or "").strip())
    now = time.time()
    with _PAIRING_LOCK:
        cutoff = now - PAIRING_WINDOW_SECONDS
        _PAIRING_FAILURES[:] = [ts for ts in _PAIRING_FAILURES if ts > cutoff]
        if len(_PAIRING_FAILURES) >= PAIRING_MAX_FAILURES:
            return None
        expected = _PAIRING_STATE.get("code")
        expires_at = float(_PAIRING_STATE.get("expires_at") or 0.0)
        if not expected or now >= expires_at or len(candidate) != 6 or not candidate.isdigit():
            _PAIRING_FAILURES.append(now)
            return None
        if not tokens_match(candidate, expected):
            _PAIRING_FAILURES.append(now)
            return None
        # Single-use: rotate immediately after successful verification.
        _PAIRING_STATE["code"] = _generate_pairing_code()
        _PAIRING_STATE["expires_at"] = now + PAIRING_TTL_SECONDS
        _PAIRING_FAILURES.clear()
    return token()


def public_bind_host() -> str:
    return "0.0.0.0" if is_enabled() else "127.0.0.1"


def lan_ipv4() -> Optional[str]:
    """Best-effort IPv4 of this PC on the local network. Never returns a loopback address."""
    candidates: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not is_loopback_ip(ip):
                candidates.append(ip)
    except OSError:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET, socket.SOCK_STREAM):
            ip = info[4][0]
            if ip and not is_loopback_ip(ip) and ip not in candidates:
                candidates.append(ip)
    except OSError:
        pass
    return candidates[0] if candidates else None


def mdns_host() -> Optional[str]:
    """Return the mDNS ``<hostname>.local`` name for this machine."""
    try:
        host = (socket.gethostname() or "").strip().rstrip(".")
    except OSError:
        return None
    if not host:
        return None
    if host.lower().endswith(".local"):
        return host
    return f"{host}.local"


def mdns_url(include_token: bool = False, *, port: Optional[int] = None) -> Optional[str]:
    """Return the ``http://<hostname>.local:<port>/`` URL for changing LAN IPs."""
    host = mdns_host()
    if not host:
        return None
    resolved_port = int(port if port is not None else _public_port())
    url = f"http://{host}:{resolved_port}/"
    if include_token:
        tok = token()
        if tok:
            url += f"?token={tok}"
    return url


def https_port() -> int:
    try:
        from . import tls
        return tls.https_port()
    except Exception:  # noqa: BLE001
        return int(config.get("https_port", 11443) or 11443)


def https_phone_url(port: Optional[int] = None, *, include_token: bool = True) -> Optional[str]:
    ip = lan_ipv4()
    if not ip:
        return None
    hport = int(port if port is not None else https_port())
    url = f"https://{ip}:{hport}/"
    if include_token:
        tok = token()
        if tok:
            url += f"?token={tok}"
    return url


def https_mdns_url(include_token: bool = False, *, port: Optional[int] = None) -> Optional[str]:
    host = mdns_host()
    if not host:
        return None
    hport = int(port if port is not None else https_port())
    url = f"https://{host}:{hport}/"
    if include_token:
        tok = token()
        if tok:
            url += f"?token={tok}"
    return url


def phone_url(port: Optional[int] = None, *, include_token: bool = True) -> Optional[str]:
    ip = lan_ipv4()
    if not ip:
        return None
    port = int(port if port is not None else _public_port())
    url = f"http://{ip}:{port}/"
    if include_token:
        tok = token()
        if tok:
            url += f"?token={tok}"
    return url


def token_from_request(handler) -> Optional[str]:
    """Token from query, cookie, Authorization: Bearer, or X-MiniLlama-Token. Never logged."""
    parsed = urlparse(getattr(handler, "path", "") or "")
    qs = parse_qs(parsed.query)
    for key in ("token", "pin"):
        values = qs.get(key) or []
        if values and str(values[0]).strip():
            return str(values[0]).strip()
    header_tok = (handler.headers.get("X-MiniLlama-Token") or "").strip()
    if header_tok:
        return header_tok
    auth = (handler.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    raw = handler.headers.get("Cookie") or ""
    if raw:
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:  # noqa: BLE001
            jar = SimpleCookie()
        morsel = jar.get(COOKIE_NAME)
        if morsel and morsel.value:
            return morsel.value.strip()
    return None


def token_in_query(handler) -> bool:
    qs = parse_qs(urlparse(getattr(handler, "path", "") or "").query)
    return bool((qs.get("token") or qs.get("pin") or [""])[0])


def tokens_match(provided: Optional[str], expected: Optional[str]) -> bool:
    if not provided or not expected:
        return False
    left, right = provided.encode("utf-8"), expected.encode("utf-8")
    if len(left) != len(right):
        # compare_digest requires equal length; still do a dummy compare
        return hmac.compare_digest(right, right) and False
    return hmac.compare_digest(left, right)


def cookie_header(value: str) -> str:
    # HTTP on the LAN (not HTTPS): no Secure flag. HttpOnly so JS need not store it.
    return f"{COOKIE_NAME}={value}; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000"


def _posix_firewall_tool() -> str:
    import shutil
    if sys.platform == "darwin":
        return "macos"
    if shutil.which("ufw"):
        return "ufw"
    if shutil.which("firewall-cmd"):
        return "firewalld"
    return "linux"


def firewall_commands(port: int | None = None) -> dict[str, str]:
    port = int(port if port is not None else _public_port())
    hport = https_port()
    ports_csv = f"{port},{hport}" if hport and hport != port else str(port)
    if sys.platform == "win32":
        add = (
            f'netsh advfirewall firewall add rule name="{FIREWALL_RULE}" '
            f"dir=in action=allow protocol=TCP localport={ports_csv} profile=private,public remoteip=localsubnet"
        )
        delete = f'netsh advfirewall firewall delete rule name="{FIREWALL_RULE}"'
        return {"add": add, "delete": delete, "rule": FIREWALL_RULE, "port": str(port), "ports": ports_csv}
    tool = _posix_firewall_tool()
    if tool == "macos":
        py = sys.executable
        return {
            "add": f"sudo /usr/libexec/ApplicationFirewall/socketfilterfw --add {py} --unblockapp {py}",
            "delete": f"sudo /usr/libexec/ApplicationFirewall/socketfilterfw --blockapp {py}",
            "rule": "macOS Application Firewall",
            "port": str(port),
            "ports": ports_csv,
        }
    if tool == "firewalld":
        return {
            "add": f"sudo firewall-cmd --zone=home --add-port={port}/tcp --add-port={hport}/tcp --permanent && sudo firewall-cmd --reload",
            "delete": f"sudo firewall-cmd --zone=home --remove-port={port}/tcp --remove-port={hport}/tcp --permanent && sudo firewall-cmd --reload",
            "rule": f"firewalld ({ports_csv}/tcp)",
            "port": str(port),
            "ports": ports_csv,
        }
    return {
        "add": f"sudo ufw allow from 192.168.0.0/16 to any port {port} proto tcp && sudo ufw allow from 192.168.0.0/16 to any port {hport} proto tcp",
        "delete": f"sudo ufw delete allow from 192.168.0.0/16 to any port {port} proto tcp",
        "rule": f"ufw ({ports_csv}/tcp)",
        "port": str(port),
        "ports": ports_csv,
    }


def firewall_present() -> bool:
    if sys.platform != "win32":
        if sys.platform == "darwin":
            return True
        tool = _posix_firewall_tool()
        try:
            if tool == "ufw":
                p = subprocess.run(["ufw", "status"], capture_output=True, text=True, timeout=10)
                return "Status: inactive" in (p.stdout or "") or str(_public_port()) in (p.stdout or "")
            if tool == "firewalld":
                p = subprocess.run(["firewall-cmd", "--state"], capture_output=True, text=True, timeout=10)
                return p.returncode != 0
        except Exception:  # noqa: BLE001
            pass
        return True
    try:
        proc = subprocess.run(
            ["netsh", "advfirewall", "firewall", "show", "rule", f"name={FIREWALL_RULE}"],
            capture_output=True, text=True, timeout=20,
            creationflags=0x08000000,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            return False
        lowered = out.lower()
        if "no rules match" in lowered or "keine regeln" in lowered:
            return False
        return FIREWALL_RULE.lower() in lowered or "enabled" in lowered or "aktiviert" in lowered
    except Exception:  # noqa: BLE001
        return False


def _run_netsh(args: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=30,
            creationflags=0x08000000 if sys.platform == "win32" else 0,
        )
        text = ((proc.stdout or "") + (proc.stderr or "")).strip()
        return proc.returncode, text
    except Exception as exc:  # noqa: BLE001
        return 1, str(exc)


def firewall_apply(port: int | None = None) -> dict[str, Any]:
    cmds = firewall_commands(port)
    if sys.platform != "win32":
        present = firewall_present()
        return {"ok": present, "present": present,
                "error": None if present else "Run the firewall command if incoming LAN connections are blocked",
                "command": cmds["add"], **cmds}
    # Replace any previous rule (port may have changed).
    _run_netsh(["netsh", "advfirewall", "firewall", "delete", "rule", f"name={FIREWALL_RULE}"])
    code, text = _run_netsh([
        "netsh", "advfirewall", "firewall", "add", "rule",
        f"name={FIREWALL_RULE}", "dir=in", "action=allow", "protocol=TCP",
        f"localport={cmds.get('ports') or cmds['port']}", "profile=private",
    ])
    present = firewall_present()
    ok = code == 0 and present
    return {"ok": ok, "present": present, "error": None if ok else (text or "access denied"),
            "command": cmds["add"], **cmds}


def firewall_remove() -> dict[str, Any]:
    cmds = firewall_commands()
    if sys.platform != "win32":
        return {"ok": True, "present": False, "error": None, "command": cmds["delete"], **cmds}
    code, text = _run_netsh(
        ["netsh", "advfirewall", "firewall", "delete", "rule", f"name={FIREWALL_RULE}"]
    )
    present = firewall_present()
    # "no rules match" still counts as removed.
    ok = (not present) or code == 0
    return {"ok": ok, "present": present,
            "error": None if ok else (text or "access denied"),
            "command": cmds["delete"], **cmds}


def set_enabled(
    enabled: bool,
    rotate_token: bool = False,
    rotation: Optional[str] = None,
) -> dict[str, Any]:
    """Turn LAN mode on or off, persist config, and try to update the firewall rule.

    Does not rebind the HTTP server; the caller should schedule a rebind.
    The returned payload includes the phone URL (with token) so the local UI can
    show it. Callers must not log that URL.
    """
    enabled = bool(enabled)
    if rotation is not None:
        set_rotation(rotation)
    if enabled:
        ensure_token(rotate=rotate_token)
        config.update(lan_mode=True)
        fw = firewall_apply()
    else:
        if rotate_token:
            ensure_token(rotate=True)
        config.update(lan_mode=False)
        _reset_pairing_state()
        fw = firewall_remove()
    return status_payload(include_secrets=True, firewall=fw)


def status_payload(*, include_secrets: bool = False, firewall: dict | None = None) -> dict[str, Any]:
    # Ensure daily rotation runs whenever status is queried.
    token()
    enabled = is_enabled()
    fw = firewall if firewall is not None else {
        "ok": True, "present": firewall_present(), "command": firewall_commands()["add"],
        **firewall_commands(),
    }
    tls_ok = False
    try:
        from . import tls
        tls_ok = bool(tls.available())
    except Exception:  # noqa: BLE001
        tls_ok = False
    payload: dict[str, Any] = {
        "enabled": enabled,
        "bind": public_bind_host(),
        "ip": lan_ipv4(),
        "port": _public_port(),
        "tls_available": tls_ok,
        "https_port": https_port(),
        "mdns_host": mdns_host(),
        "mdns_url": mdns_url(include_token=False) if enabled else None,
        "https_mdns_url": https_mdns_url(include_token=False) if enabled else None,
        "ca_cert_url": "/minillama/lan/ca.crt",
        "rotation": rotation_mode(),
        "token_expires_at": token_expires_at() if enabled else None,
        "qr": "/minillama/lan/qr" if enabled else None,
        "https_qr": "/minillama/lan/qr?https=1" if enabled else None,
        "firewall": {
            "ok": fw.get("ok"),
            "present": fw.get("present"),
            "rule": FIREWALL_RULE,
            "command": fw.get("command") or fw.get("add"),
            "error": fw.get("error"),
        },
    }
    if include_secrets and enabled:
        payload["url"] = phone_url(include_token=True)
        payload["https_url"] = https_phone_url(include_token=True)
        payload["pairing_code"] = pairing_code()
    elif enabled:
        payload["url"] = phone_url(include_token=False)
        payload["https_url"] = https_phone_url(include_token=False)
    else:
        payload["url"] = None
        payload["https_url"] = None
    return payload


# --------------------------------------------------------------------------- QR
# Compact QR Code (ISO/IEC 18004) encoder, versions 1-10, levels L/M.
# Used to render the phone URL as a PNG without extra packages.

_BLOCKS = {
    1: dict(L=[(1, 19, 7)], M=[(1, 16, 10)], Q=[(1, 13, 13)], H=[(1, 9, 17)]),
    2: dict(L=[(1, 34, 10)], M=[(1, 28, 16)], Q=[(1, 22, 22)], H=[(1, 16, 28)]),
    3: dict(L=[(1, 55, 15)], M=[(1, 44, 26)], Q=[(2, 17, 18)], H=[(2, 13, 22)]),
    4: dict(L=[(1, 80, 20)], M=[(2, 32, 18)], Q=[(2, 24, 26)], H=[(4, 9, 16)]),
    5: dict(L=[(1, 108, 26)], M=[(2, 43, 24)], Q=[(2, 15, 18), (2, 16, 18)], H=[(2, 11, 22), (2, 12, 22)]),
    6: dict(L=[(2, 68, 18)], M=[(4, 27, 16)], Q=[(4, 19, 24)], H=[(4, 15, 28)]),
    7: dict(L=[(2, 78, 20)], M=[(4, 31, 18)], Q=[(2, 14, 18), (4, 15, 18)], H=[(4, 13, 26), (1, 14, 26)]),
    8: dict(L=[(2, 97, 24)], M=[(2, 38, 22), (2, 39, 22)], Q=[(4, 18, 22), (2, 19, 22)], H=[(4, 14, 26), (2, 15, 26)]),
    9: dict(L=[(2, 116, 30)], M=[(3, 36, 22), (2, 37, 22)], Q=[(4, 16, 20), (4, 17, 20)], H=[(4, 12, 24), (4, 13, 24)]),
    10: dict(L=[(2, 68, 18), (2, 69, 18)], M=[(4, 43, 26), (1, 44, 26)], Q=[(6, 19, 24), (2, 20, 24)], H=[(6, 15, 28), (2, 16, 28)]),
}
_ALIGN = {
    2: [18], 3: [22], 4: [26], 5: [30], 6: [34],
    7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50],
}
_EC_BITS = {"L": 0b01, "M": 0b00, "Q": 0b11, "H": 0b10}

_EXP = [0] * 512
_LOG = [0] * 256


def _init_gf() -> None:
    x = 1
    for i in range(255):
        _EXP[i] = x
        _LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        _EXP[i] = _EXP[i - 255]


_init_gf()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _rs_generator(degree: int) -> list[int]:
    g = [1]
    for i in range(degree):
        nxt = [0] * (len(g) + 1)
        for j, coef in enumerate(g):
            nxt[j] ^= _gf_mul(coef, _EXP[i])
            nxt[j + 1] ^= coef
        g = nxt
    return g


def _rs_encode(data: list[int], degree: int) -> list[int]:
    gen = _rs_generator(degree)[::-1]  # generator is built lowest-degree first
    rest = [0] * degree
    for byte in data:
        factor = byte ^ rest[0]
        rest = rest[1:] + [0]
        for i, coef in enumerate(gen[1:]):
            rest[i] ^= _gf_mul(coef, factor)
    return rest


def _bits_to_bytes(bits: list[int]) -> list[int]:
    while len(bits) % 8:
        bits.append(0)
    out = []
    for i in range(0, len(bits), 8):
        acc = 0
        for b in bits[i:i + 8]:
            acc = (acc << 1) | b
        out.append(acc)
    return out


def _capacity(version: int, level: str) -> int:
    return sum(n * d for n, d, _e in _BLOCKS[version][level])


def _encode_data(data: bytes, version: int, level: str) -> list[int]:
    cap = _capacity(version, level)
    count_bits = 8 if version <= 9 else 16
    bits: list[int] = [0, 1, 0, 0]  # byte mode
    bits.extend((len(data) >> (count_bits - 1 - i)) & 1 for i in range(count_bits))
    for byte in data:
        bits.extend((byte >> (7 - i)) & 1 for i in range(8))
    # terminator, then pad to bytes, then 0xEC/0x11
    room = cap * 8 - len(bits)
    bits.extend([0] * min(4, room))
    while len(bits) % 8:
        bits.append(0)
    payload = _bits_to_bytes(bits)
    pad = (0xEC, 0x11)
    i = 0
    while len(payload) < cap:
        payload.append(pad[i % 2])
        i += 1
    return payload[:cap]


def _interleave(data: list[int], version: int, level: str) -> list[int]:
    blocks_spec = _BLOCKS[version][level]
    blocks: list[tuple[list[int], list[int]]] = []
    offset = 0
    for count, dlen, eclen in blocks_spec:
        for _ in range(count):
            chunk = data[offset:offset + dlen]
            offset += dlen
            blocks.append((chunk, _rs_encode(chunk, eclen)))
    out: list[int] = []
    for i in range(max(len(b[0]) for b in blocks)):
        for data_block, _ec in blocks:
            if i < len(data_block):
                out.append(data_block[i])
    for i in range(max(len(b[1]) for b in blocks)):
        for _data_block, ec in blocks:
            if i < len(ec):
                out.append(ec[i])
    return out


def _matrix_size(version: int) -> int:
    return 21 + 4 * (version - 1)


def _reserved(version: int) -> list[list[bool]]:
    n = _matrix_size(version)
    res = [[False] * n for _ in range(n)]

    def mark(r, c):
        if 0 <= r < n and 0 <= c < n:
            res[r][c] = True

    def finder(r0, c0):
        for r in range(r0 - 1, r0 + 8):
            for c in range(c0 - 1, c0 + 8):
                mark(r, c)

    finder(0, 0)
    finder(0, n - 7)
    finder(n - 7, 0)
    for i in range(n):
        mark(6, i)
        mark(i, 6)
    for r in range(9):  # format info around the top-left finder
        mark(8, r)
        mark(r, 8)
    for r in range(8):  # second copy: row 8 right side, column 8 bottom side (incl. dark module)
        mark(8, n - 1 - r)
        mark(n - 1 - r, 8)
    mark(8, n - 8)
    positions = _ALIGN.get(version, [])
    for r in positions:
        for c in positions:
            # skip if it would overlap a finder (alignment patterns on the timing lines are still drawn)
            if (r < 9 and c < 9) or (r < 9 and c > n - 10) or (r > n - 10 and c < 9):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    mark(r + dr, c + dc)
    if version >= 7:
        for i in range(6):
            for j in range(3):
                mark(i, n - 11 + j)
                mark(n - 11 + j, i)
    return res


def _paint_function_patterns(grid: list[list[int]], version: int) -> None:
    n = len(grid)

    def fill_finder(r0, c0):
        for r in range(7):
            for c in range(7):
                on = r in (0, 6) or c in (0, 6) or (2 <= r <= 4 and 2 <= c <= 4)
                grid[r0 + r][c0 + c] = 1 if on else 0
        # separators stay 0 (already)

    for i in range(8, n - 8):  # timing patterns run between the finders only
        grid[6][i] = 1 if i % 2 == 0 else 0
        grid[i][6] = 1 if i % 2 == 0 else 0
    fill_finder(0, 0)
    fill_finder(0, n - 7)
    fill_finder(n - 7, 0)
    grid[n - 8][8] = 1  # dark module (row 4*ver+9, col 8) == (n-8, 8)
    positions = _ALIGN.get(version, [])
    reserved_probe = _reserved(version)
    for r in positions:
        for c in positions:
            if (r < 9 and c < 9) or (r < 9 and c > n - 10) or (r > n - 10 and c < 9):
                continue
            if r >= n or c >= n:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        on = max(abs(dr), abs(dc)) in (0, 2)
                        grid[rr][cc] = 1 if on else 0
    if version >= 7:
        bits = version << 12
        # BCH(18,6) with polynomial 0x1F25
        poly = 0x1F25
        v = bits
        for i in range(17, 11, -1):
            if v >> i:
                v ^= poly << (i - 12)
        bits |= v
        k = 0
        for i in range(6):
            for j in range(3):
                bit = (bits >> k) & 1
                k += 1
                grid[i][n - 11 + j] = bit
                grid[n - 11 + j][i] = bit


def _place_data(grid: list[list[int]], reserved: list[list[bool]], data: list[int], mask: int) -> None:
    n = len(grid)
    bits: list[int] = []
    for byte in data:
        bits.extend((byte >> (7 - i)) & 1 for i in range(8))
    # remainder bits are 0 and already implicit (unwritten cells stay 0)

    def masked(r, c, bit):
        if mask == 0:
            m = (r + c) % 2 == 0
        elif mask == 1:
            m = r % 2 == 0
        elif mask == 2:
            m = c % 3 == 0
        elif mask == 3:
            m = (r + c) % 3 == 0
        elif mask == 4:
            m = (r // 2 + c // 3) % 2 == 0
        elif mask == 5:
            m = (r * c) % 2 + (r * c) % 3 == 0
        elif mask == 6:
            m = ((r * c) % 2 + (r * c) % 3) % 2 == 0
        else:
            m = ((r + c) % 2 + (r * c) % 3) % 2 == 0
        return bit ^ (1 if m else 0)

    idx = 0
    upward = True
    col = n - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if upward else range(n)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if reserved[r][c]:
                    continue
                bit = bits[idx] if idx < len(bits) else 0
                grid[r][c] = masked(r, c, bit)
                idx += 1
        upward = not upward
        col -= 2


def _format_bits(level: str, mask: int) -> int:
    data = (_EC_BITS[level] << 3) | mask
    raw = data << 10
    poly = 0x537
    v = raw
    for i in range(14, 9, -1):
        if v >> i:
            v ^= poly << (i - 10)
    return (raw | v) ^ 0x5412


def _paint_format(grid: list[list[int]], level: str, mask: int) -> None:
    n = len(grid)
    bits = _format_bits(level, mask)
    # horizontal around top-left + top-right, vertical around top-left + bottom-left
    coords_h = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
                (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
    # The 15 bits go in two copies.
    # First copy: module order from LSB
    order_a = [(0, 8), (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (7, 8), (8, 8),
               (8, 7), (8, 5), (8, 4), (8, 3), (8, 2), (8, 1), (8, 0)]
    order_b = [(8, n - 1 - i) for i in range(8)] + [(n - 15 + i, 8) for i in range(8, 15)]
    for i in range(15):
        bit = (bits >> i) & 1
        r, c = order_a[i]
        grid[r][c] = bit
        r, c = order_b[i]
        grid[r][c] = bit


def _penalty(grid: list[list[int]]) -> int:
    n = len(grid)
    score = 0
    # N1: runs of 5+ 
    for r in range(n):
        run = 1
        for c in range(1, n):
            if grid[r][c] == grid[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for c in range(n):
        run = 1
        for r in range(1, n):
            if grid[r][c] == grid[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    # N2: 2x2 blocks
    for r in range(n - 1):
        for c in range(n - 1):
            if grid[r][c] == grid[r][c + 1] == grid[r + 1][c] == grid[r + 1][c + 1]:
                score += 3
    # N3: finder-like
    pattern = (1, 0, 1, 1, 1, 0, 1)
    for r in range(n):
        row = grid[r]
        for c in range(n - 6):
            if tuple(row[c:c + 7]) == pattern:
                left = c >= 4 and all(row[c - 4 + k] == 0 for k in range(4))
                right = c + 11 <= n and all(row[c + 7 + k] == 0 for k in range(4))
                if left or right:
                    score += 40
    for c in range(n):
        col = [grid[r][c] for r in range(n)]
        for r in range(n - 6):
            if tuple(col[r:r + 7]) == pattern:
                up = r >= 4 and all(col[r - 4 + k] == 0 for k in range(4))
                down = r + 11 <= n and all(col[r + 7 + k] == 0 for k in range(4))
                if up or down:
                    score += 40
    # N4: proportion of dark modules
    dark = sum(sum(row) for row in grid)
    percent = (dark * 100) // (n * n)
    score += abs(percent - 50) // 5 * 10
    return score


def qr_matrix(text: str, level: str = "M") -> list[list[int]]:
    data = text.encode("utf-8")
    level = level if level in _BLOCKS[1] else "M"
    version = None
    for ver in range(1, 11):
        count_bits = 8 if ver <= 9 else 16
        needed = (4 + count_bits + 8 * len(data) + 7) // 8
        if needed <= _capacity(ver, level):
            version = ver
            break
    if version is None:
        raise ValueError("text too long for QR versions 1-10")
    payload = _encode_data(data, version, level)
    interleaved = _interleave(payload, version, level)
    reserved = _reserved(version)
    n = _matrix_size(version)
    best = None
    best_score = None
    for mask in range(8):
        grid = [[0] * n for _ in range(n)]
        _paint_function_patterns(grid, version)
        _place_data(grid, reserved, interleaved, mask)
        _paint_format(grid, level, mask)
        score = _penalty(grid)
        if best_score is None or score < best_score:
            best, best_score = grid, score
    return best or [[]]


def qr_png(text: str, *, scale: int = 8, border: int = 4) -> bytes:
    """Return a PNG (white background, black modules) of a QR code for *text*."""
    import struct
    import zlib

    matrix = qr_matrix(text)
    n = len(matrix)
    dim = (n + border * 2) * scale
    rows = []
    for y in range(dim):
        my = y // scale - border
        row = [0]  # filter byte
        for x in range(dim):
            mx = x // scale - border
            on = 0 <= my < n and 0 <= mx < n and matrix[my][mx]
            row.append(0 if on else 255)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", dim, dim, 8, 0, 0, 0, 0)  # 8-bit grayscale
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    return png
