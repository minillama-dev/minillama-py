"""Local Root CA & SAN server certificate management for HTTPS Phone Link / PWA."""
from __future__ import annotations

import datetime as _dt
import ipaddress
import socket
import ssl
import threading
from pathlib import Path
from typing import Optional

from . import config

DEFAULT_HTTPS_PORT = 11443
_LOCK = threading.Lock()


def tls_dir() -> Path:
    d = Path(config.app_dir()) / "tls"
    d.mkdir(parents=True, exist_ok=True)
    return d


def https_port(cfg: dict | None = None) -> int:
    c = cfg if cfg is not None else config.load()
    try:
        p = int(c.get("https_port") or DEFAULT_HTTPS_PORT)
        return p if 1 <= p <= 65535 else DEFAULT_HTTPS_PORT
    except (TypeError, ValueError):
        return DEFAULT_HTTPS_PORT


def available() -> bool:
    try:
        import cryptography  # noqa: F401
        return True
    except ImportError:
        return False


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def ensure_ca() -> tuple[Path, Path]:
    """Create (once, 10-year validity) a local MiniLlama Root CA cert + private key."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    with _LOCK:
        d = tls_dir()
        crt_p = d / "minillama-ca.crt"
        key_p = d / "minillama-ca.key"
        if crt_p.is_file() and key_p.is_file():
            try:
                cert = x509.load_pem_x509_certificate(crt_p.read_bytes())
                serialization.load_pem_private_key(key_p.read_bytes(), password=None)
                exp = getattr(cert, "not_valid_after_utc", None) or cert.not_valid_after.replace(tzinfo=_dt.timezone.utc)
                if exp > _utc_now() + _dt.timedelta(days=30):
                    return crt_p, key_p
            except Exception:  # noqa: BLE001
                pass

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name([
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "MiniLlama"),
            x509.NameAttribute(NameOID.COMMON_NAME, "MiniLlama Local CA"),
        ])
        now = _utc_now()
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - _dt.timedelta(days=1))
            .not_valid_after(now + _dt.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256())
        )
        key_p.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        crt_p.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        return crt_p, key_p


def _desired_sans(lan_ip: Optional[str], mdns_host: Optional[str]) -> tuple[list[str], list[str]]:
    dns_names: list[str] = ["localhost"]
    host = (socket.gethostname() or "").strip()
    if host:
        dns_names.append(host)
        if not host.lower().endswith(".local"):
            dns_names.append(f"{host}.local")
    if mdns_host and mdns_host.strip():
        dns_names.append(mdns_host.strip())

    ips: list[str] = ["127.0.0.1", "::1"]
    if lan_ip and lan_ip.strip():
        try:
            ipaddress.ip_address(lan_ip.strip())
            ips.append(lan_ip.strip())
        except ValueError:
            pass

    # Deduplicate preserving order
    dns_uniq = list(dict.fromkeys(d.lower() for d in dns_names if d))
    ip_uniq = list(dict.fromkeys(str(ipaddress.ip_address(i)) for i in ips))
    return dns_uniq, ip_uniq


def ensure_server_cert(lan_ip: Optional[str] = None, mdns_host: Optional[str] = None) -> tuple[Path, Path]:
    """Ensure a <=395-day SAN leaf cert signed by MiniLlama Local CA covers localhost, .local, and LAN IP."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    ca_crt_p, ca_key_p = ensure_ca()
    dns_want, ip_want = _desired_sans(lan_ip, mdns_host)

    with _LOCK:
        d = tls_dir()
        crt_p = d / "server.crt"
        key_p = d / "server.key"
        if crt_p.is_file() and key_p.is_file():
            try:
                cert = x509.load_pem_x509_certificate(crt_p.read_bytes())
                serialization.load_pem_private_key(key_p.read_bytes(), password=None)
                exp = getattr(cert, "not_valid_after_utc", None) or cert.not_valid_after.replace(tzinfo=_dt.timezone.utc)
                if exp > _utc_now() + _dt.timedelta(days=30):
                    san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
                    have_dns = {n.lower() for n in san_ext.get_values_for_type(x509.DNSName)}
                    have_ips = {str(ip) for ip in san_ext.get_values_for_type(x509.IPAddress)}
                    if set(dns_want).issubset(have_dns) and set(ip_want).issubset(have_ips):
                        return crt_p, key_p
            except Exception:  # noqa: BLE001
                pass

        ca_cert = x509.load_pem_x509_certificate(ca_crt_p.read_bytes())
        ca_key = serialization.load_pem_private_key(ca_key_p.read_bytes(), password=None)
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        san_entries: list[x509.GeneralName] = [x509.DNSName(n) for n in dns_want]
        san_entries.extend(x509.IPAddress(ipaddress.ip_address(ip)) for ip in ip_want)

        cn = (lan_ip or mdns_host or "localhost")[:64]
        subject = x509.Name([
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "MiniLlama"),
            x509.NameAttribute(NameOID.COMMON_NAME, cn),
        ])
        now = _utc_now()
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(ca_cert.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - _dt.timedelta(days=1))
            .not_valid_after(now + _dt.timedelta(days=395))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=True,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
                critical=False,
            )
            .sign(ca_key, hashes.SHA256())
        )
        key_p.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        crt_p.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        return crt_p, key_p


def ssl_context(lan_ip: Optional[str] = None, mdns_host: Optional[str] = None) -> ssl.SSLContext:
    crt_p, key_p = ensure_server_cert(lan_ip=lan_ip, mdns_host=mdns_host)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(crt_p), keyfile=str(key_p))
    return ctx


def ca_cert_bytes() -> bytes:
    crt_p, _ = ensure_ca()
    return crt_p.read_bytes()
