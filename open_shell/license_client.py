"""Beta key activation, signed offline license token and run telemetry.

Data that leaves the machine:

* Activation (`zerogpu init`, or an automatic refresh when the offline token
  has fewer than three days left): the Beta key and a salted machine
  fingerprint hash.
* Run telemetry, unless disabled with `--no-telemetry`, `ZEROGPU_NO_TELEMETRY=1`
  or `DO_NOT_TRACK=1`: the fingerprint hash, CPU model string, total RAM,
  model size bucket, step count, peak RAM and run duration.

Dataset contents, prompts, generated text, model names or paths, adapter and
model weights are never transmitted.

The license server signs offline tokens with Ed25519. The client verifies them
with the embedded public key, so a cached token cannot be extended or moved to
another machine by editing the JSON file. Once activated, verification needs
no network access until the token expires (14 days by default).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psutil

from open_shell.settings import SETTINGS

DEFAULT_LICENSE_SERVER = os.environ.get("ZEROGPU_LICENSE_URL", SETTINGS.license_server_url)

# Base64 (raw 32-byte) Ed25519 public key of the production license server.
# Print it with `python -m license_server.keygen --public` on the server host.
LICENSE_PUBLIC_KEY_B64 = "REPLACE_WITH_LICENSE_SERVER_PUBLIC_KEY"

TOKEN_CACHE_PATH = Path(os.environ.get("ZEROGPU_HOME", str(Path.home() / ".zerogpu"))) / "license.json"
REFRESH_WINDOW_SECONDS = 3 * 24 * 3600
CLOCK_SKEW_SECONDS = 300
MODEL_TIERS = ("0.5B", "1.5B", "3B", "7B", "8B")


class LicenseError(Exception):
    """Activation or offline-token verification failed."""


@dataclass(frozen=True)
class HardwareProfile:
    """Local CPU and memory specification."""

    cpu_model: str
    arch: str
    cpu_cores_logical: int
    cpu_cores_physical: int
    ram_total_gb: float
    simd_features: str
    gpu_status: str = "None (0 MB)"


def _cpu_model() -> str:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    key = line.split(":", 1)[0].strip().lower()
                    if key in ("model name", "hardware", "cpu model"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def _simd_features(arch: str) -> str:
    if sys.platform == "darwin" and arch in ("arm64", "aarch64"):
        return "NEON (Apple Silicon)"
    flags: set[str] = set()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith(("flags", "features")):
                        flags.update(line.split(":", 1)[1].split())
                        break
        except OSError:
            pass
    wanted = ("avx2", "fma", "avx512f", "avx512_bf16", "amx_bf16", "asimd", "sve", "bf16")
    found = [f.upper() for f in wanted if f in flags]
    if found:
        return ", ".join(found)
    return "not detected"


def inspect_hardware() -> HardwareProfile:
    """Describe the local CPU, SIMD extensions and RAM."""
    arch = platform.machine().lower()
    return HardwareProfile(
        cpu_model=_cpu_model(),
        arch=arch,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
        ram_total_gb=round(psutil.virtual_memory().total / (1024.0**3), 2),
        simd_features=_simd_features(arch),
    )


def _raw_machine_id() -> str:
    override = os.environ.get("ZEROGPU_MACHINE_ID", "").strip()
    if override:
        return "env:" + override
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            value = Path(path).read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if value:
            return "mid:" + value
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout
            match = re.search(r'"IOPlatformUUID" = "([^"]+)"', out)
            if match:
                return "mac:" + match.group(1)
        except (OSError, subprocess.SubprocessError):
            pass
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                return "win:" + str(winreg.QueryValueEx(key, "MachineGuid")[0])
        except OSError:
            pass
    return "node:" + platform.node()


def get_machine_fingerprint() -> str:
    """Salted hash of a stable OS machine ID (set ZEROGPU_MACHINE_ID in containers)."""
    raw = f"zerogpu-tune:{_raw_machine_id()}:{platform.machine()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _b64decode(value: str) -> bytes:
    return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)


def _public_key_b64() -> str:
    return os.environ.get("ZEROGPU_LICENSE_PUBLIC_KEY", "").strip() or LICENSE_PUBLIC_KEY_B64


def verify_offline_token(token: str, machine_id: str | None = None) -> dict[str, Any]:
    """Verify signature, machine binding and validity window; return the payload."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise LicenseError("The 'cryptography' package is required to verify licenses.") from exc

    try:
        public_key = Ed25519PublicKey.from_public_bytes(_b64decode(_public_key_b64()))
    except (ValueError, binascii.Error) as exc:
        raise LicenseError(
            "License public key is not configured. Set LICENSE_PUBLIC_KEY_B64 in "
            "open_shell/license_client.py or ZEROGPU_LICENSE_PUBLIC_KEY."
        ) from exc

    body_b64, sep, sig_b64 = (token or "").partition(".")
    if not sep:
        raise LicenseError("Malformed offline token.")
    try:
        body = _b64decode(body_b64)
        public_key.verify(_b64decode(sig_b64), body)
        payload = json.loads(body.decode("utf-8"))
    except InvalidSignature as exc:
        raise LicenseError("Offline token signature is invalid.") from exc
    except (ValueError, binascii.Error) as exc:
        raise LicenseError("Malformed offline token.") from exc

    if not isinstance(payload, dict) or any(type(payload.get(k)) is not int for k in ("issued_at", "expires_at")):
        raise LicenseError("Malformed token timestamps.")
    if not 0 <= payload["issued_at"] < payload["expires_at"] <= 253402300799:
        raise LicenseError("Invalid token validity window.")
    now = int(time.time())
    if payload.get("machine_id") != (machine_id or get_machine_fingerprint()):
        raise LicenseError("Offline token was issued for a different machine.")
    if int(payload.get("issued_at", 0)) > now + CLOCK_SKEW_SECONDS:
        raise LicenseError("Offline token is dated in the future; check the system clock.")
    if now >= int(payload.get("expires_at", 0)):
        raise LicenseError("Offline token has expired.")
    return payload


def _http_post_json(url: str, body: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
    parsed = urlsplit(url)
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise LicenseError("Use HTTPS for remote licensing.")
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": f"zerogpu-tune/{SETTINGS.version}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read(65537))
        if not isinstance(data, dict):
            raise LicenseError("Expected a JSON object from the license server.")
        return data


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        detail = json.loads(exc.read().decode("utf-8")).get("detail")
    except (ValueError, OSError, AttributeError):
        detail = None
    return str(detail or exc.reason)


def _read_cache(cache_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_cache(cache_path: Path, data: dict[str, Any]) -> None:
    tmp_path = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(dir=cache_path.parent, mode="w", encoding="utf-8", delete=False) as fh:
            tmp_path = Path(fh.name)
            json.dump(data, fh, indent=2)
        tmp_path.replace(cache_path)
    except OSError as exc:
        raise LicenseError(f"Cannot save license at {cache_path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def activate_key(
    beta_key: str,
    license_url: str = DEFAULT_LICENSE_SERVER,
    cache_path: Path = TOKEN_CACHE_PATH,
) -> dict[str, Any]:
    """Validate a Beta key online and cache the signed 14-day offline token."""
    beta_key = beta_key.strip()
    url = f"{license_url.rstrip('/')}/api/v1/keys/validate"
    machine_id = get_machine_fingerprint()
    try:
        resp = _http_post_json(url, {"key": beta_key, "machine_id": machine_id})
    except urllib.error.HTTPError as exc:
        raise LicenseError(f"License server rejected the request (HTTP {exc.code}): {_http_error_detail(exc)}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise LicenseError(
            f"Cannot reach the licensing server at {license_url} ({reason}). The first "
            "activation needs network access; the signed token then works offline."
        ) from exc

    if resp.get("valid") is not True:
        raise LicenseError(str(resp.get("reason") or "Invalid Beta key."))
    token = str(resp.get("offline_token") or "")
    payload = verify_offline_token(token, machine_id=machine_id)
    _write_cache(
        cache_path,
        {"version": 2, "key": beta_key, "license_url": license_url, "token": token},
    )
    return payload


validate_and_store_key = activate_key


def load_local_license(cache_path: Path = TOKEN_CACHE_PATH) -> dict[str, Any] | None:
    """Return the verified token payload from the cache, or None. No network access."""
    token = _read_cache(cache_path).get("token")
    if not token:
        return None
    try:
        return verify_offline_token(str(token))
    except LicenseError:
        return None


def verify_local_license(cache_path: Path = TOKEN_CACHE_PATH) -> bool:
    return load_local_license(cache_path) is not None


def ensure_license(
    license_url: str | None = None,
    cache_path: Path = TOKEN_CACHE_PATH,
) -> dict[str, Any]:
    """Return a valid license payload, refreshing online only when close to expiry."""
    cache = _read_cache(cache_path)
    payload = load_local_license(cache_path)
    now = int(time.time())
    if payload is not None and int(payload["expires_at"]) - now > REFRESH_WINDOW_SECONDS:
        return payload

    key = os.environ.get("ZEROGPU_KEY", "").strip() or str(cache.get("key") or "")
    if key:
        url = license_url or str(cache.get("license_url") or DEFAULT_LICENSE_SERVER)
        try:
            return activate_key(key, license_url=url, cache_path=cache_path)
        except LicenseError:
            if payload is not None:
                return payload
            raise
    if payload is not None:
        return payload
    raise LicenseError(
        "No active license on this machine. Run `zerogpu init --key <KEY>` "
        "(free Beta keys: https://your-username.github.io/zerogpu-tune/)."
    )


def telemetry_disabled(no_telemetry: bool = False) -> bool:
    truthy = ("1", "true", "yes", "on")
    return (
        no_telemetry
        or os.environ.get("ZEROGPU_NO_TELEMETRY", "").strip().lower() in truthy
        or os.environ.get("DO_NOT_TRACK", "").strip().lower() in truthy
    )


def build_telemetry_payload(
    model_tier: str,
    steps: int,
    peak_ram_gb: float,
    duration_sec: float,
) -> dict[str, Any]:
    """The complete telemetry record; nothing else is ever sent."""
    hw = inspect_hardware()
    return {
        "machine_id": get_machine_fingerprint(),
        "cpu_model": hw.cpu_model[:255],
        "ram_total_gb": hw.ram_total_gb,
        "model_tier": model_tier if model_tier in MODEL_TIERS else "CUSTOM",
        "steps": int(steps),
        "peak_ram_gb": round(float(peak_ram_gb), 3),
        "duration_sec": round(float(duration_sec), 2),
    }


def send_run_telemetry(
    model_tier: str,
    steps: int,
    peak_ram_gb: float,
    duration_sec: float,
    no_telemetry: bool = False,
    license_url: str = DEFAULT_LICENSE_SERVER,
) -> bool:
    """Send the anonymized run record unless telemetry is disabled. Never raises."""
    if telemetry_disabled(no_telemetry):
        return False
    try:
        payload = build_telemetry_payload(model_tier, steps, peak_ram_gb, duration_sec)
        _http_post_json(f"{license_url.rstrip('/')}/api/v1/telemetry", payload, timeout=3.0)
        return True
    except (LicenseError, OSError, ValueError, TypeError, OverflowError):
        return False
