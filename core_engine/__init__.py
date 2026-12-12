"""Loader stub for the compiled Mera compute core (Perimeter B).

The compute core ships as a native extension module named `_core_engine`
(built with Nuitka by the maintainers). This stub imports it from the
`core_engine/` package directory and re-exports its public API. No compute
core source code is contained in this repository.

If the binary is missing it can be downloaded from GitHub Releases by setting
`ZEROGPU_AUTO_FETCH_BINARY=1`. The download is accepted only when its SHA-256
matches `ZEROGPU_BINARY_SHA256` (preferred, pinned) or, if that is unset, the
`<asset>.sha256` file published next to the asset.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.machinery
import importlib.util
import os
import platform
import re
import sys
import tempfile
import urllib.request
from pathlib import Path
from types import ModuleType

__version__ = "0.1.0b1"

NATIVE_NAME = "_core_engine"
_RELEASE_BASE = os.environ.get(
    "ZEROGPU_BINARY_URL",
    "https://github.com/your-username/zerogpu-tune/releases/latest/download",
)


class CoreNotInstalledError(ImportError):
    """Raised when the compiled compute core is not available for this interpreter."""


def release_asset_name() -> str:
    """Platform-specific release asset name, e.g. `_core_engine-cp311-linux-x86_64.so`."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    ext = ".pyd" if system == "windows" else ".so"
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return f"{NATIVE_NAME}-{py_tag}-{system}-{machine}{ext}"


def _find_compiled_binary(pkg_dir: Path) -> Path | None:
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        candidate = pkg_dir / f"{NATIVE_NAME}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _download(url: str, timeout: float = 120.0) -> bytes:
    if not url.startswith("https://"):
        raise CoreNotInstalledError(f"Refusing to download the compute core over non-HTTPS URL: {url}")
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()


def _fetch_binary(pkg_dir: Path) -> Path:
    asset = release_asset_name()
    base = _RELEASE_BASE.rstrip("/")
    try:
        expected = os.environ.get("ZEROGPU_BINARY_SHA256", "").strip().lower()
        if not expected:
            expected = _download(f"{base}/{asset}.sha256").decode("ascii").split()[0].lower()
        if not re.fullmatch("[0-9a-f]{64}", expected):
            raise CoreNotInstalledError("Invalid SHA-256 checksum.")
        payload = _download(f"{base}/{asset}")
    except (OSError, ValueError, IndexError) as exc:
        raise CoreNotInstalledError(f"Could not download {asset} from {base}: {exc}") from exc

    digest = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(digest, expected):
        raise CoreNotInstalledError(f"SHA-256 mismatch for {asset}: expected {expected}, got {digest}. File discarded.")
    target = pkg_dir / f"{NATIVE_NAME}{importlib.machinery.EXTENSION_SUFFIXES[0]}"
    fd, tmp_name = tempfile.mkstemp(dir=str(pkg_dir), prefix=".download-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return target


def _load_native_core() -> ModuleType:
    if NATIVE_NAME in sys.modules:
        return sys.modules[NATIVE_NAME]

    pkg_dir = Path(__file__).resolve().parent
    binary_path = _find_compiled_binary(pkg_dir)
    if binary_path is None and os.environ.get("ZEROGPU_AUTO_FETCH_BINARY") == "1":
        try:
            binary_path = _fetch_binary(pkg_dir)
        except OSError as exc:
            raise CoreNotInstalledError(f"Could not install native module: {exc}") from exc
    if binary_path is None:
        others = sorted(p.name for p in pkg_dir.glob(f"{NATIVE_NAME}*") if p.suffix in (".so", ".pyd"))
        hint = f" Found binaries for other Python versions: {others}." if others else ""
        raise CoreNotInstalledError(
            "The Mera compute core binary is not installed for this Python "
            f"({sys.version_info.major}.{sys.version_info.minor}).{hint}\n"
            f"Download '{release_asset_name()}' from GitHub Releases, verify it against the "
            f"published .sha256 file, and save it as "
            f"'{pkg_dir / (NATIVE_NAME + importlib.machinery.EXTENSION_SUFFIXES[0])}', "
            "or set ZEROGPU_AUTO_FETCH_BINARY=1."
        )

    spec = importlib.util.spec_from_file_location(NATIVE_NAME, str(binary_path))
    if spec is None or spec.loader is None:
        raise CoreNotInstalledError(f"Cannot create an import spec for {binary_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[NATIVE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(NATIVE_NAME, None)
        raise
    return module


_native = _load_native_core()

DFAConfig = _native.DFAConfig
DFAProjector = _native.DFAProjector
LowRankAdapterLinear = _native.LowRankAdapterLinear
PerturbationRecord = _native.PerturbationRecord
QuantizedLinearCPU = _native.QuantizedLinearCPU
SeedPerturbator = _native.SeedPerturbator
SubspaceZOTrainer = _native.SubspaceZOTrainer
TrainingMetrics = _native.TrainingMetrics
ZeroGPUConfig = _native.ZeroGPUConfig

__all__ = [
    "CoreNotInstalledError",
    "DFAConfig",
    "DFAProjector",
    "LowRankAdapterLinear",
    "PerturbationRecord",
    "QuantizedLinearCPU",
    "SeedPerturbator",
    "SubspaceZOTrainer",
    "TrainingMetrics",
    "ZeroGPUConfig",
]
