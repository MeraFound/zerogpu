"""GGUF export of a merged Hugging Face checkpoint using llama.cpp tools.

`convert_hf_to_gguf.py` writes an F16 GGUF that `llama-quantize` then converts
to the requested type. Both tools come from a llama.cpp checkout:

    git clone https://github.com/ggml-org/llama.cpp
    pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
    cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --target llama-quantize
    export ZEROGPU_LLAMA_CPP_DIR=$PWD/llama.cpp
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

DIRECT_OUTTYPES = {"F32": "f32", "F16": "f16", "BF16": "bf16", "Q8_0": "q8_0"}
QUANTIZE_TYPES = {
    "Q2_K",
    "Q3_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "Q4_0",
    "Q4_1",
    "Q4_K_S",
    "Q4_K_M",
    "Q5_0",
    "Q5_1",
    "Q5_K_S",
    "Q5_K_M",
    "Q6_K",
}
SUPPORTED_GGUF_TYPES = sorted(set(DIRECT_OUTTYPES) | QUANTIZE_TYPES)


class GGUFExportError(RuntimeError):
    """GGUF conversion could not be performed."""


def _llama_cpp_dir() -> Path | None:
    value = os.environ.get("ZEROGPU_LLAMA_CPP_DIR", "").strip()
    return Path(value).expanduser() if value else None


def find_converter() -> Path | None:
    root = _llama_cpp_dir()
    if root is not None and (root / "convert_hf_to_gguf.py").is_file():
        return root / "convert_hf_to_gguf.py"
    for name in ("convert_hf_to_gguf.py", "convert-hf-to-gguf.py"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def find_quantizer() -> Path | None:
    root = _llama_cpp_dir()
    if root is not None:
        for rel in ("build/bin/llama-quantize", "build/bin/Release/llama-quantize.exe", "llama-quantize"):
            if (root / rel).is_file():
                return root / rel
    found = shutil.which("llama-quantize")
    return Path(found) if found else None


def _check_gguf_magic(path: Path) -> None:
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise GGUFExportError(f"{path} is not a GGUF file (bad magic bytes).")


def convert_to_gguf(
    merged_dir: Path,
    gguf_path: Path,
    gguf_quant: str = "Q4_K_M",
    warn: Callable[[str], None] | None = None,
) -> Path:
    """Convert `merged_dir` to `gguf_path`. Raises GGUFExportError on failure."""
    quant = gguf_quant.upper()
    if quant not in SUPPORTED_GGUF_TYPES:
        raise GGUFExportError(
            f"Unsupported GGUF type '{gguf_quant}'. Choose one of: {', '.join(SUPPORTED_GGUF_TYPES)}."
        )
    converter = find_converter()
    if converter is None:
        raise GGUFExportError(
            "GGUF export skipped: llama.cpp's convert_hf_to_gguf.py was not found. The merged "
            f"Hugging Face model is in {merged_dir}. Set ZEROGPU_LLAMA_CPP_DIR to a llama.cpp "
            "checkout (see open_shell/gguf_export.py) and re-run the export."
        )

    try:
        gguf_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=gguf_path.parent) as stage:
            candidate = Path(stage) / gguf_path.name
            _convert(merged_dir, candidate, converter, quant, warn)
            candidate.replace(gguf_path)
        return gguf_path
    except OSError as exc:
        raise GGUFExportError(f"Cannot export {gguf_path}: {exc}") from exc


def _convert(
    merged_dir: Path, gguf_path: Path, converter: Path, quant: str, warn: Callable[[str], None] | None
) -> Path:
    direct = DIRECT_OUTTYPES.get(quant)
    first_pass = gguf_path if direct else gguf_path.with_name(gguf_path.stem + ".f16.gguf")
    cmd = [
        sys.executable,
        str(converter),
        str(merged_dir),
        "--outfile",
        str(first_pass),
        "--outtype",
        direct or "f16",
    ]
    try:
        subprocess.run(cmd, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GGUFExportError(
            f"convert_hf_to_gguf.py failed ({exc}). Install its requirements from the llama.cpp checkout and retry."
        ) from exc
    _check_gguf_magic(first_pass)
    if direct:
        return gguf_path

    quantizer = find_quantizer()
    if quantizer is None:
        first_pass.replace(gguf_path)
        if warn is not None:
            warn(f"llama-quantize not found; {gguf_path.name} is an unquantized F16 GGUF, not {quant}.")
        return gguf_path
    try:
        subprocess.run([str(quantizer), str(first_pass), str(gguf_path), quant], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GGUFExportError(f"llama-quantize failed: {exc}") from exc
    _check_gguf_magic(gguf_path)
    first_pass.unlink(missing_ok=True)
    return gguf_path
