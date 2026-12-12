"""Mera open shell (Perimeter A).

Names that need the compiled compute core are resolved lazily, so the CLI
(`zerogpu init`, `zerogpu serve`, `--help`) works before the core binary is
installed.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0b1"

_LAZY = {
    "Exporter": ("open_shell.sdk", "Exporter"),
    "Server": ("open_shell.sdk", "Server"),
    "Trainer": ("open_shell.sdk", "Trainer"),
    "TrainingMetrics": ("core_engine", "TrainingMetrics"),
    "ZeroGPUConfig": ("core_engine", "ZeroGPUConfig"),
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'open_shell' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value
