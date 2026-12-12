"""Test setup.

In a public checkout without the compiled compute core, `import core_engine`
raises CoreNotInstalledError. A minimal stand-in module is installed instead so
the open-shell tests can run; tests that need the real core are skipped.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass


def _install_mock_core() -> None:
    mock = types.ModuleType("core_engine")

    @dataclass
    class ZeroGPUConfig:
        product_name: str = "Mera"
        model_name_or_path: str = ""
        rank: int = 16
        lora_alpha: float = 32.0
        steps: int = 10
        learning_rate: float = 1e-3
        min_learning_rate: float = 1e-5
        batch_size: int = 1
        max_seq_len: int = 512
        n_perturbations: int = 2
        quantization: str = "int8"
        ram_limit_gb: float | None = None
        output_dir: str = "./output"
        seed: int = 42
        eval_interval: int = 50

    @dataclass
    class TrainingMetrics:
        step: int
        total_steps: int
        loss: float
        ce_loss: float
        dfa_loss: float
        learning_rate: float
        grad_norm_est: float
        step_time_sec: float
        elapsed_sec: float
        eta_sec: float
        ram_used_gb: float
        ram_total_gb: float
        peak_ram_gb: float
        vram_used_gb: float = 0.0
        skipped_probes: int = 0

    class SubspaceZOTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("mock compute core")

    mock.ZeroGPUConfig = ZeroGPUConfig
    mock.TrainingMetrics = TrainingMetrics
    mock.SubspaceZOTrainer = SubspaceZOTrainer
    mock.IS_MOCK = True
    sys.modules["core_engine"] = mock


try:
    import core_engine  # noqa: F401
except ImportError:
    _install_mock_core()

REAL_CORE = not getattr(sys.modules["core_engine"], "IS_MOCK", False)
