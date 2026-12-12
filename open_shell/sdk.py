"""Python SDK for Mera (Perimeter A)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from open_shell.data_loader import PackedDatasetLoader, load_validation_prompts
from open_shell.gguf_export import GGUFExportError, convert_to_gguf
from open_shell.report_generator import EvalComparison, ReportData, generate_html_report

if TYPE_CHECKING:
    from core_engine import SubspaceZOTrainer, TrainingMetrics, ZeroGPUConfig


@dataclass
class TrainResult:
    """Summary returned by `Trainer.run()`."""

    metrics_history: list[TrainingMetrics]
    artifacts: dict[str, Path]
    report_path: Path
    eval_comparisons: list[EvalComparison]
    duration_sec: float
    peak_ram_gb: float
    warnings: list[str] = field(default_factory=list)


class Exporter:
    """Merges adapters, saves a Hugging Face checkpoint and converts it to GGUF."""

    def __init__(self, zo_trainer: SubspaceZOTrainer) -> None:
        self._zo_trainer = zo_trainer
        self.warnings: list[str] = []

    def export(
        self,
        output_dir: str | Path = "./output",
        export_gguf: bool = True,
        gguf_quant: str = "Q4_K_M",
    ) -> dict[str, Path]:
        self.warnings = []
        out_dir = Path(output_dir)
        artifacts = self._zo_trainer.export_merged_model(output_dir=out_dir)
        if export_gguf:
            try:
                artifacts["gguf"] = convert_to_gguf(
                    artifacts["merged_hf"],
                    out_dir / "custom-model.gguf",
                    gguf_quant=gguf_quant,
                    warn=self.warnings.append,
                )
            except GGUFExportError as exc:
                self.warnings.append(str(exc))
        return artifacts


def _dtype_kwarg(dtype: Any) -> dict[str, Any]:
    """`dtype=` replaced `torch_dtype=` in transformers 4.56."""
    import transformers
    from packaging.version import Version

    if Version(transformers.__version__) >= Version("4.56.0"):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


class Trainer:
    """High-level CPU fine-tuning orchestrator for Qwen 2.5 / Llama 3 / Mistral."""

    def __init__(self, config: ZeroGPUConfig) -> None:
        self.config = config
        self.model: Any = None
        self.tokenizer: Any = None
        self._zo_trainer: SubspaceZOTrainer | None = None

    def load_tokenizer(self) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name_or_path, trust_remote_code=False)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_model(self) -> None:
        """Load the base model on CPU in the smallest dtype that fits the quantization."""
        import torch
        from transformers import AutoModelForCausalLM

        if self.tokenizer is None:
            self.load_tokenizer()
        # bf16 halves load-time RAM (about 15 GB instead of 30 GB for 7B); target
        # projections are quantized layer by layer and the rest is cast to fp32.
        dtype = torch.float32 if self.config.quantization == "none" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name_or_path,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
            **_dtype_kwarg(dtype),
        )
        self.model.eval()

    def generate_preview(self, prompt: str, max_new_tokens: int = 48) -> str:
        """Greedy-decode a short answer (chat template applied when available)."""
        import torch

        if self.model is None or self.tokenizer is None:
            return ""
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(
                text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=self.config.max_seq_len
            )
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.config.max_seq_len)
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0, inputs["input_ids"].shape[1] :]
        return str(self.tokenizer.decode(generated, skip_special_tokens=True)).strip()

    def run(
        self,
        dataset_path: str | Path,
        val_prompts_path: str | Path | None = None,
        gguf_quant: str = "Q4_K_M",
        step_callback: Callable[[TrainingMetrics], None] | None = None,
        eval_callback: Callable[[list[EvalComparison]], None] | None = None,
        export_gguf: bool = True,
    ) -> TrainResult:
        """Fine-tune, evaluate, export and write `report.html`."""
        from core_engine import SubspaceZOTrainer

        t_start = time.perf_counter()
        val_prompts = load_validation_prompts(val_prompts_path)
        if self.tokenizer is None:
            self.load_tokenizer()
        loader = PackedDatasetLoader(
            dataset_path=dataset_path,
            tokenizer=self.tokenizer,
            max_seq_len=self.config.max_seq_len,
            batch_size=self.config.batch_size,
            seed=self.config.seed,
        )
        if self.model is None:
            self.load_model()

        self._zo_trainer = SubspaceZOTrainer(model=self.model, config=self.config, tokenizer=self.tokenizer)
        # The baseline is taken after quantization (B = 0, adapters are a no-op),
        # so before/after differ only by what training changed.
        comparisons = [
            EvalComparison(prompt=p, before=b, after=b)
            for p, b in zip(val_prompts, (self.generate_preview(p) for p in val_prompts), strict=True)
        ]
        if eval_callback is not None:
            eval_callback(comparisons)

        def _wrapped_step_cb(metrics: TrainingMetrics) -> None:
            if (
                self.config.eval_interval > 0
                and metrics.step % self.config.eval_interval == 0
                and metrics.step < metrics.total_steps
            ):
                for comp in comparisons:
                    comp.after = self.generate_preview(comp.prompt)
                if eval_callback is not None:
                    eval_callback(comparisons)
            if step_callback is not None:
                step_callback(metrics)

        history = self._zo_trainer.train(loader, step_callback=_wrapped_step_cb)
        for comp in comparisons:
            comp.after = self.generate_preview(comp.prompt)
        if eval_callback is not None:
            eval_callback(comparisons)

        exporter = Exporter(self._zo_trainer)
        artifacts = exporter.export(self.config.output_dir, export_gguf=export_gguf, gguf_quant=gguf_quant)

        duration_sec = time.perf_counter() - t_start
        peak_ram_gb = max((m.peak_ram_gb for m in history), default=0.0)
        report_path = generate_html_report(
            ReportData(
                product_name=self.config.product_name,
                model_name=self.config.model_name_or_path,
                dataset_path=str(dataset_path),
                rank=self.config.rank,
                quantization=self.config.quantization,
                steps=self.config.steps,
                duration_sec=duration_sec,
                peak_ram_gb=peak_ram_gb,
                metrics_history=history,
                comparisons=comparisons,
            ),
            output_path=Path(self.config.output_dir) / "report.html",
        )
        artifacts["report"] = report_path
        return TrainResult(
            metrics_history=history,
            artifacts=artifacts,
            report_path=report_path,
            eval_comparisons=comparisons,
            duration_sec=duration_sec,
            peak_ram_gb=peak_ram_gb,
            warnings=list(exporter.warnings),
        )


class Server:
    """Wrapper around the local OpenAI-compatible GGUF server."""

    def __init__(
        self,
        model_path: str | Path,
        host: str = "127.0.0.1",
        port: int = 8000,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.host = host
        self.port = port
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.api_key = api_key

    def start(self) -> None:
        from open_shell.server import run_openai_server

        run_openai_server(
            model_path=self.model_path,
            host=self.host,
            port=self.port,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            api_key=self.api_key,
        )
