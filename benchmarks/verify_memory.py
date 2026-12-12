"""CPU memory, correctness and convergence benchmark for the Mera core.

Checks performed:
  * every training step runs with autograd disabled and no tensor gets a .grad
  * a +eps / -eps probe restores the adapters bit-exactly
  * cross-entropy on a fixed held-out batch decreases by --min-drop percent
  * peak RSS stays under --ram-limit
  * the merged dense model reproduces the adapter model's logits
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    # Appended, not prepended: a compiled core on PYTHONPATH takes precedence.
    sys.path.append(str(REPO_ROOT))

from core_engine import SubspaceZOTrainer, TrainingMetrics, ZeroGPUConfig  # noqa: E402

TEMPLATES = [
    ("Summarize the CPU optimization rule.", "Keep activations out of autograd and perturb only low-rank adapters."),
    (
        "What hardware does Mera require?",
        "A standard x86_64 or Apple Silicon CPU with an estimated 14 to 22 GB of RAM.",
    ),
    (
        "How does Subspace ZO save memory?",
        "It regenerates perturbations from an integer seed with no gradient buffers.",
    ),
    ("Where are adapters attached?", "To q_proj, k_proj, v_proj, o_proj and the MLP gate, up and down projections."),
    (
        "What output artifacts are exported?",
        "adapter_weights.safetensors, a merged checkpoint, custom-model.gguf and report.html.",
    ),
]


def build_synthetic_jsonl(path: Path, num_samples: int = 50) -> list[dict[str, str]]:
    """Write deterministic instruction-tuning records and return them."""
    records = []
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(num_samples):
            prompt, response = TEMPLATES[i % len(TEMPLATES)]
            row = {"instruction": f"[{i}] {prompt}", "output": response}
            records.append(row)
            fh.write(json.dumps(row) + "\n")
    return records


class TinyLlamaBlock(nn.Module):
    """Minimal decoder block that uses the Llama/Qwen projection names."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.o_proj(self.v_proj(h) + 0.1 * self.q_proj(h) + 0.1 * self.k_proj(h))
        h2 = self.norm2(x)
        return x + self.down_proj(nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2))


class CausalLMOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class TinyCausalLM(nn.Module):
    """Small causal LM with Qwen/Llama module naming, for dependency-free CI."""

    def __init__(
        self, vocab_size: int = 256, hidden_size: int = 128, intermediate_size: int = 256, num_layers: int = 4
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([TinyLlamaBlock(hidden_size, intermediate_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False
    ) -> CausalLMOutput:
        del attention_mask, use_cache
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return CausalLMOutput(self.lm_head(self.norm(x)))


def encode_byte_level(
    records: list[dict[str, str]], seq_len: int = 64, batch_size: int = 5
) -> list[dict[str, torch.Tensor]]:
    """Byte-level tokenization (vocab 256, pad 0 masked out of the loss)."""
    encoded = []
    for row in records:
        ids = list(f"Q: {row['instruction']}\nA: {row['output']}\n".encode()[:seq_len])
        encoded.append(torch.tensor(ids + [0] * (seq_len - len(ids)), dtype=torch.long))
    batches = []
    for i in range(0, len(encoded), batch_size):
        chunk = torch.stack(encoded[i : i + batch_size], dim=0)
        mask = (chunk != 0).long()
        batches.append({"input_ids": chunk, "attention_mask": mask, "labels": chunk.masked_fill(mask == 0, -100)})
    return batches


def encode_hf(
    tokenizer: Any, records: list[dict[str, str]], seq_len: int = 64, batch_size: int = 2
) -> list[dict[str, torch.Tensor]]:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    batches = []
    for i in range(0, len(records), batch_size):
        texts = [f"Q: {r['instruction']}\nA: {r['output']}" for r in records[i : i + batch_size]]
        enc = tokenizer(texts, truncation=True, max_length=seq_len, padding="max_length", return_tensors="pt")
        enc["labels"] = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        batches.append(dict(enc))
    return batches


def core_origin() -> str:
    native = sys.modules.get("_core_engine")
    if native is not None and hasattr(native, "__compiled__"):
        return f"compiled ({native.__compiled__.extension_filename})"
    return f"Python sources ({sys.modules['core_engine'].__file__})"


def run_benchmark(
    model_id: str | None = None,
    steps: int = 50,
    ram_limit_gb: float = 4.0,
    min_drop_pct: float = 2.0,
    require_compiled: bool = False,
) -> None:
    print("=== Mera memory, correctness and convergence check ===")
    print(f"Hardware: CPU ({psutil.cpu_count(logical=True)} cores) | GPU: none | core: {core_origin()}")
    if require_compiled:
        assert core_origin().startswith("compiled"), "--require-compiled set but the core was loaded from sources"
    torch.manual_seed(0)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        records = build_synthetic_jsonl(tmp / "synthetic_50.jsonl", num_samples=55)
        train_records, eval_records = records[:50], records[50:]
        if model_id is not None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id)
            batches = encode_hf(tokenizer, train_records)
            eval_batch = encode_hf(tokenizer, eval_records, batch_size=len(eval_records))[0]
        else:
            tokenizer = None
            model = TinyCausalLM()
            batches = encode_byte_level(train_records)
            eval_batch = encode_byte_level(eval_records, batch_size=len(eval_records))[0]

        config = ZeroGPUConfig(
            model_name_or_path=model_id or "tiny-llama-cpu-ci",
            rank=8,
            lora_alpha=16.0,
            steps=steps,
            learning_rate=2e-2,
            min_learning_rate=2e-3,
            warmup_steps=5,
            epsilon=1e-3,
            n_perturbations=4,
            quantization="int8",
            use_dfa=True,
            dfa_lambda=0.05,
            ram_limit_gb=ram_limit_gb,
            output_dir=str(tmp / "output"),
            seed=42,
        )
        trainer = SubspaceZOTrainer(model=model, config=config, tokenizer=tokenizer)
        print(
            f"Trainable adapter parameters: {trainer.adapter_parameter_count():,} | base: {config.quantization.upper()}"
        )

        before = [p.detach().clone() for p in trainer.adapter_params]
        for seed in range(1, 21):
            trainer.probe(eval_batch, seed)
        assert all(torch.equal(a, b) for a, b in zip(before, trainer.adapter_params, strict=True)), (
            "Probe rollback is not exact"
        )
        print("Rollback: 20 +eps/-eps probes restored the adapters bit-exactly")

        eval_before = trainer.evaluate(eval_batch)[1]
        grad_enabled: list[bool] = []

        def on_step(m: TrainingMetrics) -> None:
            grad_enabled.append(torch.is_grad_enabled())
            if m.step == 1 or m.step % 10 == 0 or m.step == m.total_steps:
                print(
                    f"Step {m.step:03d}/{m.total_steps} | loss {m.loss:.4f} "
                    f"(CE {m.ce_loss:.4f}, DFA {m.dfa_loss:.4f}) | "
                    f"RSS {m.ram_used_gb:.3f} GB (peak {m.peak_ram_gb:.3f}) | VRAM {m.vram_used_gb:.1f} GB"
                )

        history = trainer.train(batches, step_callback=on_step)
        eval_after = trainer.evaluate(eval_batch)[1]
        drop_pct = (eval_before - eval_after) / eval_before * 100.0
        peak_rss_gb = max(m.peak_ram_gb for m in history)

        assert not any(grad_enabled), "Autograd was enabled during a training step"
        assert all(p.grad is None and not p.requires_grad for p in trainer.model.parameters()), (
            "A parameter has autograd state"
        )

        probe_ids = eval_batch["input_ids"][:1]
        with torch.no_grad():
            adapter_logits = trainer.model(input_ids=probe_ids).logits.clone()
        artifacts = trainer.export_merged_model(tmp / "output")
        with torch.no_grad():
            merged_logits = trainer.model(input_ids=probe_ids).logits
        merge_err = (merged_logits - adapter_logits).abs().max().item() / adapter_logits.abs().max().item()

        print("\n--- Summary ---")
        print(
            f"Held-out CE  : {eval_before:.4f} -> {eval_after:.4f} "
            f"({drop_pct:.2f}% lower, required >= {min_drop_pct:.2f}%)"
        )
        print(f"Peak RSS     : {peak_rss_gb:.3f} GB (limit {ram_limit_gb:.2f} GB)")
        print(f"Merge error  : {merge_err:.2e} (max relative logit difference)")
        print(f"Adapters     : {artifacts['adapters'].name} ({artifacts['adapters'].stat().st_size} B)")
        print(f"Merged model : {artifacts['merged_hf']}")

        assert drop_pct >= min_drop_pct, f"Held-out CE fell by {drop_pct:.2f}%, expected >= {min_drop_pct:.2f}%"
        assert peak_rss_gb <= ram_limit_gb, f"Peak RSS {peak_rss_gb:.3f} GB exceeded {ram_limit_gb:.2f} GB"
        assert merge_err < 1e-4, f"Merged model diverges from the adapter model ({merge_err:.2e})"
        assert artifacts["adapters"].is_file(), "adapter_weights.safetensors missing"
        assert any(artifacts["merged_hf"].iterdir()), "merged checkpoint missing"
        print("PASS: all Mera core assertions succeeded.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Mera CPU memory and convergence.")
    parser.add_argument("--model", type=str, default=None, help="Optional Hugging Face model ID.")
    parser.add_argument("--steps", type=int, default=50, help="Number of training steps.")
    parser.add_argument("--ram-limit", type=float, default=4.0, help="Max allowed peak RSS in GB.")
    parser.add_argument("--min-drop", type=float, default=2.0, help="Required held-out CE reduction in percent.")
    parser.add_argument("--require-compiled", action="store_true", help="Fail unless the compiled core is loaded.")
    args = parser.parse_args()
    run_benchmark(args.model, args.steps, args.ram_limit, args.min_drop, args.require_compiled)


if __name__ == "__main__":
    main()
