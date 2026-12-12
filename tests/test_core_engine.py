"""Compute-core tests (skipped when only the mock core is available)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from conftest import REAL_CORE

pytestmark = pytest.mark.skipif(not REAL_CORE, reason="compiled compute core not installed")

if REAL_CORE:
    from core_engine import (
        LowRankAdapterLinear,
        PerturbationRecord,
        QuantizedLinearCPU,
        SubspaceZOTrainer,
        ZeroGPUConfig,
    )


class Block(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=True)
        self.down_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down_proj(torch.tanh(self.q_proj(x)))


class Tiny(nn.Module):
    def __init__(self, vocab: int = 40, d: int = 12, layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([Block(d) for _ in range(layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h)
        return (self.lm_head(h),)


def _batch(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 40, (2, 10), generator=g)
    mask = torch.ones_like(ids)
    mask[1, 7:] = 0
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


def _trainer(**kw) -> SubspaceZOTrainer:
    torch.manual_seed(0)
    cfg = dict(rank=8, lora_alpha=16.0, steps=5, quantization="none", use_dfa=False, warmup_steps=0, n_perturbations=1)
    cfg.update(kw)
    return SubspaceZOTrainer(Tiny(), ZeroGPUConfig(**cfg))


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="rank"):
        ZeroGPUConfig(rank=0)
    with pytest.raises(ValueError, match="int4_group_size"):
        ZeroGPUConfig(int4_group_size=3)
    with pytest.raises(ValueError, match="min_learning_rate"):
        ZeroGPUConfig(learning_rate=1e-6, min_learning_rate=1e-5)


def test_training_runs_without_autograd() -> None:
    tr = _trainer(use_dfa=True, quantization="int8")
    flags: list[bool] = []
    tr.train([_batch()], step_callback=lambda m: flags.append(torch.is_grad_enabled()))
    assert flags == [False] * 5
    assert all(p.grad is None and not p.requires_grad for p in tr.model.parameters())


@pytest.mark.parametrize("exact", [True, False])
def test_probe_rollback(exact: bool) -> None:
    tr = _trainer(exact_rollback=exact)
    g = torch.Generator().manual_seed(3)
    for p in tr.adapter_params:
        p.data.add_(torch.randn(p.shape, generator=g))
    before = [p.clone() for p in tr.adapter_params]
    for seed in range(200):
        tr.probe(_batch(), seed)
    drift = max((a - b).abs().max().item() for a, b in zip(before, tr.adapter_params, strict=True))
    if exact:
        assert drift == 0.0
    else:
        assert drift < 1e-5


def test_probe_restores_after_exception() -> None:
    tr = _trainer()
    before = [p.clone() for p in tr.adapter_params]
    with pytest.raises(KeyError):
        tr.probe({"wrong": torch.zeros(1)}, seed=1)
    assert all(torch.equal(a, b) for a, b in zip(before, tr.adapter_params, strict=True))


def test_spsa_estimate_matches_finite_differences() -> None:
    """Average of seed-reconstructed SPSA estimates vs coordinate-wise central differences."""
    tr = _trainer(rank=8)
    g = torch.Generator().manual_seed(5)
    for p in tr.adapter_params:
        p.data.add_(torch.randn(p.shape, generator=g) * 0.3)
    batch = _batch()
    h = 1e-3
    fd = []
    for p in tr.adapter_params:
        flat = p.data.view(-1)
        for i in range(flat.numel()):
            orig = flat[i].item()
            flat[i] = orig + h
            lp = tr.evaluate(batch)[1]
            flat[i] = orig - h
            lm = tr.evaluate(batch)[1]
            flat[i] = orig
            fd.append((lp - lm) / (2 * h))
    fd_vec = torch.tensor(fd)
    records = []
    for seed in range(1, 1501):
        (lp, _, _), (lm, _, _) = tr.probe(batch, seed)
        records.append(PerturbationRecord(seed, (lp - lm) / (2 * tr.config.epsilon)))
    est = torch.cat(
        [
            tr.perturbator.accumulate_grad_for_param(p.shape, p.device, p.dtype, i, records).view(-1)
            for i, p in enumerate(tr.adapter_params)
        ]
    )
    cos = torch.nn.functional.cosine_similarity(est, fd_vec, dim=0).item()
    expected = math.sqrt(1500 / (1500 + fd_vec.numel()))
    assert cos > expected - 0.08, (cos, expected)


def test_nonfinite_probes_are_skipped() -> None:
    tr = _trainer()
    before = [p.clone() for p in tr.adapter_params]
    tr._forward_loss = lambda batch: (float("nan"), float("nan"), 0.0)
    m = tr.train_step(_batch(), step_idx=0)
    assert m.skipped_probes == 1 and math.isnan(m.loss)
    assert all(torch.equal(a, b) for a, b in zip(before, tr.adapter_params, strict=True))


@pytest.mark.parametrize("mode", ["int8", "int4"])
def test_quantization_error_bounded(mode: str) -> None:
    torch.manual_seed(0)
    lin = nn.Linear(70, 9, bias=True)
    q = QuantizedLinearCPU(lin, mode=mode, group_size=16)
    w = lin.weight.detach()
    err = (q.dequantize_weight() - w).abs().max().item()
    assert err <= w.abs().max().item() / (127.0 if mode == "int8" else 7.0) / 2 + 1e-6
    x = torch.randn(4, 70)
    assert q(x).shape == (4, 9)


def test_merge_matches_adapter_forward_and_restores_dtype(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = Tiny().to(torch.bfloat16)
    tr = SubspaceZOTrainer(model, ZeroGPUConfig(rank=8, lora_alpha=16.0, steps=3, quantization="int8", warmup_steps=0))
    assert all(p.dtype == torch.float32 for p in tr.model.parameters() if p.is_floating_point())
    tr.train([_batch()])
    ids = _batch()["input_ids"]
    with torch.no_grad():
        ref = tr.model(ids)[0].clone()
    path = tr.save_adapters(tmp_path / "a.safetensors")
    tr.merge_and_unload()
    assert all(p.dtype == torch.bfloat16 for p in tr.model.parameters())
    with torch.no_grad():
        merged = tr.model.to(torch.float32)(ids)[0]
    assert (merged - ref).abs().max().item() < 5e-2
    with pytest.raises(RuntimeError, match="merged"):
        tr.train_step(_batch(), 0)

    tr2 = _trainer(quantization="int8", rank=8)
    assert tr2.load_adapters(path) == 8
    tr3 = _trainer(quantization="int8", rank=9, lora_alpha=18.0)
    with pytest.raises(ValueError, match="Shape mismatch"):
        tr3.load_adapters(path)


def test_empty_dataloader() -> None:
    with pytest.raises(ValueError, match="no batches"):
        _trainer().train([])


def test_adapter_starts_as_identity() -> None:
    lin = nn.Linear(6, 5)
    ad = LowRankAdapterLinear(lin, 6, 5, rank=2)
    x = torch.randn(3, 6)
    assert torch.allclose(ad(x), lin(x))


@pytest.mark.parametrize("rank", [7, 33, 8.5])
def test_rank_bounds(rank):
    with pytest.raises(ValueError, match="rank"):
        ZeroGPUConfig(rank=rank)


def test_alpha_default_and_validation():
    assert ZeroGPUConfig(rank=32).lora_alpha == 64
    with pytest.raises(ValueError, match="lora_alpha"):
        ZeroGPUConfig(rank=16, lora_alpha=16)


@pytest.mark.parametrize("name", ["learning_rate", "epsilon", "ram_limit_gb", "grad_clip"])
def test_infinite_config(name):
    with pytest.raises(ValueError, match=name):
        ZeroGPUConfig(**{name: math.inf})


def test_partial_probe_failure_restores_snapshot(monkeypatch):
    trainer = _trainer()
    before = [p.clone() for p in trainer.adapter_params]

    def fail(params, bases, seed, scale):
        params[0].add_(1)
        raise RuntimeError("interrupted perturbation")

    monkeypatch.setattr(trainer.perturbator, "perturb_from_base", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        trainer.probe(_batch(), 42)
    assert all(torch.equal(p, q) for p, q in zip(before, trainer.adapter_params, strict=True))


def test_dfa_ignores_fully_masked_rows():
    trainer = _trainer(use_dfa=True)
    batch = _batch()
    batch["labels"][1].fill_(-100)
    single = {k: v[:1] for k, v in batch.items()}
    assert trainer.evaluate(batch) == pytest.approx(trainer.evaluate(single), abs=1e-6)


def test_invalid_adapter_load_is_atomic(tmp_path):
    trainer = _trainer()
    before = [p.clone() for p in trainer.adapter_params]
    path = tmp_path / "state.pt"
    name = next(iter(trainer.adapters))
    torch.save(
        {name + ".lora_A": torch.ones_like(before[0]), name + ".lora_B": torch.full_like(before[1], math.inf)}, path
    )
    with pytest.raises(ValueError, match="finite"):
        trainer.load_adapters(path)
    assert all(torch.equal(p, q) for p, q in zip(before, trainer.adapter_params, strict=True))
