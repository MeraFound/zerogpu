# Mera — CPU LLM Fine-Tuning & Memory Verification Engine

Version 0.1.0b1 | Python 3.11+ | Rank 8–32 (default 16) | `lora_alpha = 2 * rank`

CPU-only fine-tuning and OpenAI-compatible inference for 3B–8B open-source LLMs (Qwen 2.5, Llama 3, Mistral) on servers and laptops without a GPU. Plan for 14–22 GB of RAM, depending on model, precision, and sequence length.

Project overview & benchmark documentation: <https://merafound.github.io/zerogpu/>

## Quickstart

Clone the repository, install dependencies, and run fine-tuning locally on CPU:

```bash
git clone https://github.com/MeraFound/zerogpu.git
cd zerogpu
pip install -e ".[server]"

zerogpu train --model Qwen/Qwen2.5-7B-Instruct --data dataset.jsonl --steps 500 --output ./output

# After GGUF export (see below)
zerogpu serve --model output/custom-model.gguf --port 8000
```

Datasets can be `.jsonl` or `.csv` with `messages`, `instruction`/`output`, `prompt`/`completion`, `question`/`answer`, or `text` fields. Conversational records are rendered with the model's own chat template—the same template `zerogpu serve` applies at inference time.

Use `--rank 8` through `--rank 32` to adjust the adapter size. Use `--no-gguf` to skip conversion.

## Memory Footprint (7B Model, Approximate)

| Component | Backprop Fine-Tuning (GPU) | Mera (CPU) |
| --- | --- | --- |
| Base weights | 14 GB VRAM (BF16) | 6.5 GB RAM (INT8) or 3.7 GB (INT4) for projections, plus 4.4 GB for embeddings and LM head |
| Peak while loading | — | ~15 GB (BF16 checkpoint, quantized layer by layer) |
| Activations, adapters, optimizer state | 18–32 GB VRAM | ~1–1.5 GB at 512 tokens, independent of depth |
| GPU memory | 32–48 GB | 0 GB |

## How It Works

- **`open_shell/` (Apache-2.0):** Dataset parser, CLI, Python SDK, Rich TUI, `localhost:8080` web monitor, HTML evaluation report generator, GGUF exporter, and OpenAI-compatible server. All data-handling pipelines are fully transparent and auditable.
- **`core_engine/`:** Memory-bounded forward-only execution routines running under `torch.no_grad()` with no backward pass—combining frozen INT8/INT4 base weights, rank 8–32 adapters on the `q/k/v/o/gate/up/down` projections, and an antithetic SPSA (MeZO) zeroth-order gradient estimate whose perturbations are regenerated deterministically from a seed rather than stored in memory.

If using a precompiled native extension (`_core_engine<python-extension-suffix>`), setting `ZEROGPU_AUTO_FETCH_BINARY=1` fetches the release asset for your platform and verifies its SHA-256 digest against `ZEROGPU_BINARY_SHA256` (or the release `.sha256` checksum).

## GGUF Export

On completion, `zerogpu train` writes `adapter_weights.safetensors` and a merged Hugging Face checkpoint (`output/merged_hf`). GGUF conversion uses `llama.cpp`:

```bash
git clone https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --target llama-quantize
export ZEROGPU_LLAMA_CPP_DIR=$PWD/llama.cpp
```

Without `llama.cpp` configured, training still completes and prints instructions for offline conversion. `zerogpu serve` requires `llama-cpp-python` (`pip install -e ".[server]"`).

## Verification & Benchmarks

```bash
pip install -e ".[dev]"
pytest -q
python benchmarks/verify_memory.py --steps 50 --ram-limit 4.0
```

The verification suite checks that every optimization step runs without autograd, that antithetic probes restore adapter weights bit-exactly, that held-out loss decreases, that peak RSS stays below the configured RAM ceiling, and that the merged checkpoint reproduces the adapter model outputs.

## Telemetry Controls

Local runs never transmit dataset text, prompts, outputs, model paths, or weights. Optional anonymous hardware/step metrics can be completely disabled via `--no-telemetry`, `ZEROGPU_NO_TELEMETRY=1`, or `DO_NOT_TRACK=1` (see `open_shell/license_client.py`).

## License

The open shell and tooling are licensed under Apache-2.0 (`LICENSE`). The compute core terms are specified in `LICENSE-CORE.md`.
