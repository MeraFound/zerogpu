# Mera &mdash; Private LLM Fine-Tuning on Any CPU

Version 0.1.0b1 | Python 3.11+ | Rank 8-32 (default 16) | `lora_alpha = 2 * rank`

CPU-only fine-tuning and OpenAI-compatible inference for 3B-8B open-source LLMs
(Qwen 2.5, Llama 3, Mistral) on servers and laptops without a GPU. Plan for 14-22 GB of RAM, depending on model, precision and sequence length.

## Quickstart

1. Request a free Beta key on the portal: <https://your-username.github.io/zerogpu-tune/>
2. Install, activate and train on the machine that holds your data:

```bash
pip install "zerogpu-tune[server]"
zerogpu init --key ZGPU-BETA-XXXXX-XXXXX-XXXXX-XXXXX
zerogpu train --model Qwen/Qwen2.5-7B-Instruct --data dataset.jsonl --steps 500 --output ./output

# After GGUF export (see below)
zerogpu serve --model output/custom-model.gguf --port 8000
```

Activation needs network access once. The server returns a signed token that
keeps the machine licensed offline for 14 days; it is refreshed automatically
when the machine is online during the last three days. In containers, pass a
stable `ZEROGPU_MACHINE_ID`, because every container gets a new hostname.

Datasets can be `.jsonl` or `.csv` with `messages`, `instruction`/`output`,
`prompt`/`completion`, `question`/`answer` or `text` fields. Conversational
records are rendered with the model's own chat template, the same one
`zerogpu serve` applies at inference time.

Use `--rank 8` through `--rank 32` to adjust the adapter size. Use `--no-gguf` to skip conversion.

## Memory footprint (7B model, approximate)

| Component | Backprop fine-tuning (GPU) | Mera (CPU) |
| --- | --- | --- |
| Base weights | 14 GB VRAM (BF16) | 6.5 GB RAM (INT8) or 3.7 GB (INT4) for the projections, plus 4.4 GB for embeddings and LM head |
| Peak while loading | - | about 15 GB (BF16 checkpoint, quantized layer by layer) |
| Activations, adapters, optimizer state | 18-32 GB VRAM | about 1-1.5 GB at 512 tokens, independent of depth |
| GPU memory | 32-48 GB | 0 GB |

## How it works

- `open_shell/` (Perimeter A, Apache-2.0): dataset parser, CLI, SDK, Rich TUI,
  `localhost:8080` web monitor, HTML report, GGUF export and OpenAI-compatible
  server. This is all code that touches your data, so it can be audited.
- `core_engine/` (Perimeter B): ships as a compiled native module
  (`_core_engine`). The `core_engine/__init__.py` in this repository is only a
  loader stub. Training runs under `torch.no_grad()` with no backward pass:
  frozen INT8/INT4 base weights, rank 8-32 adapters on the
  `q/k/v/o/gate/up/down` projections, and an antithetic SPSA (MeZO) estimate
  whose perturbations are regenerated from a seed instead of stored.

The loader looks for `_core_engine<python-extension-suffix>` next to the stub.
With `ZEROGPU_AUTO_FETCH_BINARY=1` it downloads the release asset for your
platform and accepts it only if its SHA-256 matches `ZEROGPU_BINARY_SHA256`
(or the `.sha256` file published with the release).

## GGUF export

On success, `zerogpu train` writes `adapter_weights.safetensors` and a merged
Hugging Face checkpoint (`output/merged_hf`). GGUF conversion uses llama.cpp:

```bash
git clone https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --target llama-quantize
export ZEROGPU_LLAMA_CPP_DIR=$PWD/llama.cpp
```

Without these tools the run still completes and prints how to convert later.
`zerogpu serve` needs `pip install "zerogpu-tune[server]"` (llama-cpp-python).

## Privacy and telemetry

Activation sends the Beta key and a salted hash of the machine ID. After each
run, unless `--no-telemetry`, `ZEROGPU_NO_TELEMETRY=1` or `DO_NOT_TRACK=1` is
set, the CLI sends the machine hash, CPU model, total RAM, model size bucket,
step count, peak RAM and duration. Dataset text, prompts, outputs, model paths
and weights are never sent; see `open_shell/license_client.py`.

## Verification

```bash
pip install -e ".[dev]"
pytest -q
python benchmarks/verify_memory.py --steps 50 --ram-limit 4.0
```

The benchmark needs the compiled core in `core_engine/`. It checks that every
step runs without autograd, that probes restore the adapters bit-exactly, that
held-out loss decreases, that peak RSS stays under the limit, and that the
merged model reproduces the adapter model.

## License

The open shell and tooling are licensed under Apache-2.0 (`LICENSE`). The
compiled compute core is distributed under the terms in `LICENSE-CORE.md`.
