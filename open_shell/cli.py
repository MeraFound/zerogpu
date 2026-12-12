"""Command-line interface for Mera (Perimeter A)."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from open_shell.license_client import (
    DEFAULT_LICENSE_SERVER,
    MODEL_TIERS,
    LicenseError,
    activate_key,
    ensure_license,
    inspect_hardware,
    send_run_telemetry,
    telemetry_disabled,
)
from open_shell.settings import SETTINGS

KEY_EXAMPLE = "ZGPU-BETA-XXXXX-XXXXX-XXXXX-XXXXX"
PORTAL_URL = "https://your-username.github.io/zerogpu-tune/"

app = typer.Typer(
    name="zerogpu",
    help=(
        f"{SETTINGS.name} {SETTINGS.version} | Private AI on Any CPU | "
        f"{SETTINGS.model_size_b[0]}B-{SETTINGS.model_size_b[1]}B models, "
        f"estimated {SETTINGS.estimated_ram_gb[0]}-{SETTINGS.estimated_ram_gb[1]} GB RAM."
    ),
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"{SETTINGS.name} {SETTINGS.version}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    """Mera command group."""


def _infer_model_tier(model_name: str) -> str:
    """Map a model ID to a coarse size bucket; anything unknown is CUSTOM."""
    match = re.search(r"(?<![\d.x])(\d+(?:\.\d+)?)b(?![a-z\d])", model_name.lower())
    if match:
        tier = f"{match.group(1)}B"
        if tier in MODEL_TIERS:
            return tier
    return "CUSTOM"


def _fmt_ts(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=UTC).strftime("%Y-%m-%d %H:%M UTC")


@app.command()
def init(
    key: Optional[str] = typer.Option(
        None, "--key", envvar="ZEROGPU_KEY", help="Free Beta license key (or set ZEROGPU_KEY)."
    ),
    license_url: str = typer.Option(DEFAULT_LICENSE_SERVER, "--license-url", help="Licensing server base URL."),
) -> None:
    """Inspect CPU/RAM hardware and activate a Beta license key."""
    hw = inspect_hardware()
    console.print(
        Panel(
            f"[bold]CPU:[/] {hw.cpu_model} ({hw.cpu_cores_logical} logical / "
            f"{hw.cpu_cores_physical} physical cores)\n"
            f"[bold]SIMD:[/] {hw.simd_features}\n"
            f"[bold]System RAM:[/] {hw.ram_total_gb:.2f} GB\n"
            f"[bold]GPU:[/] [green]{hw.gpu_status}[/]",
            title="Mera Hardware Check",
            border_style="cyan",
        )
    )
    beta_key = key or typer.prompt(f"Beta key (e.g. {KEY_EXAMPLE}; get one at {PORTAL_URL})", hide_input=True)
    try:
        payload = activate_key(beta_key, license_url=license_url)
    except LicenseError as exc:
        console.print(f"[bold red]License activation failed:[/] {exc}")
        raise typer.Exit(code=1) from None
    console.print(
        f"[bold green]Activated.[/] Signed offline token valid until {_fmt_ts(payload['expires_at'])}; "
        "no network access is needed until then."
    )


@app.command()
def train(
    model: str = typer.Option(..., "--model", help="Hugging Face model ID or local path."),
    data: Path = typer.Option(..., "--data", help="Path to dataset.jsonl or dataset.csv."),
    val_prompts: Optional[Path] = typer.Option(
        None, "--val-prompts", help="Optional file with 1-3 prompts for before/after evaluation."
    ),
    rank: int = typer.Option(
        SETTINGS.rank, "--rank", min=8, max=32, help="Low-rank adapter rank (8-32), lora_alpha = 2 * rank."
    ),
    steps: int = typer.Option(500, "--steps", min=1, help="Number of training steps."),
    max_seq_len: int = typer.Option(512, "--max-seq-len", min=16, max=8192, help="Tokens per packed sample."),
    ram_limit: Optional[float] = typer.Option(
        None, "--ram-limit", min=0.1, help="Soft RSS limit in GB (triggers garbage collection)."
    ),
    output: Path = typer.Option(Path("./output"), "--output", help="Output directory."),
    quantization: str = typer.Option(
        SETTINGS.quantization, "--quantization", help="Base weight precision: int8, int4 or none."
    ),
    gguf_quant: str = typer.Option(SETTINGS.gguf_quant, "--gguf-quant", help="GGUF export type."),
    no_gguf: bool = typer.Option(False, "--no-gguf", help="Skip GGUF conversion."),
    lr: float = typer.Option(1e-3, "--lr", min=1e-7, help="Peak learning rate."),
    batch_size: int = typer.Option(1, "--batch-size", min=1, help="Training batch size."),
    n_perturbations: int = typer.Option(2, "--n-perturbations", min=1, help="Random ZO directions per step."),
    web_port: int = typer.Option(SETTINGS.web_monitor_port, "--web-port", min=1, max=65535, help="Web monitor port."),
    no_web: bool = typer.Option(False, "--no-web", help="Disable the localhost web monitor."),
    no_telemetry: bool = typer.Option(False, "--no-telemetry", help="Disable anonymized run telemetry."),
    license_url: Optional[str] = typer.Option(None, "--license-url", help="Licensing server base URL."),
) -> None:
    """Fine-tune a 3B-8B LLM on CPU with subspace zeroth-order optimization."""
    try:
        ensure_license(license_url)
    except LicenseError as exc:
        console.print(f"[bold red]License check failed:[/] {exc}")
        raise typer.Exit(code=1) from None

    if not math.isfinite(lr) or (ram_limit is not None and not math.isfinite(ram_limit)):
        raise typer.BadParameter("Learning rate and RAM limit must be finite.")
    if quantization not in ("int8", "int4", "none"):
        console.print(f"[red]Invalid --quantization '{quantization}'. Use int8, int4 or none.[/]")
        raise typer.Exit(code=2)
    if not data.is_file():
        console.print(f"[red]Dataset not found: {data}[/]")
        raise typer.Exit(code=2)

    try:
        from core_engine import ZeroGPUConfig
        from open_shell.sdk import Trainer
        from open_shell.tui_dashboard import TrainingDashboard
    except ImportError as exc:
        console.print(f"[bold red]Compute core unavailable:[/] {exc}")
        raise typer.Exit(code=1) from None

    try:
        config = ZeroGPUConfig(
            model_name_or_path=model,
            rank=rank,
            lora_alpha=float(2 * rank),
            steps=steps,
            learning_rate=lr,
            min_learning_rate=min(1e-5, lr),
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            n_perturbations=n_perturbations,
            quantization=quantization,
            ram_limit_gb=ram_limit,
            output_dir=str(output),
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=2) from None

    trainer = Trainer(config=config)
    try:
        with TrainingDashboard(
            model_name=model, total_steps=steps, enable_web=not no_web, web_port=web_port
        ) as dashboard:
            result = trainer.run(
                dataset_path=data,
                val_prompts_path=val_prompts,
                gguf_quant=gguf_quant,
                step_callback=dashboard.update_metrics,
                eval_callback=dashboard.update_eval,
                export_gguf=not no_gguf,
            )
    except KeyboardInterrupt:
        console.print("[yellow]Training interrupted.[/]")
        raise typer.Exit(code=130) from None
    except (RuntimeError, ValueError, OSError) as exc:
        console.print(f"[bold red]Training failed:[/] {exc}")
        raise typer.Exit(code=1) from None

    sent = send_run_telemetry(
        model_tier=_infer_model_tier(model),
        steps=steps,
        peak_ram_gb=result.peak_ram_gb,
        duration_sec=result.duration_sec,
        no_telemetry=no_telemetry,
        license_url=license_url or DEFAULT_LICENSE_SERVER,
    )
    telemetry_state = (
        "sent (anonymized)"
        if sent
        else ("disabled" if telemetry_disabled(no_telemetry) else "not sent (server unreachable)")
    )
    console.print(
        Panel(
            f"[bold green]Training complete[/]\n"
            f"Peak RAM  : {result.peak_ram_gb:.2f} GB (VRAM: 0.0 GB)\n"
            f"Duration  : {result.duration_sec:.1f}s\n"
            f"Adapters  : {result.artifacts.get('adapters')}\n"
            f"Merged HF : {result.artifacts.get('merged_hf')}\n"
            f"GGUF      : {result.artifacts.get('gguf', 'not exported')}\n"
            f"Report    : {result.report_path}\n"
            f"Telemetry : {telemetry_state}",
            title="Mera Output Artifacts",
            border_style="green",
        )
    )
    for warning in result.warnings:
        console.print(f"[yellow]Warning:[/] {warning}")


@app.command()
def serve(
    model: Path = typer.Option(Path("output/custom-model.gguf"), "--model", help="Path to a .gguf model."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(SETTINGS.serve_port, "--port", min=1, max=65535, help="Server port."),
    n_ctx: int = typer.Option(4096, "--n-ctx", min=256, help="Context window size."),
    n_threads: Optional[int] = typer.Option(None, "--n-threads", min=1, help="CPU thread count."),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="ZEROGPU_API_KEY", help="Require this Bearer token on /v1 routes."
    ),
) -> None:
    """Start a local OpenAI-compatible inference server on CPU."""
    from open_shell.sdk import Server

    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        console.print(f"[yellow]Warning:[/] binding to {host} without --api-key exposes the API to the network.")
    console.print(f"[bold cyan]Starting Mera server[/] on http://{host}:{port} (model: {model}, GPU: none)")
    try:
        Server(model_path=model, host=host, port=port, n_ctx=n_ctx, n_threads=n_threads, api_key=api_key).start()
    except (OSError, RuntimeError, ValueError) as exc:
        console.print(f"[bold red]Cannot start server:[/] {exc}")
        raise typer.Exit(code=1) from None


if __name__ == "__main__":
    app()
