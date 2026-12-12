"""Standalone HTML training report (Perimeter A).

The report is a single file with inline CSS and an inline SVG chart. A strict
Content-Security-Policy blocks every network request, so opening it on an
air-gapped host never contacts an external server.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from core_engine import TrainingMetrics


@dataclass
class EvalComparison:
    """Validation prompt response before and after fine-tuning."""

    prompt: str
    before: str
    after: str


@dataclass
class ReportData:
    """Data payload required to render `report.html`."""

    product_name: str
    model_name: str
    dataset_path: str
    rank: int
    quantization: str
    steps: int
    duration_sec: float
    peak_ram_gb: float
    metrics_history: list[TrainingMetrics]
    comparisons: list[EvalComparison]


def _finite_losses(history: Sequence[TrainingMetrics]) -> list[tuple[int, float]]:
    return [(m.step, float(m.loss)) for m in history if math.isfinite(float(m.loss))]


def _build_loss_svg(history: Sequence[TrainingMetrics], width: int = 760, height: int = 240) -> str:
    points_data = _finite_losses(history)
    if not points_data:
        return "<p>No finite training loss values were recorded.</p>"

    losses = [loss for _, loss in points_data]
    min_l, max_l = min(losses), max(losses)
    span = max(1e-6, max_l - min_l)
    pad_x, pad_y = 54, 24
    plot_w = width - 2 * pad_x
    plot_h = height - 2 * pad_y
    n = len(losses)
    points = " ".join(
        f"{pad_x + (i / max(1, n - 1)) * plot_w:.1f},{pad_y + (1.0 - (v - min_l) / span) * plot_h:.1f}"
        for i, v in enumerate(losses)
    )
    text_style = 'fill="#94a3b8" font-size="11" font-family="monospace"'
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img" '
        f'aria-label="Training loss curve" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#0b1220;border-radius:8px;">'
        f'<line x1="{pad_x}" y1="{pad_y}" x2="{pad_x}" y2="{height - pad_y}" stroke="#334155"/>'
        f'<line x1="{pad_x}" y1="{height - pad_y}" x2="{width - pad_x}" y2="{height - pad_y}" stroke="#334155"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{points}"/>'
        f'<text x="8" y="{pad_y + 4}" {text_style}>{max_l:.3f}</text>'
        f'<text x="8" y="{height - pad_y}" {text_style}>{min_l:.3f}</text>'
        f'<text x="{pad_x}" y="{height - 6}" {text_style}>Step {points_data[0][0]}</text>'
        f'<text x="{width - pad_x - 60}" y="{height - 6}" {text_style}>Step {points_data[-1][0]}</text>'
        f"</svg>"
    )


def generate_html_report(data: ReportData, output_path: str | Path) -> Path:
    """Write a standalone, network-free `report.html` to `output_path`."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    esc = html.escape

    finite = _finite_losses(data.metrics_history)
    if finite:
        init_loss, final_loss = finite[0][1], finite[-1][1]
        delta = (init_loss - final_loss) / abs(init_loss) * 100.0 if init_loss else 0.0
        loss_card = f"{init_loss:.3f} &rarr; {final_loss:.3f} ({delta:+.1f}%)"
    else:
        loss_card = "n/a"
    skipped = sum(int(getattr(m, "skipped_probes", 0)) for m in data.metrics_history)
    steps_done = len(data.metrics_history)
    sec_per_step = data.duration_sec / steps_done if steps_done else 0.0
    cpu_cores = psutil.cpu_count(logical=True) or 1

    eval_rows = "\n".join(
        f"<tr><td>{esc(c.prompt)}</td><td><pre>{esc(c.before)}</pre></td><td><pre>{esc(c.after)}</pre></td></tr>"
        for c in data.comparisons
    )
    config_rows = "\n".join(
        f"<tr><th>{esc(label)}</th><td>{esc(value)}</td></tr>"
        for label, value in (
            ("Base model", data.model_name),
            ("Dataset file", Path(data.dataset_path).name),
            ("Adapter rank", str(data.rank)),
            ("Base precision", data.quantization.upper()),
            ("Steps", f"{steps_done} / {data.steps}"),
            ("CPU cores", str(cpu_cores)),
            ("Skipped non-finite probes", str(skipped)),
        )
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:" />
  <title>{esc(data.product_name)} Training Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 32px; line-height: 1.5; }}
    .container {{ max-width: 980px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 24px; }}
    .badge {{ background: #064e3b; color: #34d399; padding: 6px 12px; border-radius: 999px; font-weight: 600; font-size: 13px; white-space: nowrap; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
    .label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }}
    .val {{ font-size: 22px; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; margin-top: 12px; }}
    th, td {{ border: 1px solid #334155; padding: 12px; text-align: left; vertical-align: top; }}
    th {{ background: #0b1220; color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
    pre {{ white-space: pre-wrap; margin: 0; font-family: ui-monospace, monospace; font-size: 12px; color: #cbd5e1; }}
    h2 {{ font-size: 18px; margin-top: 28px; margin-bottom: 10px; color: #f8fafc; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 style="margin:0;font-size:24px;">{esc(data.product_name)} - Training Report</h1>
        <div style="color:#94a3b8;font-size:14px;">Model: {esc(data.model_name)} | Rank: {data.rank} | Precision: {esc(data.quantization.upper())}</div>
      </div>
      <span class="badge">CPU-only run (VRAM: 0.0 GB)</span>
    </div>

    <div class="grid">
      <div class="card"><div class="label">Training Loss (first &rarr; last)</div><div class="val">{loss_card}</div></div>
      <div class="card"><div class="label">Peak Process RAM</div><div class="val">{data.peak_ram_gb:.2f} GB</div></div>
      <div class="card"><div class="label">Wall-Clock Duration</div><div class="val">{data.duration_sec:.1f}s</div></div>
      <div class="card"><div class="label">Seconds per Step</div><div class="val">{sec_per_step:.2f}</div></div>
    </div>

    <h2>Training Loss Curve</h2>
    <div class="card">{_build_loss_svg(data.metrics_history)}</div>

    <h2>Run Configuration</h2>
    <table><tbody>{config_rows}</tbody></table>

    <h2>Before vs. After Validation Prompts</h2>
    <table>
      <thead><tr><th>Validation Prompt</th><th>Before Training</th><th>After Training</th></tr></thead>
      <tbody>{eval_rows}</tbody>
    </table>
  </div>
</body>
</html>
"""
    out_file.write_text(doc, encoding="utf-8")
    return out_file
