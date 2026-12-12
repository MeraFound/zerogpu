"""Rich terminal dashboard and background web monitor on localhost (Perimeter A)."""

from __future__ import annotations

import math
import socket
import threading
from collections import deque
from typing import TYPE_CHECKING, Any

import psutil
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

from open_shell.report_generator import EvalComparison
from open_shell.settings import SETTINGS

if TYPE_CHECKING:
    import uvicorn

    from core_engine import TrainingMetrics

WEB_MONITOR_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mera Live Monitor</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #34d399; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 20px; }
    .card { background: var(--card); border-radius: 10px; padding: 16px; border: 1px solid #334155; }
    .label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .value { font-size: 24px; font-weight: 700; margin-top: 6px; color: var(--accent); }
    .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-bottom: 20px; }
    canvas { width: 100%; height: 220px; background: #0b1220; border-radius: 8px; }
    .logs { background: #0b1220; border: 1px solid #334155; border-radius: 8px; padding: 12px; font-family: monospace; font-size: 13px; max-height: 220px; overflow-y: auto; white-space: pre-wrap; }
    .badge { display: inline-block; background: #064e3b; color: var(--ok); padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  </style>
</head>
<body>
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
    <h1 style="margin:0;font-size:22px;">Mera Live Monitor</h1>
    <span class="badge">GPU: None (0 MB)</span>
  </div>
  <div class="grid">
    <div class="card"><div class="label">Step</div><div class="value" id="stepVal">0 / 0</div></div>
    <div class="card"><div class="label">Current Loss</div><div class="value" id="lossVal">--</div></div>
    <div class="card"><div class="label">Process RAM</div><div class="value" id="ramVal">-- GB</div></div>
    <div class="card"><div class="label">Elapsed / ETA</div><div class="value" id="timeVal">--</div></div>
  </div>
  <div class="charts">
    <div class="card"><div class="label" style="margin-bottom:8px;">Training Loss</div><canvas id="lossChart" width="520" height="220"></canvas></div>
    <div class="card"><div class="label" style="margin-bottom:8px;">Process RAM (GB)</div><canvas id="ramChart" width="520" height="220"></canvas></div>
  </div>
  <div class="card">
    <div class="label" style="margin-bottom:8px;">Execution Log</div>
    <div class="logs" id="logBox">Waiting for first step...</div>
  </div>
<script>
function fmtTime(sec) {
  if (sec === null || !isFinite(sec)) return '--';
  const s = Math.round(sec), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return (h ? h + 'h ' : '') + m + 'm ' + (s % 60) + 's';
}
function drawSeries(canvasId, raw, color) {
  const c = document.getElementById(canvasId);
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height, pad = 28;
  ctx.clearRect(0, 0, w, h);
  const values = raw.filter(v => v !== null && isFinite(v));
  if (!values.length) return;
  const minV = Math.min(...values), maxV = Math.max(...values);
  const span = Math.max(1e-6, maxV - minV);
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  for (let i = 0; i < 4; i++) {
    const y = pad + (i / 3) * (h - 2 * pad);
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  values.forEach((v, idx) => {
    const x = pad + (idx / Math.max(1, values.length - 1)) * (w - 2 * pad);
    const y = h - pad - ((v - minV) / span) * (h - 2 * pad);
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px monospace';
  ctx.fillText(maxV.toFixed(3), 4, pad);
  ctx.fillText(minV.toFixed(3), 4, h - pad + 10);
}
async function poll() {
  try {
    const res = await fetch('/api/metrics', {cache: 'no-store'});
    if (!res.ok) return;
    const data = await res.json();
    document.getElementById('stepVal').textContent = `${data.step} / ${data.total_steps}`;
    document.getElementById('lossVal').textContent = data.loss === null ? '--' : data.loss.toFixed(4);
    document.getElementById('ramVal').textContent = `${(data.ram_used_gb?.toFixed(2) ?? '--')} / ${(data.ram_total_gb?.toFixed(1) ?? '--')} GB`;
    document.getElementById('timeVal').textContent = `${fmtTime(data.elapsed_sec)} / ${fmtTime(data.eta_sec)}`;
    drawSeries('lossChart', data.loss_history, '#38bdf8');
    drawSeries('ramChart', data.ram_history, '#34d399');
    if (data.logs.length) {
      document.getElementById('logBox').textContent = data.logs.join('\\n');
    }
  } catch (e) {
    document.getElementById('logBox').textContent = 'Monitor unreachable (training finished or stopped).';
  }
}
setInterval(poll, 1500);
poll();
</script>
</body>
</html>
"""


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _fmt_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "--"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s" if hours else f"{minutes}m {secs:02d}s"


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


class LiveMonitorState:
    """Thread-safe state shared by the training loop, the TUI and the web monitor."""

    def __init__(self, model_name: str, total_steps: int, version: str = SETTINGS.version) -> None:
        self.lock = threading.Lock()
        self.model_name = model_name
        self.total_steps = total_steps
        self.version = version
        self.cpu_cores = psutil.cpu_count(logical=True) or 1
        self.initial_loss: float | None = None
        self.latest: TrainingMetrics | None = None
        self.loss_history: deque[float | None] = deque(maxlen=2000)
        self.ram_history: deque[float] = deque(maxlen=2000)
        self.comparisons: list[EvalComparison] = []
        self.logs: deque[str] = deque(maxlen=100)

    def push_metrics(self, m: TrainingMetrics) -> None:
        loss = _finite_or_none(m.loss)
        with self.lock:
            if self.initial_loss is None and loss is not None:
                self.initial_loss = loss
            self.latest = m
            self.loss_history.append(loss)
            self.ram_history.append(m.ram_used_gb)
            loss_txt = f"{loss:.4f}" if loss is not None else "non-finite"
            self.logs.append(
                f"[Step {m.step}/{m.total_steps}] loss={loss_txt} ram={m.ram_used_gb:.2f}GB "
                f"lr={m.learning_rate:.2e} ({m.step_time_sec:.2f}s/step)"
            )

    def push_eval(self, comparisons: list[EvalComparison]) -> None:
        with self.lock:
            self.comparisons = [EvalComparison(c.prompt, c.before, c.after) for c in comparisons]
            self.logs.append(f"[Eval] Updated {len(comparisons)} validation prompt previews.")

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe snapshot (NaN/Inf replaced by null)."""
        with self.lock:
            m = self.latest
            return {
                "model_name": self.model_name,
                "step": m.step if m else 0,
                "total_steps": self.total_steps,
                "loss": _finite_or_none(m.loss) if m else None,
                "ram_used_gb": m.ram_used_gb if m else 0.0,
                "ram_total_gb": m.ram_total_gb if m else psutil.virtual_memory().total / 1024**3,
                "elapsed_sec": m.elapsed_sec if m else None,
                "eta_sec": m.eta_sec if m else None,
                "loss_history": list(self.loss_history)[-200:],
                "ram_history": list(self.ram_history)[-200:],
                "logs": list(self.logs),
            }


class TrainingDashboard:
    """Rich TUI plus an optional FastAPI monitor bound to 127.0.0.1."""

    def __init__(
        self,
        model_name: str,
        total_steps: int,
        enable_web: bool = True,
        web_port: int = SETTINGS.web_monitor_port,
    ) -> None:
        self.state = LiveMonitorState(model_name=model_name, total_steps=total_steps)
        self.enable_web = enable_web
        self.web_port = web_port
        self.web_notice: str | None = None
        self._web_server: uvicorn.Server | None = None
        self._web_thread: threading.Thread | None = None
        self._console = Console()
        self._live: Live | None = None
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=32),
            TextColumn("{task.completed}/{task.total}"),
        )
        self._task_id = self._progress.add_task("Subspace ZO", total=total_steps)

    def _start_web_monitor(self) -> None:
        if not port_is_free("127.0.0.1", self.web_port):
            self.enable_web = False
            self.web_notice = f"Web monitor disabled: port {self.web_port} is in use (use --web-port)."
            return

        import uvicorn
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse, JSONResponse

        app = FastAPI(title="Mera Live Monitor", docs_url=None, redoc_url=None, openapi_url=None)

        @app.get("/", response_class=HTMLResponse)
        def index() -> str:
            return WEB_MONITOR_HTML

        @app.get("/api/metrics")
        def api_metrics() -> JSONResponse:
            return JSONResponse(self.state.snapshot())

        config = uvicorn.Config(app, host="127.0.0.1", port=self.web_port, log_level="error", access_log=False)
        self._web_server = uvicorn.Server(config)
        self._web_thread = threading.Thread(target=self._web_server.run, daemon=True, name="zerogpu-web-monitor")
        self._web_thread.start()

    def stop_web_monitor(self, timeout: float = 3.0) -> None:
        """Ask uvicorn to exit and wait briefly; the thread is a daemon either way."""
        if self._web_server is not None:
            self._web_server.should_exit = True
        if self._web_thread is not None:
            self._web_thread.join(timeout=timeout)
        self._web_server = None
        self._web_thread = None

    def _render_layout(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=4),
            Layout(name="middle", size=9),
            Layout(name="eval", ratio=1),
        )
        layout["middle"].split_row(Layout(name="progress"), Layout(name="resources"))

        with self.state.lock:
            m = self.state.latest
            init_loss = self.state.initial_loss
            comparisons = list(self.state.comparisons)
            cores = self.state.cpu_cores
            model_name = self.state.model_name
            version = self.state.version

        header = Text.assemble(
            ("Mera ", "bold cyan"),
            (f"v{version}  |  ", "dim"),
            ("Model: ", "bold"),
            (f"{model_name}  |  ", "white"),
            (f"CPU: {cores} cores | GPU: None (0 MB)", "bold green"),
        )
        if self.enable_web:
            header.append(f"\nWeb monitor: http://127.0.0.1:{self.web_port}", style="dim cyan")
        elif self.web_notice:
            header.append(f"\n{self.web_notice}", style="yellow")
        layout["header"].update(Panel(header, title="Engine & Hardware", border_style="cyan"))

        if m is not None:
            self._progress.update(self._task_id, completed=m.step)
            loss_now = _finite_or_none(m.loss)
            now_txt = f"{loss_now:.4f}" if loss_now is not None else "non-finite"
            loss_str = f"{init_loss:.4f} -> {now_txt}" if init_loss is not None else now_txt
            table = Table.grid(expand=True)
            table.add_row(self._progress)
            table.add_row(
                f"Loss: [bold yellow]{loss_str}[/]   |   "
                f"Speed: [cyan]{m.step_time_sec:.2f} s/step[/]   |   "
                f"ETA: [magenta]{_fmt_duration(m.eta_sec)}[/]"
            )
            layout["progress"].update(Panel(table, title="Training Progress", border_style="blue"))
        else:
            layout["progress"].update(
                Panel("Preparing low-rank adapters on CPU...", title="Training Progress", border_style="blue")
            )

        ram_used = m.ram_used_gb if m else psutil.Process().memory_info().rss / 1024**3
        ram_tot = m.ram_total_gb if m else psutil.virtual_memory().total / 1024**3
        res_text = (
            f"RAM used : [bold green]{ram_used:.2f} GB[/] / {ram_tot:.1f} GB\n"
            f"Peak RAM : [bold]{(m.peak_ram_gb if m else ram_used):.2f} GB[/]\n"
            f"VRAM     : [bold green]0.0 GB[/]\n"
            f"Elapsed  : {_fmt_duration(m.elapsed_sec) if m else '--'}"
        )
        layout["resources"].update(Panel(res_text, title="Resources", border_style="green"))

        eval_table = Table(expand=True, show_lines=True)
        eval_table.add_column("Prompt", style="bold white", ratio=1)
        eval_table.add_column("Before Training", style="dim", ratio=1)
        eval_table.add_column("Now", style="green", ratio=1)
        for comp in comparisons[:3]:
            eval_table.add_row(
                Text(comp.prompt[:100]),
                Text((comp.before or "(empty)")[:140]),
                Text((comp.after or "(empty)")[:140]),
            )
        if not comparisons:
            eval_table.add_row("Loading validation prompts...", "-", "-")
        layout["eval"].update(Panel(eval_table, title="Live Model Eval (Before vs Now)", border_style="magenta"))
        return layout

    def __enter__(self) -> TrainingDashboard:
        if self.enable_web:
            self._start_web_monitor()
        self._live = Live(self._render_layout(), console=self._console, refresh_per_second=4)
        self._live.__enter__()
        return self

    def update_metrics(self, metrics: TrainingMetrics) -> None:
        self.state.push_metrics(metrics)
        if self._live is not None:
            self._live.update(self._render_layout())

    def update_eval(self, comparisons: list[EvalComparison]) -> None:
        self.state.push_eval(comparisons)
        if self._live is not None:
            self._live.update(self._render_layout())

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._live is not None:
                self._live.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self.stop_web_monitor()
