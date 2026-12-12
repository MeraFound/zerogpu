"""Open-shell tests. They run with the real core or with the conftest stand-in."""

from __future__ import annotations

import base64
import json
import os
import stat
import time
import urllib.error
from pathlib import Path

import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from typer.testing import CliRunner

from core_engine import TrainingMetrics
from open_shell import license_client as lc
from open_shell.cli import _infer_model_tier, app
from open_shell.data_loader import PackedDatasetLoader, load_validation_prompts, parse_dataset_file
from open_shell.gguf_export import GGUFExportError, convert_to_gguf
from open_shell.report_generator import EvalComparison, ReportData, generate_html_report
from open_shell.settings import load_settings
from open_shell.tui_dashboard import LiveMonitorState, port_is_free


class CharTokenizer:
    """Byte-level tokenizer stand-in: ids 0-255 shifted by 2; eos=1; no pad token."""

    eos_token_id = 1
    pad_token_id = None

    def __init__(self, chat_template: str | None = None) -> None:
        self.chat_template = chat_template
        self.calls: list[bool] = []

    def __call__(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> dict:
        self.calls.append(add_special_tokens)
        return {"input_ids": [b + 2 for b in text.encode("utf-8")]}

    def apply_chat_template(
        self, messages: list[dict], tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        return "".join(f"<{m['role']}>{m['content']}" for m in messages)


def _metrics(step: int, loss: float) -> TrainingMetrics:
    return TrainingMetrics(step, 3, loss, loss, 0.0, 1e-3, 0.5, 0.1, 0.1 * step, 0.0, 1.0, 16.0, 1.0)


def test_parse_jsonl_with_bom(tmp_path: Path) -> None:
    ds = tmp_path / "d.jsonl"
    ds.write_bytes(b'\xef\xbb\xbf{"instruction": "Hi", "output": "Hello"}\n\n{"text": "plain"}\n')
    texts, fmt = parse_dataset_file(ds)
    assert fmt == "jsonl" and len(texts) == 2
    assert texts[0].endswith("### Response:\nHello")


def test_parse_csv_bom_and_missing_cells(tmp_path: Path) -> None:
    ds = tmp_path / "d.csv"
    ds.write_bytes(b"\xef\xbb\xbfinstruction,input,output\nSay hi,,Hello\nShort row,x\n")
    with pytest.raises(ValueError, match="record 2"):
        parse_dataset_file(ds)
    ds.write_bytes(b"\xef\xbb\xbfinstruction,input,output\nSay hi,,Hello\n")
    texts, _ = parse_dataset_file(ds)
    assert "None" not in texts[0] and "### Input" not in texts[0]


def test_instruction_without_output_is_rejected(tmp_path: Path) -> None:
    ds = tmp_path / "d.jsonl"
    ds.write_text('{"instruction": "No answer"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="output"):
        parse_dataset_file(ds)


def test_packed_loader_keeps_eos_trainable(tmp_path: Path) -> None:
    ds = tmp_path / "d.jsonl"
    ds.write_text("\n".join(json.dumps({"text": "abcdefghij"}) for _ in range(5)), encoding="utf-8")
    loader = PackedDatasetLoader(ds, CharTokenizer(), max_seq_len=32, batch_size=2)
    batch = next(iter(loader))
    ids, mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
    eos_positions = (ids == 1) & (mask == 1)
    assert eos_positions.any(), "EOS separators must stay visible"
    assert torch.all(labels[eos_positions] == 1), "EOS separators must stay in the loss"
    assert torch.all(labels[mask == 0] == -100)
    lengths = mask.sum(dim=1)
    for row, n in enumerate(lengths.tolist()):
        assert torch.all(mask[row, :n] == 1) and torch.all(mask[row, n:] == 0)


def test_packed_loader_uses_chat_template_without_extra_special_tokens(tmp_path: Path) -> None:
    ds = tmp_path / "d.jsonl"
    ds.write_text(
        json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}),
        encoding="utf-8",
    )
    tok = CharTokenizer(chat_template="{{ messages }}")
    loader = PackedDatasetLoader(ds, tok, max_seq_len=32)
    assert loader.stats.chat_template and tok.calls == [False]
    decoded = bytes(i - 2 for i in loader.chunks[0][: loader.lengths[0] - 1].tolist()).decode()
    assert decoded == "<user>q<assistant>a"


def test_validation_prompts_default() -> None:
    assert 1 <= len(load_validation_prompts(None)) <= 3


def test_report_is_escaped_network_free_and_nan_safe(tmp_path: Path) -> None:
    history = [_metrics(1, 2.0), _metrics(2, float("nan")), _metrics(3, 1.5)]
    data = ReportData(
        "Mera",
        "m<1>",
        "/secret/dir/data.jsonl",
        16,
        "int8",
        3,
        1.0,
        1.0,
        history,
        [EvalComparison("<script>alert(1)</script>", "b", "a")],
    )
    out = generate_html_report(data, tmp_path / "report.html")
    doc = out.read_text(encoding="utf-8")
    assert "<script>" not in doc and "&lt;script&gt;" in doc
    assert "default-src 'none'" in doc
    points = doc.split('points="', 1)[1].split('"', 1)[0]
    assert "nan" not in points.lower() and len(points.split()) == 2
    assert "/secret/dir" not in doc
    assert "http://" not in doc.replace("http://www.w3.org/2000/svg", "")


def test_monitor_snapshot_is_strict_json() -> None:
    state = LiveMonitorState("m", 3)
    state.push_metrics(_metrics(1, float("nan")))
    state.push_metrics(_metrics(2, 1.25))
    snap = state.snapshot()
    json.dumps(snap, allow_nan=False)
    assert snap["loss"] == 1.25 and snap["loss_history"] == [None, 1.25]


def test_port_probe() -> None:
    assert isinstance(port_is_free("127.0.0.1", 0), bool)


@pytest.mark.parametrize(
    ("name", "tier"),
    [
        ("Qwen/Qwen2.5-7B-Instruct", "7B"),
        ("Qwen/Qwen2.5-0.5B", "0.5B"),
        ("meta-llama/Llama-3.2-3B-Instruct", "3B"),
        ("meta-llama/Meta-Llama-3-8B", "8B"),
        ("meta-llama/Llama-2-13b-hf", "CUSTOM"),
        ("mistralai/Mixtral-8x7B-v0.1", "CUSTOM"),
        ("/data/models/my-model", "CUSTOM"),
    ],
)
def test_model_tier(name: str, tier: str) -> None:
    assert _infer_model_tier(name) == tier


def test_cli_help_and_version() -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["--help"]).exit_code == 0
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0 and "0.1.0b1" in res.output


def test_cli_train_requires_license(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_license(*_a: object, **_k: object) -> dict:
        raise lc.LicenseError("No active license")

    monkeypatch.setattr("open_shell.cli.ensure_license", no_license)
    ds = tmp_path / "d.jsonl"
    ds.write_text('{"text": "x"}\n', encoding="utf-8")
    res = CliRunner().invoke(app, ["train", "--model", "m", "--data", str(ds)])
    assert res.exit_code == 1 and "License check failed" in res.output


def test_cli_rank_bounds(tmp_path: Path) -> None:
    res = CliRunner().invoke(app, ["train", "--model", "m", "--data", str(tmp_path / "d.jsonl"), "--rank", "64"])
    assert res.exit_code == 2


def test_settings_match_product_toml() -> None:
    s = load_settings()
    assert (s.rank, s.quantization, s.web_monitor_port, s.serve_port, s.offline_grace_days) == (
        16,
        "int8",
        8080,
        8000,
        14,
    )


def test_gguf_export_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZEROGPU_LLAMA_CPP_DIR", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GGUFExportError, match="convert_hf_to_gguf.py was not found"):
        convert_to_gguf(tmp_path, tmp_path / "m.gguf")
    with pytest.raises(GGUFExportError, match="Unsupported GGUF type"):
        convert_to_gguf(tmp_path, tmp_path / "m.gguf", gguf_quant="Q9_X")
    assert not (tmp_path / "m.gguf").exists()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


@pytest.fixture()
def signer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    monkeypatch.setenv("ZEROGPU_LICENSE_PUBLIC_KEY", _b64(pub))
    monkeypatch.setenv("ZEROGPU_MACHINE_ID", "test-machine")
    monkeypatch.delenv("ZEROGPU_KEY", raising=False)

    def sign(**overrides: object) -> str:
        now = int(time.time())
        payload = {
            "v": 1,
            "key_prefix": "ZGPU-BETA-ABCDE",
            "machine_id": lc.get_machine_fingerprint(),
            "issued_at": now,
            "expires_at": now + 14 * 86400,
        }
        payload.update(overrides)
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return f"{_b64(body)}.{_b64(key.sign(body))}"

    return sign


def test_offline_token_verification(signer) -> None:
    assert lc.verify_offline_token(signer())["key_prefix"] == "ZGPU-BETA-ABCDE"
    body, _, sig = signer().partition(".")
    payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    payload["expires_at"] += 365 * 86400
    forged = _b64(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()) + "." + sig
    with pytest.raises(lc.LicenseError, match="signature"):
        lc.verify_offline_token(forged)
    with pytest.raises(lc.LicenseError, match="different machine"):
        lc.verify_offline_token(signer(machine_id="0" * 32))
    with pytest.raises(lc.LicenseError, match="expired"):
        lc.verify_offline_token(signer(issued_at=1, expires_at=2))


def test_activation_then_offline_use(signer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "lic" / "license.json"
    token = signer()
    monkeypatch.setattr(lc, "_http_post_json", lambda url, body, timeout=10.0: {"valid": True, "offline_token": token})
    lc.activate_key("ZGPU-BETA-ABCDE-11111-22222-33333", "https://lic.example", cache_path=cache)
    if os.name == "posix":
        assert stat.S_IMODE(cache.stat().st_mode) == 0o600

    def offline(*_a: object, **_k: object) -> dict:
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(lc, "_http_post_json", offline)
    assert lc.verify_local_license(cache)
    assert lc.ensure_license(cache_path=cache)["key_prefix"] == "ZGPU-BETA-ABCDE"


def test_no_offline_provisioning_and_http_errors(signer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "license.json"

    def offline(*_a: object, **_k: object) -> dict:
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(lc, "_http_post_json", offline)
    with pytest.raises(lc.LicenseError, match="Cannot reach"):
        lc.activate_key("ZGPU-BETA-ABCDE-11111-22222-33333", cache_path=cache)
    assert not cache.exists()

    def forbidden(*_a: object, **_k: object) -> dict:
        raise urllib.error.HTTPError("https://x", 403, "Forbidden", {}, None)

    monkeypatch.setattr(lc, "_http_post_json", forbidden)
    with pytest.raises(lc.LicenseError, match="HTTP 403"):
        lc.activate_key("ZGPU-BETA-ABCDE-11111-22222-33333", cache_path=cache)
    assert not cache.exists()
    monkeypatch.setattr(lc, "_http_post_json", lambda *a, **k: {"valid": False, "reason": "Beta key not found."})
    with pytest.raises(lc.LicenseError, match="not found"):
        lc.activate_key("ZGPU-BETA-NOPE", cache_path=cache)


def test_telemetry_contents_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = lc.build_telemetry_payload("7B", 10, 12.3456, 99.999)
    assert set(payload) == {
        "machine_id",
        "cpu_model",
        "ram_total_gb",
        "model_tier",
        "steps",
        "peak_ram_gb",
        "duration_sec",
    }
    assert lc.build_telemetry_payload("/home/me/private-model", 1, 1, 1)["model_tier"] == "CUSTOM"

    def must_not_send(*_a: object, **_k: object) -> dict:
        raise AssertionError("telemetry sent while disabled")

    monkeypatch.setattr(lc, "_http_post_json", must_not_send)
    assert lc.send_run_telemetry("7B", 10, 1.0, 1.0, no_telemetry=True) is False
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert lc.send_run_telemetry("7B", 10, 1.0, 1.0) is False


def test_server_rejects_missing_model(tmp_path: Path) -> None:
    from open_shell.server import ChatMessage, create_openai_app

    with pytest.raises(FileNotFoundError):
        create_openai_app(tmp_path / "missing.gguf")
    msg = ChatMessage(
        role="user", content=[{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]
    )
    assert msg.text() == "ab"


def test_lazy_package_exports() -> None:
    import open_shell

    assert open_shell.__version__ == "0.1.0b1"
    assert set(open_shell.__all__) == {"Exporter", "Server", "Trainer", "TrainingMetrics", "ZeroGPUConfig"}


def test_atomic_cache(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / "license.json"
    barrier = Barrier(8)

    def save(i):
        barrier.wait(timeout=10)
        lc._write_cache(path, {"key": str(i), "token": str(i) * 1024})

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, range(8)))
    data = json.loads(path.read_text())
    assert data["token"] == data["key"] * 1024
    assert list(tmp_path.iterdir()) == [path]


def test_bad_gguf(tmp_path):
    from open_shell.server import create_openai_app

    path = tmp_path / "model.gguf"
    path.write_bytes(b"nope")
    with pytest.raises(ValueError, match="GGUF"):
        create_openai_app(path)


def test_bad_license_time(signer):
    with pytest.raises(lc.LicenseError, match="timestamps"):
        lc.verify_offline_token(signer(expires_at=None))


def test_export_preserves_existing_file(tmp_path, monkeypatch):
    from open_shell import gguf_export

    target = tmp_path / "model.gguf"
    target.write_bytes(b"GGUFprevious")
    monkeypatch.setattr(gguf_export, "find_converter", lambda: tmp_path / "converter.py")

    def convert(cmd, check):
        Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"bad")

    monkeypatch.setattr(gguf_export.subprocess, "run", convert)
    with pytest.raises(GGUFExportError, match="magic"):
        convert_to_gguf(tmp_path, target, "F16")
    assert target.read_bytes() == b"GGUFprevious"
