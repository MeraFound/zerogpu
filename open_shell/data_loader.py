"""Auditable dataset parser, tokenizer and packer (Perimeter A).

Supported record schemas (JSONL objects or CSV rows):
  messages[{role, content}] | instruction/input/output | prompt/completion |
  question/answer | text

When the tokenizer defines a chat template, conversational records are
rendered with it, so the fine-tuned model sees the same prompt format that
`zerogpu serve` (llama.cpp) applies at inference time.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

CHAT_ROLES = ("system", "user", "assistant")


@dataclass
class DatasetStats:
    """Summary statistics produced after validating and tokenizing a dataset."""

    source_path: str
    format_type: str
    raw_records: int
    packed_chunks: int
    total_tokens: int
    max_seq_len: int
    chat_template: bool = False


def _field(record: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def record_to_messages(record: dict[str, Any]) -> list[dict[str, str]] | None:
    """Map a conversational record to chat messages; None for plain-text records."""
    raw_messages = record.get("messages")
    if isinstance(raw_messages, list):
        messages: list[dict[str, str]] = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = _field(msg, "role").lower() or "user"
            content = _field(msg, "content")
            if content:
                messages.append({"role": role if role in CHAT_ROLES else "user", "content": content})
        if messages:
            return messages
        raise ValueError("'messages' contains no non-empty {role, content} entries.")

    if "instruction" in record:
        instruction = _field(record, "instruction")
        user = instruction
        extra = _field(record, "input")
        if extra:
            user = f"{instruction}\n\n{extra}"
        answer = _field(record, "output", "response")
        if not instruction or not answer:
            raise ValueError("'instruction' records need non-empty 'instruction' and 'output'.")
        return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]

    for prompt_key, answer_keys in (("prompt", ("completion", "response")), ("question", ("answer",))):
        if prompt_key in record and any(k in record for k in answer_keys):
            prompt = _field(record, prompt_key)
            answer = _field(record, *answer_keys)
            if not prompt or not answer:
                raise ValueError(f"'{prompt_key}' records need a non-empty prompt and answer.")
            return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return None


def _plain_text(record: dict[str, Any]) -> str:
    text = _field(record, "text", "content", "document")
    if not text:
        raise ValueError(
            "Unsupported record schema. Expected 'messages', 'instruction'/'output', "
            "'prompt'/'completion', 'question'/'answer', or 'text'."
        )
    return text


def _format_record_to_text(record: dict[str, Any]) -> str:
    """Template-free rendering used when the tokenizer has no chat template."""
    messages = record_to_messages(record)
    if messages is None:
        return _plain_text(record)
    if "instruction" in record:
        instruction = _field(record, "instruction")
        extra = _field(record, "input")
        answer = _field(record, "output", "response")
        if extra:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{extra}\n\n### Response:\n{answer}"
        return f"### Instruction:\n{instruction}\n\n### Response:\n{answer}"
    return "\n".join(f"<|{m['role']}|>\n{m['content']}" for m in messages)


def iter_dataset_records(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    """Read a `.jsonl` or `.csv` file into raw record dicts (UTF-8, BOM tolerated)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    suffix = file_path.suffix.lower()
    records: list[dict[str, Any]] = []

    if suffix == ".jsonl":
        with open(file_path, encoding="utf-8-sig") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected a JSON object at {file_path}:{line_no}, got {type(obj).__name__}")
                records.append(obj)
        fmt = "jsonl"
    elif suffix == ".csv":
        with open(file_path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ValueError(f"CSV file has no header row: {file_path}")
            for row in reader:
                if any(v is not None and str(v).strip() for v in row.values()):
                    records.append({k: v for k, v in row.items() if k is not None})
        fmt = "csv"
    else:
        raise ValueError(f"Unsupported dataset extension '{suffix}'. Use .jsonl or .csv.")

    if not records:
        raise ValueError(f"Dataset file '{file_path}' contains zero records.")
    return records, fmt


def parse_dataset_file(path: str | Path) -> tuple[list[str], str]:
    """Validate a dataset and return template-free training texts plus its format."""
    records, fmt = iter_dataset_records(path)
    texts: list[str] = []
    for idx, record in enumerate(records, start=1):
        try:
            texts.append(_format_record_to_text(record))
        except ValueError as exc:
            raise ValueError(f"{Path(path)} record {idx}: {exc}") from exc
    return texts, fmt


class PackedDatasetLoader:
    """Tokenizes, packs into fixed-length chunks and yields CPU batches forever."""

    def __init__(
        self,
        dataset_path: str | Path,
        tokenizer: Any,
        max_seq_len: int = 512,
        batch_size: int = 1,
        seed: int = 42,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.tokenizer = tokenizer
        self.max_seq_len = max(16, int(max_seq_len))
        self.batch_size = max(1, int(batch_size))
        self.seed = seed
        self.use_chat_template = bool(getattr(tokenizer, "chat_template", None)) and hasattr(
            tokenizer, "apply_chat_template"
        )

        records, fmt = iter_dataset_records(self.dataset_path)
        texts = [self._render(idx, r) for idx, r in enumerate(records, start=1)]
        self.chunks, self.lengths, total_tokens = self._tokenize_and_pack(texts)
        self.stats = DatasetStats(
            source_path=str(self.dataset_path),
            format_type=fmt,
            raw_records=len(records),
            packed_chunks=len(self.chunks),
            total_tokens=total_tokens,
            max_seq_len=self.max_seq_len,
            chat_template=self.use_chat_template,
        )

    def _render(self, idx: int, record: dict[str, Any]) -> tuple[str, bool]:
        """Return (text, already_has_special_tokens)."""
        try:
            messages = record_to_messages(record)
            if messages is not None and self.use_chat_template:
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                return str(text), True
            return _format_record_to_text(record), False
        except ValueError as exc:
            raise ValueError(f"{self.dataset_path} record {idx}: {exc}") from exc

    def _tokenize_and_pack(self, texts: list[tuple[str, bool]]) -> tuple[list[torch.Tensor], list[int], int]:
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        stream: list[int] = []
        for text, templated in texts:
            ids = list(self.tokenizer(text, add_special_tokens=not templated, truncation=False)["input_ids"])
            stream.extend(ids)
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                stream.append(int(eos_id))

        chunks: list[torch.Tensor] = []
        lengths: list[int] = []
        seq = self.max_seq_len
        for start in range(0, len(stream), seq):
            piece = stream[start : start + seq]
            if len(piece) < 8 and chunks:
                continue
            lengths.append(len(piece))
            chunks.append(torch.tensor(piece + [int(pad_id)] * (seq - len(piece)), dtype=torch.long))
        if not chunks:
            raise ValueError(f"Dataset '{self.dataset_path}' produced no tokens.")
        return chunks, lengths, len(stream)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        positions = torch.arange(self.max_seq_len).unsqueeze(0)
        while True:
            perm = torch.randperm(len(self.chunks), generator=gen).tolist()
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i : i + self.batch_size]
                input_ids = torch.stack([self.chunks[j] for j in idx], dim=0)
                lengths = torch.tensor([self.lengths[j] for j in idx]).unsqueeze(1)
                # Masks come from chunk lengths, not token identity: when pad == eos the
                # EOS tokens that separate packed samples must stay visible and trainable.
                attention_mask = (positions < lengths).to(torch.long)
                labels = input_ids.masked_fill(attention_mask == 0, -100)
                yield {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def load_validation_prompts(path: str | Path | None) -> list[str]:
    """Load up to 3 validation prompts from `.txt`, `.json` or `.jsonl`."""
    if path is None:
        return [
            "Explain in two sentences why CPU-only fine-tuning reduces infrastructure cost.",
            "Write a concise Python function to compute the moving average of a list.",
        ]
    val_path = Path(path)
    if not val_path.is_file():
        raise FileNotFoundError(f"Validation prompts file not found: {val_path}")

    suffix = val_path.suffix.lower()
    prompts: list[str] = []
    if suffix == ".txt":
        raw = val_path.read_text(encoding="utf-8-sig")
        prompts = [line.strip() for line in raw.splitlines() if line.strip()]
    elif suffix == ".json":
        data = json.loads(val_path.read_text(encoding="utf-8-sig"))
        for item in data if isinstance(data, list) else []:
            if isinstance(item, str) and item.strip():
                prompts.append(item.strip())
            elif isinstance(item, dict) and _field(item, "prompt"):
                prompts.append(_field(item, "prompt"))
    elif suffix == ".jsonl":
        with open(val_path, encoding="utf-8-sig") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {val_path}:{line_no}: {exc}") from exc
                if isinstance(obj, dict):
                    prompt = _field(obj, "prompt", "instruction", "text")
                    if prompt:
                        prompts.append(prompt)
    else:
        raise ValueError(f"Unsupported validation prompts format '{suffix}'. Use .txt, .json, or .jsonl.")

    return prompts[:3] if prompts else ["Summarize the key domain concepts from the training dataset."]
