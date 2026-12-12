"""Product defaults loaded from `config/product.toml`.

The file is read from `$ZEROGPU_CONFIG`, the repository checkout, or
`./config/product.toml`. Installed wheels do not contain `config/`, so the
dataclass defaults below mirror the shipped file and are used as fallback.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProductSettings:
    name: str = "Mera"
    version: str = "0.1.0b1"
    rank: int = 16

    quantization: str = "int8"
    gguf_quant: str = "Q4_K_M"
    web_monitor_port: int = 8080
    serve_port: int = 8000
    license_server_url: str = "https://api.your-domain.com"
    offline_grace_days: int = 14
    estimated_ram_gb: tuple[int, int] = (14, 22)
    model_size_b: tuple[int, int] = (3, 8)

    def __post_init__(self) -> None:
        if not 8 <= self.rank <= 32:
            raise ValueError("Adapter rank must be between 8 and 32.")

    @property
    def lora_alpha(self) -> int:
        return 2 * self.rank


_TOML_KEYS = {
    ("training", "estimated_ram_gb"): "estimated_ram_gb",
    ("training", "model_size_b"): "model_size_b",
    ("product", "name"): "name",
    ("product", "version"): "version",
    ("defaults", "rank"): "rank",
    ("defaults", "quantization"): "quantization",
    ("defaults", "gguf_quant"): "gguf_quant",
    ("defaults", "web_monitor_port"): "web_monitor_port",
    ("defaults", "serve_port"): "serve_port",
    ("licensing", "default_server_url"): "license_server_url",
    ("licensing", "offline_grace_days"): "offline_grace_days",
}


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    env_path = os.environ.get("ZEROGPU_CONFIG")
    if env_path:
        paths.append(Path(env_path))
    paths.append(Path(__file__).resolve().parent.parent / "config" / "product.toml")
    paths.append(Path.cwd() / "config" / "product.toml")
    return paths


def load_settings() -> ProductSettings:
    defaults = ProductSettings()
    for path in _candidate_paths():
        if not path.is_file():
            continue
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        values: dict[str, Any] = {}
        types = {f.name: type(getattr(defaults, f.name)) for f in fields(ProductSettings)}
        for (section, key), attr in _TOML_KEYS.items():
            if key in data.get(section, {}):
                values[attr] = types[attr](data[section][key])
        for key, expected in {"rank_min": 8, "rank_max": 32, "lora_alpha_multiplier": 2}.items():
            if data.get("training", {}).get(key, expected) != expected:
                raise ValueError(f"Unsupported training setting: {key} must be {expected}.")
        return ProductSettings(**values)
    return defaults


SETTINGS = load_settings()
