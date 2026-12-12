"""Structure checks for the GitHub Pages Beta key portal (docs/index.html)."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "docs" / "index.html"


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.scripts: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self.tags.append((tag, {k: (v or "") for k, v in attrs}))
        self._in_script = tag == "script"

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self.scripts.append(data)


def _parse() -> tuple[str, _Collector]:
    html = PAGE.read_text(encoding="utf-8")
    parser = _Collector()
    parser.feed(html)
    return html, parser


def test_page_is_ascii_and_self_contained() -> None:
    html, parser = _parse()
    assert html.isascii()
    for tag, attrs in parser.tags:
        assert not (tag == "script" and attrs.get("src")), "external script"
        assert not (tag == "link" and "stylesheet" in attrs.get("rel", "")), "external stylesheet"
        assert not (tag in ("img", "iframe") and attrs.get("src", "").startswith("http")), "external media"
    assert "@import" not in html and not re.search(r"url\(\s*['\"]?https?:", html)


def test_api_base_url_is_first_statement() -> None:
    _, parser = _parse()
    script = "".join(parser.scripts).strip()
    assert script.startswith('const API_BASE_URL = "https://api.your-domain.com";')
    assert '"/api/v1/keys/request"' in script
    for field in ("email:", "project_name:", "company_name:"):
        assert field in script
    assert "Generating key..." in script and "navigator.clipboard" in script
    assert "body.key || body.beta_key" in script


def test_form_fields() -> None:
    _, parser = _parse()
    inputs = {attrs.get("name"): attrs for tag, attrs in parser.tags if tag == "input"}
    name, email = inputs["project_name"], inputs["email"]
    assert "required" in name and name["minlength"] == "2" and name["maxlength"] == "100"
    assert "required" in email and email["type"] == "email"


def test_required_content() -> None:
    html, _ = _parse()
    for text in (
        "Mera",
        "Public Beta",
        "nvidia-smi",
        "No devices were found",
        "zerogpu train",
        "Zero GPU hardware",
        "Air-gapped privacy and a 14-day offline token",
        "Drop-in GGUF and OpenAI-compatible API",
        "Copy commands",
        "pip install zerogpu-tune",
        "zerogpu init --key",
        "zerogpu train --model Qwen/Qwen2.5-7B-Instruct --data dataset.jsonl",
        "14&ndash;22&nbsp;GB",
    ):
        assert text in html, text
