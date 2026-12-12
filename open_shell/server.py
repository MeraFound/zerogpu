"""Local OpenAI-compatible inference server for GGUF models (Perimeter A).

`llama_cpp.Llama` is not thread-safe, so every generation holds one lock.
Endpoints are synchronous functions; FastAPI runs them in its threadpool, so a
long generation never blocks the event loop or the /health endpoint.
"""

from __future__ import annotations

import hmac
import json
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import psutil
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from open_shell.settings import SETTINGS


class ContentPart(BaseModel):
    type: str = "text"
    text: str = ""


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[ContentPart]

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "".join(part.text for part in self.content if part.type == "text")


class ChatCompletionRequest(BaseModel):
    model: str = "custom-model"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False


def create_openai_app(
    model_path: str | Path,
    n_ctx: int = 4096,
    n_threads: int | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Build the FastAPI app around `llama_cpp.Llama`."""
    resolved = Path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {resolved}")
    with resolved.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF header: {resolved}")
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            'llama-cpp-python is required for `zerogpu serve`. Install it with: pip install "zerogpu-tune[server]"'
        ) from exc

    llm = Llama(
        model_path=str(resolved),
        n_ctx=n_ctx,
        n_threads=n_threads or max(1, psutil.cpu_count(logical=False) or 4),
        n_gpu_layers=0,
        verbose=False,
    )
    llm_lock = threading.Lock()
    model_id = resolved.stem
    app = FastAPI(title="Mera OpenAI-Compatible Server", version=SETTINGS.version)

    def check_auth(authorization: str | None = Header(default=None)) -> None:
        if not api_key:
            return
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not (authorization or "").startswith("Bearer ") or not hmac.compare_digest(
            supplied.encode(), api_key.encode()
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "device": "cpu", "model": model_id}

    @app.get("/v1/models", dependencies=[Depends(check_auth)])
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": int(resolved.stat().st_mtime),
                    "owned_by": "zerogpu-tune-local",
                }
            ],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(check_auth)])
    def chat_completions(req: ChatCompletionRequest) -> Any:
        messages = [{"role": "system" if m.role == "developer" else m.role, "content": m.text()} for m in req.messages]
        params: dict[str, Any] = {
            "messages": messages,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "max_tokens": req.max_tokens,
            "stop": req.stop,
            "seed": req.seed,
        }
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_ts = int(time.time())
        name = req.model or model_id

        if req.stream:

            def event_stream() -> Iterator[str]:
                with llm_lock:
                    try:
                        for chunk in llm.create_chat_completion(stream=True, **params):
                            choice = (chunk.get("choices") or [{}])[0]
                            payload = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": choice.get("delta", {}),
                                        "finish_reason": choice.get("finish_reason"),
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"
                    except ValueError as exc:
                        yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        try:
            with llm_lock:
                result = llm.create_chat_completion(stream=False, **params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": name,
                "choices": result.get("choices", []),
                "usage": result.get("usage", {}),
            }
        )

    return app


def run_openai_server(
    model_path: str | Path,
    host: str = "127.0.0.1",
    port: int = SETTINGS.serve_port,
    n_ctx: int = 4096,
    n_threads: int | None = None,
    api_key: str | None = None,
) -> None:
    """Start the OpenAI-compatible server with uvicorn."""
    import uvicorn

    app = create_openai_app(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads, api_key=api_key)
    uvicorn.run(app, host=host, port=port, log_level="info")
