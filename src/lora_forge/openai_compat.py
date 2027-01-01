"""OpenAI-compatible /v1/models and /v1/chat/completions routes (JSON and SSE streaming)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from lora_forge.adapter_registry import LoRAAdapterRegistry
from lora_forge.evals import _generate_answer
from lora_forge.model import NanoLLM
from lora_forge.ops_middleware import LoraMetricsRegistry
from lora_forge.tokenizer import BPETokenizer

DEFAULT_MODEL_ID = "lora-forge-nanollm"


class ChatMessage(BaseModel):
    """Single OpenAI chat message."""

    role: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class ChatCompletionRequest(BaseModel):
    """Minimal OpenAI-compatible chat completions request schema."""

    model: str = DEFAULT_MODEL_ID
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=44, ge=4, le=128)
    stream: bool = False
    use_cache: bool = True


def _build_prompt(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages)


def _iter_sse_chunks(
    completion_id: str,
    created: int,
    model_id: str,
    text: str,
) -> Iterator[str]:
    words = text.split(" ") if text else [""]
    for idx, word in enumerate(words):
        delta = word if idx == 0 else f" {word}"
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": delta}
                    if idx == 0
                    else {"content": delta},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"
    done_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(done_chunk)}\n\n"
    yield "data: [DONE]\n\n"


def register_openai_compat_routes(
    app: FastAPI,
    state: dict[str, Any],
    metrics_reg: LoraMetricsRegistry,
    registry: LoRAAdapterRegistry | None = None,
) -> None:
    """Attach /v1/models and /v1/chat/completions endpoints without altering /api/generate."""
    adapter_lock = asyncio.Lock()

    def _effective_registry() -> LoRAAdapterRegistry | None:
        if registry is not None:
            return registry
        cand = state.get("adapter_registry")
        return cand if isinstance(cand, LoRAAdapterRegistry) else None

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        models: list[dict[str, Any]] = [
            {
                "id": DEFAULT_MODEL_ID,
                "object": "model",
                "created": 1700000000,
                "owned_by": "lora-forge",
            }
        ]
        eff_reg = _effective_registry()
        if eff_reg is not None:
            for adapter_name in eff_reg.list_adapters():
                models.append(
                    {
                        "id": adapter_name,
                        "object": "model",
                        "created": 1700000000,
                        "owned_by": "lora-forge-adapter",
                    }
                )
        return {"object": "list", "data": models}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any] | StreamingResponse:
        active_model: NanoLLM = state["model"]
        active_tok: BPETokenizer = state["tokenizer"]
        prompt = _build_prompt(req.messages)
        eff_reg = _effective_registry()
        use_adapter = eff_reg is not None and req.model in eff_reg.list_adapters()
        if use_adapter and eff_reg is not None:
            async with adapter_lock:
                prev_adapter = eff_reg.active_adapter(active_model)
                eff_reg.activate(active_model, req.model)
                try:
                    text, _, _ = _generate_answer(
                        active_model,
                        active_tok,
                        prompt,
                        max_new_tokens=req.max_tokens,
                        use_cache=req.use_cache,
                    )
                finally:
                    if prev_adapter is not None and prev_adapter in eff_reg.list_adapters():
                        eff_reg.activate(active_model, prev_adapter)
                    else:
                        eff_reg.deactivate(active_model)
        else:
            text, _, _ = _generate_answer(
                active_model,
                active_tok,
                prompt,
                max_new_tokens=req.max_tokens,
                use_cache=req.use_cache,
            )
        completion_tokens = max(1, len(text.split())) if text.strip() else 0
        prompt_tokens = len(prompt.split())
        metrics_reg.inc_generated_tokens(completion_tokens)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_id = req.model or DEFAULT_MODEL_ID
        if req.stream:
            return StreamingResponse(
                _iter_sse_chunks(cid, created, model_id, text),
                media_type="text/event-stream",
            )
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


__all__ = [
    "ChatCompletionRequest",
    "ChatMessage",
    "DEFAULT_MODEL_ID",
    "register_openai_compat_routes",
]
