"""FastAPI inference server and Typer CLI for LoRA Forge."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from lora_forge.evals import (
    ExperimentReport,
    _generate_answer,
    render_experiment_markdown,
    run_lora_experiment,
)
from lora_forge.model import NanoLLM
from lora_forge.tokenizer import BPETokenizer


class GenerateRequest(BaseModel):
    """Prompt payload for NanoLLM generation endpoint."""

    prompt: str = Field(..., min_length=2)
    max_new_tokens: int = Field(default=44, ge=4, le=128)
    use_cache: bool = True


def create_app() -> FastAPI:
    """Create FastAPI app holding the trained LoRA-merged NanoLLM and experiment report."""
    report, model, tokenizer = run_lora_experiment()
    state: dict[str, Any] = {
        "report": report,
        "model": model,
        "tokenizer": tokenizer,
    }
    app = FastAPI(title="LoRA Forge Inference & Benchmark API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        active_model: NanoLLM = state["model"]
        return {
            "status": "ok",
            "vocab_size": active_model.cfg.vocab_size,
            "d_model": active_model.cfg.d_model,
            "n_layers": active_model.cfg.n_layers,
        }

    @app.post("/api/generate")
    async def generate(req: GenerateRequest) -> dict[str, Any]:
        active_model: NanoLLM = state["model"]
        active_tok: BPETokenizer = state["tokenizer"]
        text, ttft_ms, tps = _generate_answer(
            active_model,
            active_tok,
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            use_cache=req.use_cache,
        )
        return {
            "prompt": req.prompt,
            "output": text,
            "ttft_ms": ttft_ms,
            "tokens_per_sec": tps,
            "use_cache": req.use_cache,
        }

    @app.get("/api/benchmark")
    async def benchmark() -> dict[str, Any]:
        rep: ExperimentReport = state["report"]
        return {
            "report": rep.model_dump(mode="json"),
            "markdown": render_experiment_markdown(rep),
        }

    return app
