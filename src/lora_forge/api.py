"""FastAPI inference server and Typer CLI for LoRA Forge."""

from __future__ import annotations

import ipaddress
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lora_forge.adapter_registry import LoRAAdapterRegistry
from lora_forge.evals import (
    ExperimentReport,
    _generate_answer,
    render_experiment_markdown,
    run_lora_experiment,
)
from lora_forge.flash_attn import benchmark_flash_attention
from lora_forge.flywheel_distill import load_lora_research_summary, save_lora_research_section
from lora_forge.model import NanoLLM
from lora_forge.openai_compat import register_openai_compat_routes
from lora_forge.ops_middleware import LoraMetricsRegistry, LoraSecurityMiddleware
from lora_forge.serving_engine import (
    BatchRequest,
    run_continuous_batch_benchmark,
    run_unified_serving_benchmark,
)
from lora_forge.tokenizer import BPETokenizer


class GenerateRequest(BaseModel):
    """Prompt payload for NanoLLM generation endpoint."""

    prompt: str = Field(..., min_length=2)
    max_new_tokens: int = Field(default=44, ge=4, le=128)
    use_cache: bool = True


STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_DEFAULT_CORS_ORIGINS = [
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:8002",
    "http://localhost:8002",
]


_DNS_HOST_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)


def _is_valid_origin_host(host: str) -> bool:
    """Return True when host is a valid IP literal or RFC DNS hostname."""
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return bool(len(host) <= 253 and _DNS_HOST_RE.fullmatch(host))


def _validate_origin_item(item: str) -> str:
    """Validate a single CORS origin ('*' or bare http(s)://host[:port])."""
    if "\r" in item or "\n" in item:
        raise ValueError("LORA_CORS_ORIGINS entries must not contain CR/LF characters.")
    cleaned = item.strip()
    if not cleaned or cleaned == "*":
        return cleaned
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid origin in LORA_CORS_ORIGINS: {cleaned!r}")
    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid origin in LORA_CORS_ORIGINS: {cleaned!r}") from exc
    has_extra = any((parsed.username, parsed.password, parsed.path, parsed.query, parsed.fragment))
    host = parsed.hostname
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or not _is_valid_origin_host(host)
        or has_extra
    ):
        raise ValueError(f"Invalid origin in LORA_CORS_ORIGINS: {cleaned!r}")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Invalid origin port in LORA_CORS_ORIGINS: {cleaned!r}")
    return cleaned


def _parse_cors_origins(raw: str) -> list[str]:
    """Parse LORA_CORS_ORIGINS from a JSON string array or comma-separated list."""
    stripped = raw.strip()
    if not stripped:
        return list(_DEFAULT_CORS_ORIGINS)
    if stripped.startswith("{"):
        raise ValueError("LORA_CORS_ORIGINS JSON value must be a list of strings.")
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON array in LORA_CORS_ORIGINS: {exc}") from exc
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise ValueError("LORA_CORS_ORIGINS JSON value must be a list of strings.")
        items = parsed
    else:
        items = stripped.split(",")
    return [cleaned for raw_item in items if (cleaned := _validate_origin_item(raw_item))]


def create_app(
    api_key: str | None = None,
    rate_limit_rpm: int | None = None,
    cors_origins: list[str] | None = None,
    adapter_registry: LoRAAdapterRegistry | None = None,
) -> FastAPI:
    """Create FastAPI app holding the trained LoRA-merged NanoLLM and experiment report."""
    eff_origins = (
        cors_origins
        if cors_origins is not None
        else _parse_cors_origins(os.environ.get("LORA_CORS_ORIGINS", ""))
    )
    report, model, tokenizer = run_lora_experiment()
    state: dict[str, Any] = {
        "report": report,
        "model": model,
        "tokenizer": tokenizer,
        "adapter_registry": adapter_registry,
    }
    eff_key = api_key if api_key is not None else os.environ.get("LORA_API_KEY")
    eff_rpm = (
        rate_limit_rpm
        if rate_limit_rpm is not None
        else int(os.environ.get("LORA_RATE_LIMIT_RPM", "240"))
    )
    app = FastAPI(title="LoRA Forge Inference & Benchmark API", version="0.3.0")
    metrics_reg = LoraMetricsRegistry()
    app.add_middleware(
        LoraSecurityMiddleware,
        registry=metrics_reg,
        api_key=eff_key,
        rate_limit_rpm=eff_rpm,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=eff_origins,
        allow_credentials=("*" not in eff_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    async def root_dashboard() -> HTMLResponse:
        if not STATIC_INDEX.exists():
            return HTMLResponse("<h1>LoRA Forge API</h1>", status_code=200)
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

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
        metrics_reg.inc_generated_tokens(len(text.split()))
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

    @app.get("/api/internals-bench")
    async def internals_bench() -> dict[str, Any]:
        active_model: NanoLLM = state["model"]
        fa = benchmark_flash_attention(seq_len=192, n_heads=4, head_dim=32)
        sys_prefix = [1, 14, 29, 44, 51, 63, 72, 88]
        reqs = [
            BatchRequest("r1", sys_prefix + [11, 12], max_new_tokens=6, arrival_step=0),
            BatchRequest("r2", sys_prefix + [19, 20, 21], max_new_tokens=22, arrival_step=0),
            BatchRequest("r3", sys_prefix + [31, 32], max_new_tokens=8, arrival_step=1),
            BatchRequest("r4", sys_prefix + [41, 42, 43], max_new_tokens=9, arrival_step=2),
        ]
        cb = run_continuous_batch_benchmark(
            active_model,
            reqs,
            eos_id=state["tokenizer"].eos_id,
        )
        return {
            "flash_attention": asdict(fa),
            "continuous_batching": asdict(cb),
        }

    @app.get("/api/research/summary")
    async def lora_research_summary() -> dict[str, Any]:
        cached = dict(load_lora_research_summary())
        if "unified_serving" not in cached:
            rep = asdict(run_unified_serving_benchmark())
            save_lora_research_section("unified_serving", rep)
            cached["unified_serving"] = rep
        return cached

    register_openai_compat_routes(app, state, metrics_reg, registry=adapter_registry)

    return app
