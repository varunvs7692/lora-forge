"""Typer CLI entrypoint for LoRA Forge experiments and inference server."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console

from lora_forge.evals import _generate_answer, render_experiment_markdown, run_lora_experiment

app = typer.Typer(name="loraforge", help="LoRA Forge CLI: PyTorch LLM, LoRA, INT8, KV-cache.")
console = Console()


@app.command()
def bench(
    out: Annotated[
        Path | None, typer.Option(help="Optional path to save Markdown benchmark report.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Train Base, Full-FT, LoRA, Replay-LoRA, and INT8 arms and benchmark KV-cache."""
    report, model, tok = run_lora_experiment(seed=seed)
    md = render_experiment_markdown(report)
    console.print(md)

    sample_prompt = "tool: find error logs in auth-svc"
    out_text, ttft, tps = _generate_answer(model, tok, sample_prompt)
    console.print(f"[cyan]Sample Prompt:[/cyan] {sample_prompt}")
    console.print(f"[green]Output ({ttft:.2f}ms TTFT, {tps:.1f} tok/s):[/green] {out_text}")

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        console.print(f"Saved report to [cyan]{out}[/cyan]")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8002,
) -> None:
    """Start the FastAPI inference and benchmark API."""
    from lora_forge.api import create_app

    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    app()
