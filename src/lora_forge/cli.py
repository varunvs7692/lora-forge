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


@app.command("post-train")
def post_train(
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Run DPO preference optimization, GRPO (RLVR), and Speculative Decoding demo."""
    import copy

    import torch

    from lora_forge.dataset import all_corpus_texts, build_datasets
    from lora_forge.lora import inject_lora
    from lora_forge.model import ModelConfig, NanoLLM
    from lora_forge.post_train import build_preference_pairs, train_dpo, train_grpo
    from lora_forge.speculative import speculative_generate
    from lora_forge.tokenizer import BPETokenizer
    from lora_forge.trainer import train_instruction_lm

    torch.manual_seed(seed)
    datasets = build_datasets(seed=seed)
    tok = BPETokenizer.train(all_corpus_texts(datasets), vocab_size=340)
    target = NanoLLM(
        ModelConfig(vocab_size=tok.vocab_size, d_model=96, n_heads=4, n_layers=3, d_ff=256)
    )
    train_instruction_lm(
        target,
        [*datasets["general_train"], *datasets["tool_train"][:14]],
        tok,
        epochs=35,
        batch_size=16,
        lr=4e-3,
    )
    inject_lora(target, target_modules=("q_proj", "v_proj", "o_proj"), rank=4, alpha=8.0)
    ref = copy.deepcopy(target)
    dpo_res = train_dpo(target, ref, build_preference_pairs(datasets["tool_train"][:14]), tok)
    grpo_res = train_grpo(target, datasets["tool_train"], tok, group_size=4, steps=8)

    draft = NanoLLM(
        ModelConfig(vocab_size=tok.vocab_size, d_model=96, n_heads=4, n_layers=1, d_ff=256)
    )
    train_instruction_lm(draft, datasets["tool_train"][:16], tok, epochs=35, batch_size=16)
    prompt = [tok.bos_id, *tok.encode(datasets["tool_eval"][0].prompt), tok.sep_id]
    spec = speculative_generate(
        target, draft, prompt, max_new_tokens=32, gamma=4, eos_id=tok.eos_id
    )

    console.print(f"[cyan]DPO:[/cyan] {dpo_res}")
    console.print(f"[cyan]GRPO (RLVR):[/cyan] {grpo_res}")
    console.print(f"[green]Speculative Decoding:[/green] {spec}")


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
