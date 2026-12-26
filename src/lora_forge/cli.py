"""Typer CLI entrypoint for LoRA Forge experiments and inference server."""

from __future__ import annotations

import json
from dataclasses import asdict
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


@app.command("arch-bench")
def arch_bench() -> None:
    """Benchmark GQA, Paged KV-Cache, Sparse MoE routing, and 4-bit NF4 quantization."""
    import torch
    import torch.nn as nn

    from lora_forge.moe import SparseMoELayer
    from lora_forge.nf4 import benchmark_nf4_layer
    from lora_forge.paged_kv import GroupedQueryAttention, PagedKVCache

    torch.manual_seed(42)
    gqa = GroupedQueryAttention(d_model=128, n_heads=8, n_kv_heads=2, max_seq_len=512)
    x = torch.randn(1, 36, 128)
    _, (k, v) = gqa(x)
    paged = PagedKVCache(num_layers=1, num_blocks=32, block_size=8, n_kv_heads=2, head_dim=16)
    paged.append_kv("req_demo", layer_idx=0, k_new=k[0], v_new=v[0])
    kv_stats = paged.stats("req_demo", max_seq_len=512)

    moe = SparseMoELayer(d_model=128, d_ff=256, num_experts=4, top_k=2)
    _, _, moe_stats = moe(x)

    lin = nn.Linear(512, 512, bias=False)
    nn.init.normal_(lin.weight, mean=0.0, std=0.02)
    nf4_stats = benchmark_nf4_layer(lin, block_size=32)

    console.print(f"[cyan]GQA KV Reduction:[/cyan] {gqa.kv_memory_reduction_factor()}x")
    console.print(f"[cyan]Paged KV-Cache:[/cyan] {kv_stats}")
    console.print(f"[cyan]Sparse MoE Routing:[/cyan] {moe_stats}")
    console.print(f"[green]QLoRA NF4 (4-bit):[/green] {nf4_stats}")


@app.command("hf-lora")
def hf_lora_cmd(
    steps: Annotated[int, typer.Option(help="Training steps on real SmolLM2-135M.")] = 10,
    out: Annotated[Path | None, typer.Option(help="Optional path to save LoRA weights.")] = None,
) -> None:
    """Fine-tune real HuggingFace SmolLM2-135M-Instruct using custom LoRALinear."""
    from lora_forge.hf_lora import run_hf_smol_lora_demo

    res = run_hf_smol_lora_demo(steps=steps, adapter_out=out)
    console.print(f"[cyan]Model:[/cyan] {res.model_name} ({res.total_params:,} total params)")
    console.print(
        f"[cyan]LoRA Params:[/cyan] {res.trainable_params:,} ({res.trainable_pct}%) | "
        f"Loss: {res.initial_loss} -> {res.final_loss} in {res.train_sec}s | "
        f"Unseen Exact: {res.unseen_eval_exact * 100:.1f}%"
    )
    console.print(f"[yellow]Base output:[/yellow] {res.base_output}")
    console.print(f"[green]LoRA merged output:[/green] {res.merged_output}")


@app.command("hf-peft")
def hf_peft_cmd(
    steps: Annotated[int, typer.Option(help="Mini-batch steps per PEFT method.")] = 10,
) -> None:
    """Benchmark Base vs LoRA vs DoRA vs NF4 QLoRA on strictly unseen services."""
    from lora_forge.hf_lora import run_hf_peft_benchmark

    rows = run_hf_peft_benchmark(steps=steps, eval_limit=6)
    for row in rows:
        console.print(
            f"[cyan]{row.method:14s}[/cyan] "
            f"params={row.trainable_params:>7,} ({row.trainable_pct:4.2f}%) "
            f"ram={row.weight_mb:6.2f}MB loss={row.initial_loss:.3f}->{row.final_loss:.3f} "
            f"unseen_json={row.unseen_json_valid_rate * 100:5.1f}% "
            f"unseen_exact={row.unseen_exact_match_rate * 100:5.1f}% ({row.train_sec}s)"
        )


@app.command("hf-post-train")
def hf_post_train_cmd(
    spec_tokens: Annotated[int, typer.Option(help="Tokens for Self-Speculative HF decode.")] = 20,
    grpo_steps: Annotated[int, typer.Option(help="GRPO steps on real SmolLM2-135M.")] = 4,
) -> None:
    """Run real HF Layer-Skip Self-Speculative Decoding and SFT-Assisted GRPO."""
    from lora_forge.hf_post_train import run_hf_grpo_rlvr, run_hf_self_speculative

    spec = run_hf_self_speculative(max_new_tokens=spec_tokens, draft_layers=24, gamma=4)
    console.print(
        f"[cyan]HF Self-Speculative ({spec.draft_layers}/{spec.full_layers} layers):[/cyan] {spec}"
    )
    grpo = run_hf_grpo_rlvr(steps=grpo_steps, group_size=3)
    console.print(f"[green]HF SFT-Assisted GRPO (RLVR):[/green] {grpo}")


@app.command("flash-serve")
def flash_serve_cmd() -> None:
    """Benchmark Online-Softmax FlashAttention-2 and Iteration-Level Continuous Batching."""
    import torch

    from lora_forge.flash_attn import benchmark_flash_attention
    from lora_forge.model import ModelConfig, NanoLLM
    from lora_forge.serving_engine import BatchRequest, run_continuous_batch_benchmark

    fa = benchmark_flash_attention(seq_len=256, n_heads=4, head_dim=32)
    console.print(f"[cyan]FlashAttention-2 Online Softmax:[/cyan] {fa}")

    torch.manual_seed(42)
    m = NanoLLM(ModelConfig(vocab_size=256, d_model=96, n_heads=4, n_layers=2, d_ff=192))
    sys_prefix = [1, 14, 29, 44, 51, 63, 72, 88]
    reqs = [
        BatchRequest("r1", sys_prefix + [11, 12], max_new_tokens=6, arrival_step=0),
        BatchRequest("r2", sys_prefix + [19, 20, 21], max_new_tokens=24, arrival_step=0),
        BatchRequest("r3", sys_prefix + [31, 32], max_new_tokens=8, arrival_step=1),
        BatchRequest("r4", sys_prefix + [41, 42, 43], max_new_tokens=10, arrival_step=2),
    ]
    cb = run_continuous_batch_benchmark(m, reqs)
    console.print(f"[green]Continuous Batching + Prefix Cache:[/green] {cb}")


@app.command("unified-serve")
def unified_serve_cmd(
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Benchmark unified GQA NanoLLM + PagedKVCache + Continuous Prefix Batching."""
    from lora_forge.flywheel_distill import save_lora_research_section
    from lora_forge.serving_engine import run_unified_serving_benchmark

    rep = run_unified_serving_benchmark()
    payload = asdict(rep)
    save_lora_research_section("unified_serving", payload)
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return
    console.print(
        f"[cyan]Unified GQA ({rep.n_heads}Q/{rep.n_kv_heads}KV = {rep.kv_head_reduction_x}x)"
        f" + PagedKV ({rep.paged_memory_savings_x}x savings)[/cyan] | "
        f"ops={rep.compute_ops_reduction_x}x, tps={rep.continuous_tokens_per_sec}"
    )


@app.command("grpo-ablate")
def grpo_ablate_cmd(
    steps: Annotated[int, typer.Option(help="GRPO steps per arm.")] = 8,
    group_size: Annotated[int, typer.Option(help="Group size G.")] = 4,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Compare Pure On-Policy RL GRPO vs SFT-Assisted GRPO on SmolLM2-135M."""
    from lora_forge.flywheel_distill import save_lora_research_section
    from lora_forge.hf_post_train import run_hf_grpo_ablation

    ab = run_hf_grpo_ablation(steps=steps, group_size=group_size)
    payload = {k: asdict(v) for k, v in ab.items()}
    save_lora_research_section("grpo_ablation", payload)
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return
    for name, res in ab.items():
        console.print(
            f"[cyan]{name:22s}[/cyan] reward={res.initial_reward:.2f}->{res.final_reward:.2f} "
            f"valid_json={res.initial_valid_json_rate:.1%}->{res.final_valid_json_rate:.1%}"
        )


@app.command("flywheel-dpo")
def flywheel_dpo_cmd(
    trajectories: Annotated[
        Path | None, typer.Option(help="Path to forge-agent flywheel JSONL.")
    ] = None,
    sft_epochs: Annotated[int, typer.Option(help="Stage-1 diff-hunk LoRA SFT epochs.")] = 6,
    dpo_epochs: Annotated[int, typer.Option(help="Stage-2 execution-DPO epochs.")] = 4,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Run Base -> Stage-1 Diff-Hunk LoRA SFT -> Stage-2 On-Policy Execution-DPO Flywheel."""
    from lora_forge.flywheel_distill import run_iterative_flywheel_dpo, save_lora_research_section

    rep = run_iterative_flywheel_dpo(
        trajectories_path=trajectories,
        sft_epochs=sft_epochs,
        dpo_epochs=dpo_epochs,
    )
    save_lora_research_section("flywheel_dpo", rep.model_dump(mode="json"))
    if json_out:
        typer.echo(rep.model_dump_json(indent=2))
        return
    console.print(
        f"[green]Iterative Flywheel (Diff-Hunk):[/green] "
        f"PPL {rep.base_eval.perplexity}->{rep.sft_eval.perplexity}->{rep.dpo_eval.perplexity} | "
        f"JSON {rep.base_eval.json_valid_rate:.1%}->{rep.sft_eval.json_valid_rate:.1%}"
        f"->{rep.dpo_eval.json_valid_rate:.1%} | "
        f"pytest {rep.base_eval.pytest_pass_rate:.1%}->{rep.sft_eval.pytest_pass_rate:.1%}"
        f"->{rep.dpo_eval.pytest_pass_rate:.1%} (pairs={rep.dpo_pairs_collected})"
    )


@app.command("scaling-law")
def scaling_law_cmd(
    epochs: Annotated[int, typer.Option(help="Epochs per NanoLLM pretraining scale.")] = 18,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Fit power-law compute scaling L(C) across Tiny, Small, and Medium NanoLLM runs."""
    from lora_forge.flywheel_distill import save_lora_research_section
    from lora_forge.scaling_frontier import run_pretraining_scaling_law

    rep = run_pretraining_scaling_law(epochs=epochs)
    save_lora_research_section("scaling_law", rep.model_dump(mode="json"))
    if json_out:
        typer.echo(rep.model_dump_json(indent=2))
        return
    console.print(
        f"[cyan]Pretraining Scaling alpha={rep.power_law_exponent_alpha} "
        f"(R2={rep.log_log_r2}):[/cyan] val loss reduction={rep.loss_reduction_pct}%"
    )


@app.command("quant-frontier")
def quant_frontier_cmd(
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Evaluate FP32 vs Dynamic INT8 vs Packed 4-bit NF4 Pareto frontier on SmolLM2-135M."""
    from lora_forge.flywheel_distill import save_lora_research_section
    from lora_forge.scaling_frontier import run_precision_frontier

    rep = run_precision_frontier()
    save_lora_research_section("precision_frontier", rep.model_dump(mode="json"))
    if json_out:
        typer.echo(rep.model_dump_json(indent=2))
        return
    for p in rep.points:
        console.print(
            f"[cyan]{p.precision:14s}[/cyan] {p.weight_mb:6.2f}MB ({p.memory_reduction_x}x) | "
            f"PPL={p.heldout_perplexity} | {p.decode_tokens_per_sec:.2f} tok/s"
        )


@app.command("flywheel-distill")
def flywheel_distill_cmd(
    trajectories: Annotated[
        Path | None, typer.Option(help="Path to forge-agent flywheel JSONL.")
    ] = None,
    method: Annotated[str, typer.Option(help="PEFT method: lora, dora, or qlora.")] = "lora",
    epochs: Annotated[int, typer.Option(help="SFT distillation epochs.")] = 5,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON report.")] = False,
) -> None:
    """Distill forge-agent trajectories into SmolLM2-135M & eval on unseen held-out tasks."""
    from lora_forge.dora_qlora import PEFTMethod
    from lora_forge.flywheel_distill import run_flywheel_distillation, save_lora_research_section

    eff_method: PEFTMethod = method if method in {"lora", "dora", "qlora"} else "lora"  # type: ignore[assignment]
    rep = run_flywheel_distillation(
        trajectories_path=trajectories,
        method=eff_method,
        epochs=epochs,
    )
    save_lora_research_section("flywheel", rep.model_dump(mode="json"))
    if json_out:
        typer.echo(rep.model_dump_json(indent=2))
        return
    console.print(
        f"[green]Flywheel {eff_method.upper()} ({rep.train_trajectories} train, "
        f"{rep.heldout_tasks} unseen):[/green] "
        f"loss {rep.initial_train_loss:.3f}->{rep.final_train_loss:.3f} | "
        f"heldout PPL {rep.base_eval.perplexity}->{rep.distilled_eval.perplexity} "
        f"(-{rep.perplexity_reduction_pct:.1f}%) | "
        f"JSON {rep.base_eval.json_valid_rate:.1%}->{rep.distilled_eval.json_valid_rate:.1%} | "
        f"pytest {rep.base_eval.pytest_pass_rate:.1%}->{rep.distilled_eval.pytest_pass_rate:.1%}"
    )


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
