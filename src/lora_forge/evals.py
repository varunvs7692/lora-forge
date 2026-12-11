"""End-to-end LoRA vs Full-FT, Replay Retention, KV-Cache, and INT8 Quantization benchmarks."""

from __future__ import annotations

import copy
import json

import torch
from pydantic import BaseModel, Field

from lora_forge.dataset import Example, all_corpus_texts, build_datasets
from lora_forge.lora import audit_parameters, inject_lora, merge_lora
from lora_forge.model import ModelConfig, NanoLLM
from lora_forge.quantize import model_size_kb, quantize_dynamic_int8
from lora_forge.tokenizer import BPETokenizer
from lora_forge.trainer import train_instruction_lm


class ArmMetrics(BaseModel):
    """Evaluation metrics for one model/adapter/quantization arm."""

    arm_name: str
    total_params: int
    trainable_params: int
    trainable_pct: float
    train_sec: float
    size_kb: float
    json_valid_rate: float
    tool_exact_acc: float
    general_retention_acc: float
    mean_ttft_ms: float
    decode_tokens_per_sec: float


class KVCacheBenchmark(BaseModel):
    """Direct throughput comparison with KV-cache enabled vs disabled."""

    prompt_tokens: int
    generated_tokens: int
    no_cache_ms: float
    with_cache_ms: float
    no_cache_tps: float
    with_cache_tps: float
    speedup_x: float


class ExperimentReport(BaseModel):
    """Complete LoRA Forge experimental report."""

    vocab_size: int
    arms: list[ArmMetrics] = Field(default_factory=list)
    kv_cache_bench: KVCacheBenchmark


def _generate_answer(
    model: NanoLLM,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 44,
    use_cache: bool = True,
) -> tuple[str, float, float]:
    prompt_ids = [tokenizer.bos_id, *tokenizer.encode(prompt), tokenizer.sep_id]
    stats = model.generate_with_stats(
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        eos_id=tokenizer.eos_id,
        use_cache=use_cache,
    )
    decoded = tokenizer.decode(stats.token_ids, skip_special=True).strip()
    return decoded, stats.ttft_ms, stats.tokens_per_sec


def evaluate_model(
    arm_name: str,
    model: NanoLLM,
    tokenizer: BPETokenizer,
    tool_eval: list[Example],
    general_eval: list[Example],
    train_sec: float,
    trainable_params: int,
    total_params: int,
    trainable_pct: float,
) -> ArmMetrics:
    """Evaluate JSON validity, exact tool-call accuracy, general retention, and latency."""
    json_valid = 0
    tool_exact = 0
    ttfts: list[float] = []
    tps_list: list[float] = []

    for ex in tool_eval:
        pred, ttft, tps = _generate_answer(model, tokenizer, ex.prompt)
        ttfts.append(ttft)
        tps_list.append(tps)
        try:
            parsed_pred = json.loads(pred)
            parsed_gold = json.loads(ex.target)
            json_valid += 1
            if parsed_pred == parsed_gold:
                tool_exact += 1
        except json.JSONDecodeError:
            pass

    gen_ok = 0
    for ex in general_eval:
        pred, _, _ = _generate_answer(model, tokenizer, ex.prompt, max_new_tokens=16)
        if pred == ex.target:
            gen_ok += 1

    return ArmMetrics(
        arm_name=arm_name,
        total_params=total_params,
        trainable_params=trainable_params,
        trainable_pct=trainable_pct,
        train_sec=train_sec,
        size_kb=model_size_kb(model),
        json_valid_rate=round(json_valid / max(1, len(tool_eval)), 4),
        tool_exact_acc=round(tool_exact / max(1, len(tool_eval)), 4),
        general_retention_acc=round(gen_ok / max(1, len(general_eval)), 4),
        mean_ttft_ms=round(sum(ttfts) / max(1, len(ttfts)), 3),
        decode_tokens_per_sec=round(sum(tps_list) / max(1, len(tps_list)), 1),
    )


def benchmark_kv_cache(model: NanoLLM, tokenizer: BPETokenizer) -> KVCacheBenchmark:
    """Compare autoregressive decode speed with and without KV-cache on long sequence."""
    prompt_ids = [tokenizer.bos_id, *([tokenizer.sep_id] * 48)]
    no_cache = model.generate_with_stats(prompt_ids, max_new_tokens=48, use_cache=False)
    with_cache = model.generate_with_stats(prompt_ids, max_new_tokens=48, use_cache=True)
    speedup = round(no_cache.total_ms / max(0.01, with_cache.total_ms), 2)
    return KVCacheBenchmark(
        prompt_tokens=len(prompt_ids),
        generated_tokens=with_cache.tokens_generated,
        no_cache_ms=no_cache.total_ms,
        with_cache_ms=with_cache.total_ms,
        no_cache_tps=no_cache.tokens_per_sec,
        with_cache_tps=with_cache.tokens_per_sec,
        speedup_x=speedup,
    )


def run_lora_experiment(seed: int = 42) -> tuple[ExperimentReport, NanoLLM, BPETokenizer]:
    """Run full experiment comparing Base, Full FT, LoRA, LoRA+Replay, and INT8 Quantization."""
    torch.manual_seed(seed)
    datasets = build_datasets(seed=seed)
    tokenizer = BPETokenizer.train(all_corpus_texts(datasets), vocab_size=340)

    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=96,
        n_heads=4,
        n_layers=3,
        d_ff=256,
        max_seq_len=160,
        dropout=0.0,
    )

    # 1. Pretrain base model on general tasks (before tool-calling fine-tuning)
    base_model = NanoLLM(cfg)
    pre_res = train_instruction_lm(
        base_model,
        datasets["general_train"],
        tokenizer,
        epochs=70,
        batch_size=25,
        lr=5e-3,
        seed=seed,
    )
    base_audit = audit_parameters(base_model)
    arms: list[ArmMetrics] = [
        evaluate_model(
            arm_name="Base Model (General Pretrained)",
            model=base_model,
            tokenizer=tokenizer,
            tool_eval=datasets["tool_eval"],
            general_eval=datasets["general_eval"],
            train_sec=pre_res.train_sec,
            trainable_params=0,
            total_params=base_audit.total_params,
            trainable_pct=0.0,
        )
    ]

    # 2. Full Fine-Tuning on tool dataset (100% params updated, no replay)
    full_ft_model = copy.deepcopy(base_model)
    ft_res = train_instruction_lm(
        full_ft_model,
        datasets["tool_train"],
        tokenizer,
        epochs=65,
        batch_size=16,
        lr=3e-3,
        seed=seed,
    )
    ft_audit = audit_parameters(full_ft_model)
    arms.append(
        evaluate_model(
            arm_name="Full Fine-Tune (No Replay)",
            model=full_ft_model,
            tokenizer=tokenizer,
            tool_eval=datasets["tool_eval"],
            general_eval=datasets["general_eval"],
            train_sec=ft_res.train_sec,
            trainable_params=ft_audit.trainable_params,
            total_params=ft_audit.total_params,
            trainable_pct=ft_audit.trainable_pct,
        )
    )

    # 3. LoRA r=8 across all attention + MLP linear layers (No Replay)
    all_linear_targets = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    lora_no_replay = copy.deepcopy(base_model)
    inject_lora(
        lora_no_replay,
        target_modules=all_linear_targets,
        rank=8,
        alpha=16.0,
        dropout=0.0,
    )
    lora_audit = audit_parameters(lora_no_replay)
    lnr_res = train_instruction_lm(
        lora_no_replay,
        datasets["tool_train"],
        tokenizer,
        epochs=85,
        batch_size=16,
        lr=6e-3,
        seed=seed,
    )
    merge_lora(lora_no_replay)
    arms.append(
        evaluate_model(
            arm_name="LoRA All-Linear (r=8, No Replay)",
            model=lora_no_replay,
            tokenizer=tokenizer,
            tool_eval=datasets["tool_eval"],
            general_eval=datasets["general_eval"],
            train_sec=lnr_res.train_sec,
            trainable_params=lora_audit.trainable_params,
            total_params=lora_audit.total_params,
            trainable_pct=lora_audit.trainable_pct,
        )
    )

    # 4. LoRA r=8 + General Replay Mix (Mitigates Catastrophic Forgetting)
    lora_replay = copy.deepcopy(base_model)
    inject_lora(
        lora_replay,
        target_modules=all_linear_targets,
        rank=8,
        alpha=16.0,
        dropout=0.0,
    )
    replay_audit = audit_parameters(lora_replay)
    mixed_train = [*datasets["tool_train"], *datasets["general_train"]]
    lr_res = train_instruction_lm(
        lora_replay,
        mixed_train,
        tokenizer,
        epochs=90,
        batch_size=16,
        lr=6e-3,
        seed=seed,
    )
    merge_lora(lora_replay)
    arms.append(
        evaluate_model(
            arm_name="LoRA All-Linear (r=8 + Replay Mix, FP32)",
            model=lora_replay,
            tokenizer=tokenizer,
            tool_eval=datasets["tool_eval"],
            general_eval=datasets["general_eval"],
            train_sec=lr_res.train_sec,
            trainable_params=replay_audit.trainable_params,
            total_params=replay_audit.total_params,
            trainable_pct=replay_audit.trainable_pct,
        )
    )

    # 5. Dynamic INT8 Quantized Merged Model
    int8_model = quantize_dynamic_int8(copy.deepcopy(lora_replay))
    arms.append(
        evaluate_model(
            arm_name="LoRA Merged + Dynamic INT8",
            model=int8_model,
            tokenizer=tokenizer,
            tool_eval=datasets["tool_eval"],
            general_eval=datasets["general_eval"],
            train_sec=0.0,
            trainable_params=replay_audit.trainable_params,
            total_params=replay_audit.total_params,
            trainable_pct=replay_audit.trainable_pct,
        )
    )

    kv_bench = benchmark_kv_cache(lora_replay, tokenizer)
    report = ExperimentReport(
        vocab_size=tokenizer.vocab_size,
        arms=arms,
        kv_cache_bench=kv_bench,
    )
    return report, lora_replay, tokenizer


def render_experiment_markdown(report: ExperimentReport) -> str:
    """Render LoRA + Replay + INT8 + KV-cache benchmark results to Markdown."""
    kv = report.kv_cache_bench
    lines = [
        "# LoRA Forge — Fine-Tuning, Forgetting & Quantization Benchmark",
        "",
        f"- **Learned BPE Vocab Size:** `{report.vocab_size}` tokens",
        "",
        "| Model Arm | Trainable Params | Size (KB) | Train (s) | JSON Valid | "
        "Tool Acc | General Retention | Mean TTFT (ms) | Decode (tok/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in report.arms:
        lines.append(
            f"| {a.arm_name} | {a.trainable_params:,} ({a.trainable_pct:.1f}%) | "
            f"{a.size_kb:.1f} | {a.train_sec:.2f} | {a.json_valid_rate * 100:.1f}% | "
            f"{a.tool_exact_acc * 100:.1f}% | {a.general_retention_acc * 100:.1f}% | "
            f"{a.mean_ttft_ms:.2f} | {a.decode_tokens_per_sec:.1f} |"
        )
    lines.extend(
        [
            "",
            "## KV-Cache Autoregressive Speedup",
            "",
            "| Decode Mode | Prompt Tokens | Generated | Total (ms) | "
            "Throughput (tok/s) | Speedup |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Without KV-Cache (Recompute) | {kv.prompt_tokens} | {kv.generated_tokens} | "
            f"{kv.no_cache_ms:.2f} | {kv.no_cache_tps:.1f} | 1.00x |",
            f"| With KV-Cache (Incremental) | {kv.prompt_tokens} | {kv.generated_tokens} | "
            f"{kv.with_cache_ms:.2f} | {kv.with_cache_tps:.1f} | **{kv.speedup_x:.2f}x** |",
        ]
    )
    return "\n".join(lines) + "\n"
