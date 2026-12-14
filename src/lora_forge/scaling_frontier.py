"""Pretraining Compute Scaling Law L(N, D) & Bit-Width Precision Frontier (FP32/INT8/NF4)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_forge.dataset import all_corpus_texts, build_datasets
from lora_forge.dora_qlora import estimate_weight_bytes, inject_peft
from lora_forge.model import ModelConfig, NanoLLM
from lora_forge.quantize import model_size_kb, quantize_dynamic_int8
from lora_forge.tokenizer import BPETokenizer
from lora_forge.trainer import encode_instruction_batch, train_instruction_lm


class ScalingPoint(BaseModel):
    """Measured validation loss & compute FLOPs at one NanoLLM parameter scale."""

    scale_name: str
    d_model: int
    n_layers: int
    params: int
    tokens_seen: int
    compute_flops: float
    train_loss: float
    val_loss: float
    val_perplexity: float
    train_sec: float


class PretrainingScalingReport(BaseModel):
    """Chinchilla-style power-law fit L(C) = A * C^alpha across real NanoLLM pretraining runs."""

    vocab_size: int
    epochs: int
    points: list[ScalingPoint] = Field(default_factory=list)
    power_law_exponent_alpha: float
    log_log_r2: float
    loss_reduction_pct: float


class PrecisionFrontierPoint(BaseModel):
    """Held-out perplexity, memory footprint, and CPU decode throughput for one bit-width."""

    precision: str
    bits_per_weight: float
    weight_mb: float
    memory_reduction_x: float
    heldout_loss: float
    heldout_perplexity: float
    decode_tokens_per_sec: float
    elapsed_sec: float


class PrecisionFrontierReport(BaseModel):
    """Pareto trade-off across FP32, PyTorch Dynamic INT8, and Packed 4-bit NormalFloat."""

    model_name: str
    eval_samples: int
    points: list[PrecisionFrontierPoint] = Field(default_factory=list)


def _eval_nanolm_loss(model: NanoLLM, examples: list[Any], tok: BPETokenizer) -> float:
    model.eval()
    x, y = encode_instruction_batch(examples, tok, model.cfg.max_seq_len)
    with torch.inference_mode():
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
    return float(loss.item())


def run_pretraining_scaling_law(
    epochs: int = 18,
    seed: int = 42,
) -> PretrainingScalingReport:
    """Train 3 real NanoLLM scales from scratch & fit power-law L(C) vs C = 6*N*D FLOPs."""
    torch.manual_seed(seed)
    ds = build_datasets(seed=seed)
    tok = BPETokenizer.train(all_corpus_texts(ds), vocab_size=340)
    train_ex = [*ds["general_train"], *ds["tool_train"]]
    eval_ex = [*ds["general_eval"], *ds["tool_eval"]]

    tokens_per_epoch = sum(
        len([tok.bos_id, *tok.encode(e.prompt), tok.sep_id, *tok.encode(e.target), tok.eos_id])
        for e in train_ex
    )
    tokens_seen = tokens_per_epoch * epochs

    configs = [
        ("Tiny", 48, 2, 2, 96, 5e-3),
        ("Small", 80, 4, 3, 160, 4e-3),
        ("Medium", 128, 4, 4, 256, 3.5e-3),
    ]
    points: list[ScalingPoint] = []
    for name, d_model, n_heads, n_layers, d_ff, lr in configs:
        torch.manual_seed(seed)
        cfg = ModelConfig(
            vocab_size=tok.vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
        )
        m = NanoLLM(cfg)
        n_params = sum(p.numel() for p in m.parameters())
        t0 = time.perf_counter()
        tr = train_instruction_lm(m, train_ex, tok, epochs=epochs, batch_size=16, lr=lr)
        t_sec = round(time.perf_counter() - t0, 2)
        v_loss = _eval_nanolm_loss(m, eval_ex, tok)
        flops = float(6 * n_params * tokens_seen)
        points.append(
            ScalingPoint(
                scale_name=name,
                d_model=d_model,
                n_layers=n_layers,
                params=n_params,
                tokens_seen=tokens_seen,
                compute_flops=flops,
                train_loss=round(float(tr.final_loss), 4),
                val_loss=round(v_loss, 4),
                val_perplexity=round(math.exp(min(v_loss, 20.0)), 2),
                train_sec=t_sec,
            )
        )

    log_c = np.log([p.compute_flops for p in points])
    log_l = np.log([max(1e-6, p.val_loss) for p in points])
    slope, intercept = np.polyfit(log_c, log_l, 1)
    pred = slope * log_c + intercept
    ss_res = float(np.sum((log_l - pred) ** 2))
    ss_tot = float(np.sum((log_l - np.mean(log_l)) ** 2))
    r2 = 1.0 - (ss_res / max(1e-12, ss_tot))
    red_pct = (
        (points[0].val_loss - points[-1].val_loss) / max(1e-6, points[0].val_loss)
    ) * 100.0
    return PretrainingScalingReport(
        vocab_size=tok.vocab_size,
        epochs=epochs,
        points=points,
        power_law_exponent_alpha=round(float(slope), 4),
        log_log_r2=round(float(r2), 4),
        loss_reduction_pct=round(float(red_pct), 2),
    )


def _measure_hf_precision(
    model: Any,
    tokenizer: Any,
    eval_prompts: list[str],
    gen_prompt: str,
) -> tuple[float, float, float]:
    losses: list[float] = []
    with torch.inference_mode():
        for txt in eval_prompts:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"]
            logits = model(input_ids=ids).logits
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                ids[:, 1:].reshape(-1),
            )
            losses.append(float(loss.item()))

        enc = tokenizer(gen_prompt, return_tensors="pt")
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        dt = max(1e-4, time.perf_counter() - t0)
        n_gen = int(out.shape[1] - enc["input_ids"].shape[1])
    mean_l = sum(losses) / max(1, len(losses))
    return mean_l, math.exp(min(mean_l, 20.0)), n_gen / dt


def run_precision_frontier(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
) -> PrecisionFrontierReport:
    """Compare FP32, Dynamic INT8, and 4-bit NormalFloat on real SmolLM2-135M."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eval_texts = [
        "def paginate_items(records, cursor=0, limit=10): start = max(0, cursor); return records",
        "Tool JSON specification for microservice metrics: {\"tool\": \"query_metrics\", \"svc\":",
        "Verify cursor offset boundary so has_next is False when remaining count equals limit.",
        "Apply constant-time HMAC signature validation before processing incoming webhooks.",
    ]
    gen_prompt = "Fix bug in paginate_items so cursor=-3 clamps to zero:\n```python\nstart = "

    points: list[PrecisionFrontierPoint] = []
    fp32_mb = 0.0

    # 1. FP32 Baseline
    t0 = time.perf_counter()
    m_fp32: Any = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    m_fp32.eval()
    fp32_mb = round(estimate_weight_bytes(m_fp32) / (1024 * 1024), 2)
    l32, p32, tps32 = _measure_hf_precision(m_fp32, tokenizer, eval_texts, gen_prompt)
    points.append(
        PrecisionFrontierPoint(
            precision="FP32",
            bits_per_weight=32.0,
            weight_mb=fp32_mb,
            memory_reduction_x=1.0,
            heldout_loss=round(l32, 4),
            heldout_perplexity=round(p32, 2),
            decode_tokens_per_sec=round(tps32, 2),
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )
    )

    # 2. PyTorch Dynamic INT8 (Linear layers quantized qint8)
    t1 = time.perf_counter()
    m_int8: Any = quantize_dynamic_int8(m_fp32)
    int8_mb = round(model_size_kb(m_int8) / 1024.0, 2)
    l8, p8, tps8 = _measure_hf_precision(m_int8, tokenizer, eval_texts, gen_prompt)
    points.append(
        PrecisionFrontierPoint(
            precision="Dynamic-INT8",
            bits_per_weight=8.0,
            weight_mb=int8_mb,
            memory_reduction_x=round(fp32_mb / max(1e-6, int8_mb), 2),
            heldout_loss=round(l8, 4),
            heldout_perplexity=round(p8, 2),
            decode_tokens_per_sec=round(tps8, 2),
            elapsed_sec=round(time.perf_counter() - t1, 2),
        )
    )
    del m_fp32, m_int8

    # 3. 4-bit NormalFloat (NF4 packed nibbles + FP16 block absmax scales)
    t2 = time.perf_counter()
    m_nf4: Any = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    m_nf4.eval()
    inject_peft(
        m_nf4,
        method="qlora",
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        rank=4,
        alpha=8.0,
    )
    nf4_mb = round(estimate_weight_bytes(m_nf4) / (1024 * 1024), 2)
    l4, p4, tps4 = _measure_hf_precision(m_nf4, tokenizer, eval_texts, gen_prompt)
    points.append(
        PrecisionFrontierPoint(
            precision="4-bit-NF4",
            bits_per_weight=4.5,
            weight_mb=nf4_mb,
            memory_reduction_x=round(fp32_mb / max(1e-6, nf4_mb), 2),
            heldout_loss=round(l4, 4),
            heldout_perplexity=round(p4, 2),
            decode_tokens_per_sec=round(tps4, 2),
            elapsed_sec=round(time.perf_counter() - t2, 2),
        )
    )

    return PrecisionFrontierReport(
        model_name=model_name,
        eval_samples=len(eval_texts),
        points=points,
    )


__all__ = [
    "PrecisionFrontierPoint",
    "PrecisionFrontierReport",
    "PretrainingScalingReport",
    "ScalingPoint",
    "run_precision_frontier",
    "run_pretraining_scaling_law",
]
