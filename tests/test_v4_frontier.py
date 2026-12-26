"""Tests for FlashAttention-2, DoRA, NF4 QLoRA, Continuous Batching, and HF Self-Speculative."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from lora_forge.dora_qlora import (
    DoRALinear,
    NF4QLoRALinear,
    estimate_weight_bytes,
    inject_peft,
    merge_peft,
)
from lora_forge.flash_attn import benchmark_flash_attention
from lora_forge.hf_lora import build_structured_tool_split
from lora_forge.hf_post_train import run_hf_self_speculative
from lora_forge.model import ModelConfig, NanoLLM
from lora_forge.serving_engine import BatchRequest, run_continuous_batch_benchmark


def test_flash_attention_matches_pytorch_sdpa_and_cuts_memory() -> None:
    res = benchmark_flash_attention(seq_len=128, n_heads=4, head_dim=32, block_q=32, block_kv=32)
    assert res.max_abs_diff < 1e-5
    assert res.memory_reduction_x == 16.0
    assert res.tiled_work_buffer_bytes < res.naive_attn_matrix_bytes


def test_dora_and_nf4_qlora_forward_merge_and_memory() -> None:
    torch.manual_seed(7)
    base = nn.Linear(64, 64, bias=True)
    dora = DoRALinear(base, rank=4, alpha=8.0)
    x = torch.randn(3, 64)
    # After training step, DoRA merged output must equal unmerged forward
    opt = torch.optim.AdamW(dora.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        loss = dora(x).pow(2).mean()
        loss.backward()
        opt.step()
    y_unmerged = dora(x)
    y_merged = dora.merge_to_linear()(x)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-5)

    # NF4 QLoRA must store packed uint8 + scales in far fewer bytes than FP32 base
    fp32_mod = nn.Sequential(nn.Linear(128, 128, bias=False))
    fp32_mod[0].__class__ = nn.Linear
    # Compare raw model with q_proj target
    tiny_model = nn.Module()
    tiny_model.q_proj = nn.Linear(128, 128, bias=False)
    fp32_bytes = estimate_weight_bytes(tiny_model)
    inject_peft(tiny_model, method="qlora", target_modules=("q_proj",), rank=4, block_size=32)
    qlora_layer = tiny_model.q_proj
    assert isinstance(qlora_layer, NF4QLoRALinear)
    qlora_bytes = estimate_weight_bytes(tiny_model)
    assert qlora_bytes < fp32_bytes * 0.4
    out = qlora_layer(torch.randn(2, 128))
    out.sum().backward()
    assert qlora_layer.lora_A.grad is not None
    assert qlora_layer.lora_B.grad is not None
    assert merge_peft(tiny_model) == 1


def test_continuous_batching_prefix_cache_reduces_ops() -> None:
    torch.manual_seed(0)
    m = NanoLLM(ModelConfig(vocab_size=128, d_model=64, n_heads=2, n_layers=2, d_ff=128))
    prefix = [1, 5, 9, 13, 17, 21, 25, 29]
    reqs = [
        BatchRequest("a", prefix + [31, 32], max_new_tokens=4, arrival_step=0),
        BatchRequest("b", prefix + [41, 42, 43], max_new_tokens=16, arrival_step=0),
        BatchRequest("c", prefix + [51, 52], max_new_tokens=5, arrival_step=1),
    ]
    report = run_continuous_batch_benchmark(m, reqs, eos_id=3, prefix_block_tokens=8)
    assert report.prefix_token_hits > 0
    assert report.padding_waste_eliminated_pct > 25.0
    assert report.compute_ops_reduction_x > 1.3


def test_continuous_batching_edge_cases() -> None:
    torch.manual_seed(0)
    m = NanoLLM(ModelConfig(vocab_size=128, d_model=64, n_heads=2, n_layers=2, d_ff=128))
    empty = run_continuous_batch_benchmark(m, [], eos_id=3, prefix_block_tokens=8)
    assert empty.num_requests == 0
    assert empty.compute_ops_reduction_x == 1.0
    assert empty.total_generated_tokens == 0

    # Exact block-length prompts must never inflate prefix_hit_rate without reusing KV tokens.
    prefix = [1, 5, 9, 13, 17, 21, 25, 29]
    reqs = [
        BatchRequest("exact1", prefix, max_new_tokens=3, arrival_step=0),
        BatchRequest("exact2", prefix, max_new_tokens=3, arrival_step=0),
        BatchRequest("longer", prefix + [31, 32], max_new_tokens=3, arrival_step=1),
    ]
    report = run_continuous_batch_benchmark(m, reqs, eos_id=3, prefix_block_tokens=8)
    assert report.prefix_token_hits == 8
    assert report.prefix_hit_rate == 1.0


@pytest.mark.slow
def test_tool_split_has_zero_entity_overlap_and_hf_self_speculative_exact() -> None:
    train_set, eval_set = build_structured_tool_split()
    train_svcs = {ex.expected["svc"] for ex in train_set}
    eval_svcs = {ex.expected["svc"] for ex in eval_set}
    assert train_svcs.isdisjoint(eval_svcs)

    spec = run_hf_self_speculative(max_new_tokens=20, draft_layers=24, gamma=4)
    assert spec.exact_match_with_target is True
    assert spec.generated_tokens >= 16
    assert spec.acceptance_rate > 0.10
    assert spec.tokens_per_target_pass >= 1.4
    assert any(tok in spec.output_text for tok in ("def ", "if ", "return"))
