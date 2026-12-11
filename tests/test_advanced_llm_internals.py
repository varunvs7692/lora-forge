"""Tests for GQA, Paged KV-Cache block allocation, Sparse MoE routing, and NF4 quantization."""

from __future__ import annotations

import torch
import torch.nn as nn

from lora_forge.moe import SparseMoELayer
from lora_forge.nf4 import benchmark_nf4_layer, dequantize_nf4, quantize_nf4
from lora_forge.paged_kv import GroupedQueryAttention, PagedKVCache


def test_gqa_and_paged_kv_cache_equivalence_and_memory() -> None:
    torch.manual_seed(42)
    gqa = GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=2, max_seq_len=128)
    assert gqa.kv_memory_reduction_factor() == 4.0

    # Compare full-sequence forward vs incremental step-by-step GQA + PagedKVCache
    x = torch.randn(1, 10, 64)
    full_out, (k_full, v_full) = gqa(x)

    paged = PagedKVCache(num_layers=1, num_blocks=16, block_size=4, n_kv_heads=2, head_dim=8)
    paged.append_kv("req_1", layer_idx=0, k_new=k_full[0], v_new=v_full[0])
    k_gathered, v_gathered = paged.gather_kv("req_1", layer_idx=0)
    assert torch.allclose(k_full[0], k_gathered, atol=1e-6)
    assert torch.allclose(v_full[0], v_gathered, atol=1e-6)

    stats = paged.stats("req_1", max_seq_len=128)
    assert stats.allocated_blocks == 3  # 10 tokens / block_size=4 -> 3 blocks (12 slots)
    assert stats.memory_savings_x > 8.0

    paged.free_sequence("req_1")
    assert len(paged.free_blocks) == 16

    # Incremental check matches full_out on last token
    _, prefix_kv = gqa(x[:, :9, :])
    last_out, _ = gqa(x[:, 9:, :], past_kv=prefix_kv)
    assert torch.allclose(full_out[:, 9:, :], last_out, atol=1e-5)


def test_sparse_moe_routing_and_load_balance() -> None:
    torch.manual_seed(7)
    moe = SparseMoELayer(d_model=64, d_ff=128, num_experts=4, top_k=2)
    x = torch.randn(2, 12, 64)
    out, aux_loss, stats = moe(x)
    assert out.shape == x.shape
    assert float(aux_loss.item()) > 0.0
    assert abs(sum(stats.expert_fractions) - 1.0) < 1e-2


def test_nf4_quantization_compression_and_fidelity() -> None:
    torch.manual_seed(9)
    linear = nn.Linear(128, 256, bias=False)
    nn.init.normal_(linear.weight, mean=0.0, std=0.02)

    q = quantize_nf4(linear.weight, block_size=32)
    recon = dequantize_nf4(q)
    assert recon.shape == linear.weight.shape

    stats = benchmark_nf4_layer(linear, block_size=32)
    assert stats.compression_ratio_x >= 6.5
    assert stats.cosine_similarity >= 0.99
