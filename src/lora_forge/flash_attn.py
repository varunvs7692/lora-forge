"""First-principles FlashAttention-2 tiled online-softmax forward kernel & memory benchmark."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FlashAttentionBenchmark:
    """Numerical equivalence & peak attention-matrix memory comparison."""

    seq_len: int
    n_heads: int
    head_dim: int
    block_q: int
    block_kv: int
    max_abs_diff: float
    naive_attn_matrix_bytes: int
    tiled_work_buffer_bytes: int
    memory_reduction_x: float
    flash_ms: float
    sdpa_ms: float


def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    block_q: int = 32,
    block_kv: int = 32,
) -> torch.Tensor:
    """Compute exact scaled dot-product attention via online-softmax tiling without O(N^2) storage.

    Implements Algorithm 1 (FlashAttention-2 outer Q-loop, inner KV-loop):
      m_new = max(m_i, rowmax(S_ij))
      alpha = exp(m_i - m_new)
      P_ij  = exp(S_ij - m_new)
      l_new = alpha * l_i + rowsum(P_ij)
      O_i   = alpha * O_i + P_ij @ V_j
    followed by final normalization O_i = O_i / l_i.
    """
    bsz, heads, seq_q, d_head = q.shape
    seq_kv = k.shape[2]
    scale = 1.0 / math.sqrt(d_head)

    out = torch.zeros_like(q, dtype=torch.float32)
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)

    for q_start in range(0, seq_q, block_q):
        q_end = min(q_start + block_q, seq_q)
        q_blk = q_f[:, :, q_start:q_end, :]  # (B, H, Br, D)
        br = q_end - q_start

        m_i = torch.full((bsz, heads, br, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((bsz, heads, br, 1), device=q.device, dtype=torch.float32)
        o_acc = torch.zeros((bsz, heads, br, d_head), device=q.device, dtype=torch.float32)

        kv_limit = q_end if causal else seq_kv
        q_idx = torch.arange(q_start, q_end, device=q.device).unsqueeze(1)

        for kv_start in range(0, kv_limit, block_kv):
            kv_end = min(kv_start + block_kv, kv_limit)
            k_blk = k_f[:, :, kv_start:kv_end, :]
            v_blk = v_f[:, :, kv_start:kv_end, :]

            scores = torch.matmul(q_blk, k_blk.transpose(-1, -2)) * scale  # (B, H, Br, Bc)
            if causal and kv_end > q_start:
                k_idx = torch.arange(kv_start, kv_end, device=q.device).unsqueeze(0)
                scores = scores.masked_fill(k_idx > q_idx, float("-inf"))

            row_max = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_i, row_max)

            # Avoid exp(-inf - (-inf)) = nan for fully masked initial prefixes
            safe_m_new = torch.where(torch.isneginf(m_new), torch.zeros_like(m_new), m_new)
            alpha = torch.where(
                torch.isneginf(m_i), torch.zeros_like(m_i), torch.exp(m_i - safe_m_new)
            )
            p_ij = torch.exp(scores - safe_m_new)
            p_ij = torch.where(torch.isneginf(scores), torch.zeros_like(p_ij), p_ij)

            l_new = alpha * l_i + p_ij.sum(dim=-1, keepdim=True)
            o_acc = o_acc * alpha + torch.matmul(p_ij, v_blk)

            m_i = m_new
            l_i = l_new

        out[:, :, q_start:q_end, :] = o_acc / l_i.clamp(min=1e-12)

    return out.to(q.dtype)


def benchmark_flash_attention(
    batch_size: int = 2,
    n_heads: int = 4,
    seq_len: int = 256,
    head_dim: int = 32,
    block_q: int = 32,
    block_kv: int = 32,
) -> FlashAttentionBenchmark:
    """Compare FlashAttention-2 tiled kernel against dense PyTorch SDPA."""
    torch.manual_seed(42)
    q = torch.randn(batch_size, n_heads, seq_len, head_dim)
    k = torch.randn(batch_size, n_heads, seq_len, head_dim)
    v = torch.randn(batch_size, n_heads, seq_len, head_dim)

    t0 = time.perf_counter()
    flash_out = flash_attention_forward(q, k, v, causal=True, block_q=block_q, block_kv=block_kv)
    flash_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    ref_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    sdpa_ms = (time.perf_counter() - t1) * 1000.0

    diff = float((flash_out - ref_out).abs().max().item())
    naive_bytes = batch_size * n_heads * seq_len * seq_len * 4
    tiled_bytes = batch_size * n_heads * block_q * block_kv * 4
    ratio = naive_bytes / max(1, tiled_bytes)

    return FlashAttentionBenchmark(
        seq_len=seq_len,
        n_heads=n_heads,
        head_dim=head_dim,
        block_q=block_q,
        block_kv=block_kv,
        max_abs_diff=diff,
        naive_attn_matrix_bytes=naive_bytes,
        tiled_work_buffer_bytes=tiled_bytes,
        memory_reduction_x=round(ratio, 2),
        flash_ms=round(flash_ms, 2),
        sdpa_ms=round(sdpa_ms, 2),
    )
