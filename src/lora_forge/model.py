"""Decoder-only Transformer (RMSNorm, RoPE, Causal Attention + KV-Cache, SwiGLU) in PyTorch."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for NanoLLM (supports optional GQA via `n_kv_heads`)."""

    vocab_size: int = 384
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 384
    max_seq_len: int = 256
    dropout: float = 0.05
    n_kv_heads: int | None = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA-style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings (RoPE)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs).repeat_interleave(2, dim=-1)
    sin = torch.sin(freqs).repeat_interleave(2, dim=-1)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated = torch.stack((-x2, x1), dim=-1)
    return rotated.flatten(start_dim=-2)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors."""
    seq_len = q.size(-2)
    c = cos[offset : offset + seq_len].unsqueeze(0).unsqueeze(0)
    s = sin[offset : offset + seq_len].unsqueeze(0).unsqueeze(0)
    q_rot = (q * c) + (_rotate_half(q) * s)
    k_rot = (k * c) + (_rotate_half(k) * s)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and explicit KV-cache support."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        offset = past_kv[0].size(-2) if past_kv is not None else 0
        q, k = apply_rope(q, k, cos, sin, offset=offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)
        new_kv = (k, v)

        total_len = k.size(-2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if seq_len > 1:
            mask = torch.triu(
                torch.full((seq_len, total_len), float("-inf"), device=x.device),
                diagonal=total_len - seq_len + 1,
            )
            scores = scores + mask.unsqueeze(0).unsqueeze(0)

        probs = F.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(out), new_kv


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return out


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block supporting MHA and Grouped-Query Attention."""

    attn: nn.Module

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self._use_gqa = cfg.n_kv_heads is not None and cfg.n_kv_heads < cfg.n_heads
        if self._use_gqa:
            from lora_forge.paged_kv import GroupedQueryAttention

            assert cfg.n_kv_heads is not None
            self.attn = GroupedQueryAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                max_seq_len=cfg.max_seq_len,
            )
        else:
            self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self._use_gqa:
            attn_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv)
        else:
            attn_out, new_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv


@dataclass
class GenerationStats:
    """Autoregressive decoding metrics."""

    token_ids: list[int]
    ttft_ms: float
    total_ms: float
    tokens_generated: int
    tokens_per_sec: float


class NanoLLM(nn.Module):
    """Compact PyTorch decoder-only LLM with RoPE, SwiGLU, and KV-cache generation."""

    cos_cache: torch.Tensor
    sin_cache: torch.Tensor

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.tok_emb(input_ids)
        next_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, new_kv = block(x, self.cos_cache, self.sin_cache, past_kv=pkv)
            next_kvs.append(new_kv)
        logits = self.lm_head(self.final_norm(x))
        return logits, next_kvs

    @torch.inference_mode()
    def generate_with_stats(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 48,
        eos_id: int | None = None,
        use_cache: bool = True,
    ) -> GenerationStats:
        """Greedy autoregressive generation measuring TTFT and decode throughput."""
        self.eval()
        started = time.perf_counter()
        generated: list[int] = []
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        seq = list(prompt_ids)
        ttft_ms = 0.0

        for step in range(max_new_tokens):
            if len(seq) >= self.cfg.max_seq_len:
                break
            if use_cache and past_kvs is not None:
                inp = torch.tensor([[seq[-1]]], dtype=torch.long)
                logits, past_kvs = self.forward(inp, past_kvs=past_kvs)
            elif use_cache:
                inp = torch.tensor([seq], dtype=torch.long)
                logits, past_kvs = self.forward(inp, past_kvs=None)
            else:
                inp = torch.tensor([seq], dtype=torch.long)
                logits, _ = self.forward(inp, past_kvs=None)

            next_tok = int(torch.argmax(logits[0, -1, :]).item())
            if step == 0:
                ttft_ms = (time.perf_counter() - started) * 1000.0
            generated.append(next_tok)
            seq.append(next_tok)
            if eos_id is not None and next_tok == eos_id:
                break

        total_ms = max(0.01, (time.perf_counter() - started) * 1000.0)
        tps = len(generated) / (total_ms / 1000.0)
        return GenerationStats(
            token_ids=generated,
            ttft_ms=round(ttft_ms, 3),
            total_ms=round(total_ms, 3),
            tokens_generated=len(generated),
            tokens_per_sec=round(tps, 2),
        )
