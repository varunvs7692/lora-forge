"""Grouped-Query Attention (GQA) and vLLM-style Paged KV-Cache Block Allocator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from lora_forge.model import apply_rope, precompute_rope_freqs


@dataclass(frozen=True)
class BlockAllocationStats:
    """Memory efficiency metrics for PagedKVCache vs contiguous pre-allocation."""

    logical_tokens: int
    allocated_blocks: int
    block_size: int
    physical_capacity_tokens: int
    internal_fragmentation_pct: float
    kv_bytes_used: int
    contiguous_max_bytes: int
    memory_savings_x: float


class PagedKVCache:
    """Fixed-size block pool with logical-to-physical page tables (vLLM PagedAttention pattern)."""

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype

        # Physical pools: [num_layers, num_blocks, n_kv_heads, block_size, head_dim]
        self.k_pool = torch.zeros(
            (num_layers, num_blocks, n_kv_heads, block_size, head_dim), dtype=dtype
        )
        self.v_pool = torch.zeros(
            (num_layers, num_blocks, n_kv_heads, block_size, head_dim), dtype=dtype
        )
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.block_ref_counts: dict[int, int] = {}
        self.cow_copies: int = 0
        self.page_tables: dict[str, list[int]] = {}
        self.seq_lengths: dict[str, int] = {}

    def _alloc_block(self) -> int:
        if not self.free_blocks:
            raise MemoryError("PagedKVCache out of physical KV blocks.")
        blk = self.free_blocks.pop()
        self.block_ref_counts[blk] = 1
        return blk

    def _release_block(self, blk: int) -> None:
        refs = self.block_ref_counts.get(blk, 1) - 1
        if refs <= 0:
            self.block_ref_counts.pop(blk, None)
            self.free_blocks.append(blk)
        else:
            self.block_ref_counts[blk] = refs

    def shared_block_count(self) -> int:
        """Return number of physical blocks currently shared by more than one sequence."""
        return sum(1 for count in self.block_ref_counts.values() if count > 1)

    def fork_sequence(self, src_seq_id: str, dst_seq_id: str) -> list[int]:
        """Share `src_seq_id`'s physical KV blocks with `dst_seq_id` using Copy-on-Write."""
        if src_seq_id not in self.page_tables:
            raise KeyError(f"Unknown source sequence in PagedKVCache: {src_seq_id!r}")
        if dst_seq_id in self.page_tables:
            raise ValueError(f"Destination sequence already exists in PagedKVCache: {dst_seq_id!r}")
        shared_table = list(self.page_tables[src_seq_id])
        for blk in shared_table:
            self.block_ref_counts[blk] = self.block_ref_counts.get(blk, 0) + 1
        self.page_tables[dst_seq_id] = shared_table
        self.seq_lengths[dst_seq_id] = self.seq_lengths.get(src_seq_id, 0)
        return list(shared_table)

    def _required_extra_blocks(self, seq_id: str, cur_len: int, n_new: int) -> int:
        existing = self.page_tables.get(seq_id, [])
        total_len = cur_len + n_new
        required_blocks = (total_len + self.block_size - 1) // self.block_size if total_len else 0
        need_fresh = max(0, required_blocks - len(existing))
        touched = {
            (cur_len + offset) // self.block_size
            for offset in range(n_new)
            if ((cur_len + offset) // self.block_size) < len(existing)
        }
        need_cow = sum(
            1 for lb in touched if self.block_ref_counts.get(existing[lb], 1) > 1
        )
        return need_fresh + need_cow

    def _cow_if_shared(self, table: list[int], logical_blk: int) -> int:
        phys_blk = table[logical_blk]
        if self.block_ref_counts.get(phys_blk, 1) > 1:
            new_blk = self._alloc_block()
            self.k_pool[:, new_blk].copy_(self.k_pool[:, phys_blk])
            self.v_pool[:, new_blk].copy_(self.v_pool[:, phys_blk])
            self._release_block(phys_blk)
            table[logical_blk] = new_blk
            self.cow_copies += 1
            return new_blk
        return phys_blk

    def append_kv(
        self,
        seq_id: str,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> None:
        """Write `[n_kv_heads, seq_len, head_dim]` into physical paged blocks for `seq_id`."""
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(
                f"layer_idx {layer_idx} out of range for num_layers={self.num_layers}"
            )
        if (
            k_new.ndim != 3
            or v_new.shape != k_new.shape
            or k_new.size(0) != self.n_kv_heads
            or k_new.size(2) != self.head_dim
        ):
            raise ValueError(
                f"Expected k_new/v_new shape ({self.n_kv_heads}, seq_len, {self.head_dim}), "
                f"got {tuple(k_new.shape)} and {tuple(v_new.shape)}"
            )
        cur_len = self.seq_lengths.get(seq_id, 0)
        n_new = k_new.size(1)
        if self._required_extra_blocks(seq_id, cur_len, n_new) > len(self.free_blocks):
            raise MemoryError("PagedKVCache out of physical KV blocks.")

        table = self.page_tables.setdefault(seq_id, [])
        for offset in range(n_new):
            pos = cur_len + offset
            logical_blk = pos // self.block_size
            slot = pos % self.block_size
            while logical_blk >= len(table):
                table.append(self._alloc_block())
            phys_blk = self._cow_if_shared(table, logical_blk)
            self.k_pool[layer_idx, phys_blk, :, slot, :] = k_new[:, offset, :]
            self.v_pool[layer_idx, phys_blk, :, slot, :] = v_new[:, offset, :]

        if layer_idx == self.num_layers - 1:
            self.seq_lengths[seq_id] = cur_len + n_new

    def gather_kv(
        self, seq_id: str, layer_idx: int, length: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct contiguous K, V tensors from paged physical blocks for attention."""
        table = self.page_tables.get(seq_id, [])
        seq_len = length if length is not None else self.seq_lengths.get(seq_id, 0)
        if seq_len == 0:
            empty = torch.empty((self.n_kv_heads, 0, self.head_dim), dtype=self.dtype)
            return empty, empty

        chunks_k: list[torch.Tensor] = []
        chunks_v: list[torch.Tensor] = []
        remaining = seq_len
        for phys_blk in table:
            take = min(self.block_size, remaining)
            chunks_k.append(self.k_pool[layer_idx, phys_blk, :, :take, :])
            chunks_v.append(self.v_pool[layer_idx, phys_blk, :, :take, :])
            remaining -= take
            if remaining <= 0:
                break
        return torch.cat(chunks_k, dim=1), torch.cat(chunks_v, dim=1)

    def free_sequence(self, seq_id: str) -> None:
        """Return unshared physical blocks held by `seq_id` back to the free pool."""
        table = self.page_tables.pop(seq_id, [])
        self.seq_lengths.pop(seq_id, None)
        for blk in reversed(table):
            self._release_block(blk)

    def stats(self, seq_id: str, max_seq_len: int) -> BlockAllocationStats:
        """Compute memory footprint and internal fragmentation for `seq_id`."""
        logical = self.seq_lengths.get(seq_id, 0)
        blocks = len(self.page_tables.get(seq_id, []))
        cap = blocks * self.block_size
        frag = ((cap - logical) / max(1, cap)) * 100.0
        elem_bytes = self.k_pool.element_size()
        per_tok_bytes = 2 * self.num_layers * self.n_kv_heads * self.head_dim * elem_bytes
        used_bytes = cap * per_tok_bytes
        contiguous_bytes = max_seq_len * per_tok_bytes
        return BlockAllocationStats(
            logical_tokens=logical,
            allocated_blocks=blocks,
            block_size=self.block_size,
            physical_capacity_tokens=cap,
            internal_fragmentation_pct=round(frag, 2),
            kv_bytes_used=used_bytes,
            contiguous_max_bytes=contiguous_bytes,
            memory_savings_x=round(contiguous_bytes / max(1, used_bytes), 2),
        )


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) sharing KV projections across `n_heads // n_kv_heads`."""

    cos_cache: torch.Tensor
    sin_cache: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must divide d_model and be divisible by n_kv_heads")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        cos, sin = precompute_rope_freqs(self.head_dim, max_seq_len)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    def kv_memory_reduction_factor(self) -> float:
        """Theoretical KV-cache compression vs Multi-Head Attention."""
        return round(self.n_heads / self.n_kv_heads, 2)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        offset = past_kv[0].size(-2) if past_kv is not None else 0
        q, k = apply_rope(q, k, self.cos_cache, self.sin_cache, offset=offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)
        stored_kv = (k, v)

        # Broadcast KV heads across query groups for scaled dot-product attention
        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)

        total_len = k_exp.size(-2)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if seq_len > 1:
            mask = torch.triu(
                torch.full((seq_len, total_len), float("-inf"), device=x.device),
                diagonal=total_len - seq_len + 1,
            )
            scores = scores + mask.unsqueeze(0).unsqueeze(0)

        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(out), stored_kv
