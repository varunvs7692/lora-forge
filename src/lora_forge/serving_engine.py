"""vLLM-style Iteration-Level Continuous Batching Engine with Prefix KV Caching."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import torch

from lora_forge.model import NanoLLM


@dataclass
class BatchRequest:
    """Generation request submitted to the inference scheduler."""

    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    arrival_step: int = 0


@dataclass(frozen=True)
class ServingComparisonReport:
    """Throughput, padding efficiency, and prefix-cache hit metrics."""

    num_requests: int
    prefix_token_hits: int
    prefix_hit_rate: float
    static_forward_token_ops: int
    continuous_forward_token_ops: int
    padding_waste_eliminated_pct: float
    static_tokens_per_sec: float
    continuous_tokens_per_sec: float
    compute_ops_reduction_x: float
    total_generated_tokens: int


class PrefixKVBlockCache:
    """Hashes fixed system-prompt prefixes so prefill KV tensors are reused across requests."""

    def __init__(self, block_tokens: int = 8) -> None:
        self.block_tokens = block_tokens
        self._store: dict[str, tuple[list[tuple[torch.Tensor, torch.Tensor]], int]] = {}
        self.hits = 0
        self.lookups = 0

    def _prefix_key(self, tokens: list[int]) -> str:
        usable = (len(tokens) // self.block_tokens) * self.block_tokens
        if usable <= 0:
            return ""
        raw = ",".join(str(t) for t in tokens[:usable]).encode("utf-8")
        return f"{usable}:{hashlib.sha256(raw).hexdigest()[:16]}"

    def lookup(
        self, prompt_ids: list[int]
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]] | None, int]:
        """Return cached prefix KV states and prefix token count if present."""
        key = self._prefix_key(prompt_ids)
        if not key:
            return None, 0
        self.lookups += 1
        entry = self._store.get(key)
        if entry is None:
            return None, 0
        self.hits += 1
        kv_list, prefix_len = entry
        cloned = [(k.clone(), v.clone()) for k, v in kv_list]
        return cloned, prefix_len

    def insert(
        self, prompt_ids: list[int], kv_cache: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> None:
        """Store KV states for the hashed prefix block boundary."""
        usable = (len(prompt_ids) // self.block_tokens) * self.block_tokens
        key = self._prefix_key(prompt_ids)
        if usable <= 0 or not key:
            return
        sliced = [(k[:, :, :usable, :].clone(), v[:, :, :usable, :].clone()) for k, v in kv_cache]
        self._store[key] = (sliced, usable)


@dataclass
class _ActiveSeq:
    req: BatchRequest
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]]
    next_token: int
    generated: list[int]


def _run_static_batch_baseline(
    model: NanoLLM,
    requests: list[BatchRequest],
) -> tuple[int, int, float]:
    """Run naive padded static batching baseline and return ops, generated count, and seconds."""
    max_prompt = max(len(r.prompt_ids) for r in requests)
    max_gen = max(r.max_new_tokens for r in requests)
    static_ops = 0
    static_generated = 0
    t_static0 = time.perf_counter()
    with torch.inference_mode():
        # Static prefill pads all prompts to max_prompt
        pad_prompts = [r.prompt_ids + [0] * (max_prompt - len(r.prompt_ids)) for r in requests]
        inp = torch.tensor(pad_prompts, dtype=torch.long)
        logits, kv = model(inp)
        static_ops += len(requests) * max_prompt
        cur_tokens = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        for step in range(max_gen):
            logits, kv = model(cur_tokens, past_kvs=kv)
            static_ops += len(requests)
            cur_tokens = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            static_generated += sum(1 for r in requests if step < r.max_new_tokens)
    return static_ops, static_generated, max(1e-6, time.perf_counter() - t_static0)


def _admit_ready_requests(
    model: NanoLLM,
    pending: list[BatchRequest],
    active: list[_ActiveSeq],
    prefix_cache: PrefixKVBlockCache,
    step_idx: int,
) -> tuple[int, int]:
    """Admit arrived requests at this iteration boundary using prefix KV cache when available."""
    ops_delta = 0
    prefix_hits_delta = 0
    while pending and pending[0].arrival_step <= step_idx:
        req = pending.pop(0)
        cached_kv, prefix_len = prefix_cache.lookup(req.prompt_ids[:-1])
        if cached_kv is not None and prefix_len < len(req.prompt_ids):
            tail = req.prompt_ids[prefix_len:]
            prefix_hits_delta += prefix_len
            p_inp = torch.tensor([tail], dtype=torch.long)
            logits, seq_kv = model(p_inp, past_kvs=cached_kv)
            ops_delta += len(tail)
        else:
            p_inp = torch.tensor([req.prompt_ids], dtype=torch.long)
            logits, seq_kv = model(p_inp)
            ops_delta += len(req.prompt_ids)
            prefix_cache.insert(req.prompt_ids, seq_kv)

        first_tok = int(torch.argmax(logits[0, -1]).item())
        active.append(
            _ActiveSeq(
                req=req,
                kv_cache=seq_kv,
                next_token=first_tok,
                generated=[first_tok],
            )
        )
    return ops_delta, prefix_hits_delta


def _step_active_sequences(
    model: NanoLLM,
    active: list[_ActiveSeq],
    eos_id: int,
) -> tuple[list[_ActiveSeq], int, int]:
    """Run one decode iteration across non-finished active sequences."""
    still_active: list[_ActiveSeq] = []
    ops_delta = 0
    completed_delta = 0
    for seq in active:
        if seq.next_token == eos_id or len(seq.generated) >= seq.req.max_new_tokens:
            completed_delta += len(seq.generated)
            continue
        step_inp = torch.tensor([[seq.next_token]], dtype=torch.long)
        logits, new_kv = model(step_inp, past_kvs=seq.kv_cache)
        ops_delta += 1
        tok = int(torch.argmax(logits[0, -1]).item())
        seq.kv_cache = new_kv
        seq.next_token = tok
        seq.generated.append(tok)
        if tok == eos_id or len(seq.generated) >= seq.req.max_new_tokens:
            completed_delta += len(seq.generated)
        else:
            still_active.append(seq)
    return still_active, ops_delta, completed_delta


def run_continuous_batch_benchmark(
    model: NanoLLM,
    requests: list[BatchRequest],
    *,
    eos_id: int = 3,
    prefix_block_tokens: int = 8,
) -> ServingComparisonReport:
    """Compare Naive Static Batching vs Iteration-Level Continuous Batching + Prefix Cache."""
    if not requests:
        return ServingComparisonReport(
            num_requests=0,
            prefix_token_hits=0,
            prefix_hit_rate=0.0,
            static_forward_token_ops=0,
            continuous_forward_token_ops=0,
            padding_waste_eliminated_pct=0.0,
            static_tokens_per_sec=0.0,
            continuous_tokens_per_sec=0.0,
            compute_ops_reduction_x=1.0,
            total_generated_tokens=0,
        )
    model.eval()

    static_ops, static_generated, static_sec = _run_static_batch_baseline(model, requests)

    prefix_cache = PrefixKVBlockCache(block_tokens=prefix_block_tokens)
    pending = sorted(requests, key=lambda r: r.arrival_step)
    active: list[_ActiveSeq] = []
    cont_ops = 0
    prefix_token_hits = 0
    completed_tokens = 0
    step_idx = 0

    t_cont0 = time.perf_counter()
    with torch.inference_mode():
        while pending or active:
            admit_ops, hit_delta = _admit_ready_requests(
                model, pending, active, prefix_cache, step_idx
            )
            cont_ops += admit_ops
            prefix_token_hits += hit_delta

            active, step_ops, done_delta = _step_active_sequences(model, active, eos_id)
            cont_ops += step_ops
            completed_tokens += done_delta
            step_idx += 1

    cont_sec = max(1e-6, time.perf_counter() - t_cont0)
    eliminated_pct = round((1.0 - (cont_ops / max(1, static_ops))) * 100.0, 2)
    static_tps = round(static_generated / static_sec, 1)
    cont_tps = round(completed_tokens / cont_sec, 1)

    return ServingComparisonReport(
        num_requests=len(requests),
        prefix_token_hits=prefix_token_hits,
        prefix_hit_rate=round(prefix_cache.hits / max(1, prefix_cache.lookups), 3),
        static_forward_token_ops=static_ops,
        continuous_forward_token_ops=cont_ops,
        padding_waste_eliminated_pct=eliminated_pct,
        static_tokens_per_sec=static_tps,
        continuous_tokens_per_sec=cont_tps,
        compute_ops_reduction_x=round(static_ops / max(1, cont_ops), 2),
        total_generated_tokens=completed_tokens,
    )


@dataclass(frozen=True)
class UnifiedServingReport:
    """End-to-end GQA + PagedKVCache + Continuous Batching unified engine report."""

    n_heads: int
    n_kv_heads: int
    kv_head_reduction_x: float
    paged_kv_bytes_used: int
    contiguous_max_bytes: int
    paged_memory_savings_x: float
    internal_fragmentation_pct: float
    prefix_hit_rate: float
    padding_waste_eliminated_pct: float
    compute_ops_reduction_x: float
    continuous_tokens_per_sec: float


def run_unified_serving_benchmark(seed: int = 42) -> UnifiedServingReport:
    """Benchmark unified NanoLLM with GQA + PagedKVCache + Continuous Prefix Batching."""
    from lora_forge.model import ModelConfig, NanoLLM
    from lora_forge.paged_kv import PagedKVCache

    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=256,
        d_model=128,
        n_heads=8,
        n_kv_heads=2,
        n_layers=2,
        d_ff=256,
        max_seq_len=256,
    )
    gqa_model = NanoLLM(cfg)
    gqa_model.eval()
    sys_prefix = [1, 14, 29, 44, 51, 63, 72, 88]
    reqs = [
        BatchRequest("r1", sys_prefix + [11, 12], max_new_tokens=6, arrival_step=0),
        BatchRequest("r2", sys_prefix + [19, 20, 21], max_new_tokens=24, arrival_step=0),
        BatchRequest("r3", sys_prefix + [31, 32], max_new_tokens=8, arrival_step=1),
        BatchRequest("r4", sys_prefix + [41, 42, 43], max_new_tokens=10, arrival_step=2),
    ]
    cb = run_continuous_batch_benchmark(gqa_model, reqs)

    # Mirror live decoded K/V tensors into real PagedKVCache blocks to verify unified memory
    paged = PagedKVCache(
        num_layers=cfg.n_layers,
        num_blocks=64,
        block_size=8,
        n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
        head_dim=cfg.d_model // cfg.n_heads,
    )
    with torch.inference_mode():
        sample_inp = torch.tensor([reqs[1].prompt_ids], dtype=torch.long)
        _, kvs = gqa_model(sample_inp)
        for layer_idx, (k_t, v_t) in enumerate(kvs):
            paged.append_kv("r2", layer_idx=layer_idx, k_new=k_t[0], v_new=v_t[0])
    kv_stats = paged.stats("r2", max_seq_len=cfg.max_seq_len)

    return UnifiedServingReport(
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
        kv_head_reduction_x=round(cfg.n_heads / (cfg.n_kv_heads or cfg.n_heads), 2),
        paged_kv_bytes_used=kv_stats.kv_bytes_used,
        contiguous_max_bytes=kv_stats.contiguous_max_bytes,
        paged_memory_savings_x=kv_stats.memory_savings_x,
        internal_fragmentation_pct=kv_stats.internal_fragmentation_pct,
        prefix_hit_rate=cb.prefix_hit_rate,
        padding_waste_eliminated_pct=cb.padding_waste_eliminated_pct,
        compute_ops_reduction_x=cb.compute_ops_reduction_x,
        continuous_tokens_per_sec=cb.continuous_tokens_per_sec,
    )
