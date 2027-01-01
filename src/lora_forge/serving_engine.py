"""vLLM-style Iteration-Level Continuous Batching Engine with Prefix KV Caching."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lora_forge.model import NanoLLM

if TYPE_CHECKING:
    from lora_forge.paged_kv import PagedKVCache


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
    cow_copies: int = 0
    peak_shared_blocks: int = 0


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
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None
    next_token: int
    generated: list[int]


@dataclass
class _PagedPoolPeak:
    allocated_blocks: int = 0
    active_seqs: int = 0
    logical_tokens: int = 0
    shared_blocks: int = 0

    def update(self, paged_kv: PagedKVCache) -> None:
        allocated = sum(len(t) for t in paged_kv.page_tables.values())
        logical = sum(paged_kv.seq_lengths.values())
        shared = paged_kv.shared_block_count()
        if (allocated, logical) > (self.allocated_blocks, self.logical_tokens):
            self.allocated_blocks = allocated
            self.active_seqs = len(paged_kv.page_tables)
            self.logical_tokens = logical
        if shared > self.shared_blocks:
            self.shared_blocks = shared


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


def _gather_paged_past_kvs(
    paged_kv: PagedKVCache,
    seq_id: str,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Reconstruct per-layer batch-1 past KV tuples from physical PagedKVCache blocks."""
    gathered: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(paged_kv.num_layers):
        k_t, v_t = paged_kv.gather_kv(seq_id, layer_idx=layer_idx)
        gathered.append((k_t.unsqueeze(0), v_t.unsqueeze(0)))
    return gathered


def _validate_paged_kv(model: NanoLLM, paged_kv: PagedKVCache) -> None:
    """Ensure PagedKVCache geometry matches the active NanoLLM configuration."""
    exp_kv_heads = model.cfg.n_kv_heads or model.cfg.n_heads
    exp_head_dim = model.cfg.d_model // model.cfg.n_heads
    if paged_kv.num_layers != model.cfg.n_layers:
        raise ValueError(
            f"PagedKVCache num_layers={paged_kv.num_layers} != model n_layers={model.cfg.n_layers}"
        )
    if paged_kv.n_kv_heads != exp_kv_heads or paged_kv.head_dim != exp_head_dim:
        raise ValueError(
            f"PagedKVCache shape (n_kv_heads={paged_kv.n_kv_heads}, head_dim={paged_kv.head_dim}) "
            f"!= model (n_kv_heads={exp_kv_heads}, head_dim={exp_head_dim})"
        )


def _append_paged_kvs(
    paged_kv: PagedKVCache,
    seq_id: str,
    kvs: list[tuple[torch.Tensor, torch.Tensor]],
    start_offset: int = 0,
    end_offset: int | None = None,
) -> None:
    """Append `[start_offset:end_offset]` slice of batch-1 K/V tensors into physical blocks."""
    if len(kvs) != paged_kv.num_layers:
        raise ValueError(f"Expected {paged_kv.num_layers} layer KV pairs, got {len(kvs)}")
    for layer_idx, (k_t, v_t) in enumerate(kvs):
        paged_kv.append_kv(
            seq_id,
            layer_idx=layer_idx,
            k_new=k_t[0, :, start_offset:end_offset, :],
            v_new=v_t[0, :, start_offset:end_offset, :],
        )


def _admit_prefix_hit(
    model: NanoLLM,
    req: BatchRequest,
    paged_kv: PagedKVCache | None,
    cached_kv: list[tuple[torch.Tensor, torch.Tensor]],
    prefix_len: int,
    prefix_key: str,
    prefix_anchors: dict[str, str] | None,
    use_cow: bool,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int, int]:
    tail = req.prompt_ids[prefix_len:]
    p_inp = torch.tensor([tail], dtype=torch.long)
    if paged_kv is not None:
        if use_cow and prefix_anchors is not None and prefix_key in prefix_anchors:
            paged_kv.fork_sequence(prefix_anchors[prefix_key], req.request_id)
        else:
            _append_paged_kvs(paged_kv, req.request_id, cached_kv)
        past_kvs = _gather_paged_past_kvs(paged_kv, req.request_id)
        logits, seq_kv = model(p_inp, past_kvs=past_kvs)
        _append_paged_kvs(paged_kv, req.request_id, seq_kv, start_offset=prefix_len)
    else:
        logits, seq_kv = model(p_inp, past_kvs=cached_kv)
    return logits, seq_kv, len(tail), prefix_len


def _admit_prefix_miss(
    model: NanoLLM,
    req: BatchRequest,
    prefix_cache: PrefixKVBlockCache,
    paged_kv: PagedKVCache | None,
    prefix_key: str,
    prefix_anchors: dict[str, str] | None,
    use_cow: bool,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int, int]:
    p_inp = torch.tensor([req.prompt_ids], dtype=torch.long)
    logits, seq_kv = model(p_inp)
    prefix_cache.insert(req.prompt_ids, seq_kv)
    if paged_kv is not None:
        usable = (len(req.prompt_ids[:-1]) // paged_kv.block_size) * paged_kv.block_size
        if use_cow and prefix_anchors is not None and prefix_key and usable > 0:
            anchor_id = prefix_anchors.setdefault(prefix_key, f"__prefix_{len(prefix_anchors)}")
            if anchor_id not in paged_kv.page_tables:
                _append_paged_kvs(paged_kv, anchor_id, seq_kv, start_offset=0, end_offset=usable)
            paged_kv.fork_sequence(anchor_id, req.request_id)
            _append_paged_kvs(paged_kv, req.request_id, seq_kv, start_offset=usable)
        else:
            _append_paged_kvs(paged_kv, req.request_id, seq_kv)
    return logits, seq_kv, len(req.prompt_ids), 0


def _admit_single_request(
    model: NanoLLM,
    req: BatchRequest,
    prefix_cache: PrefixKVBlockCache,
    paged_kv: PagedKVCache | None,
    prefix_anchors: dict[str, str] | None = None,
) -> tuple[_ActiveSeq, int, int]:
    """Prefill one request using prefix cache and optional live PagedKVCache CoW sharing."""
    if not req.prompt_ids:
        raise ValueError(f"BatchRequest {req.request_id!r} must have non-empty prompt_ids.")
    if paged_kv is not None:
        _validate_paged_kv(model, paged_kv)
        if req.request_id in paged_kv.page_tables:
            raise ValueError(f"Duplicate active request_id in PagedKVCache: {req.request_id!r}")

    use_cow = (
        paged_kv is not None
        and prefix_anchors is not None
        and prefix_cache.block_tokens == paged_kv.block_size
    )
    prefix_key = prefix_cache._prefix_key(req.prompt_ids[:-1])
    try:
        cached_kv, prefix_len = prefix_cache.lookup(req.prompt_ids[:-1])
        if cached_kv is not None and prefix_len < len(req.prompt_ids):
            logits, seq_kv, ops_delta, prefix_hits_delta = _admit_prefix_hit(
                model, req, paged_kv, cached_kv, prefix_len, prefix_key, prefix_anchors, use_cow
            )
        else:
            logits, seq_kv, ops_delta, prefix_hits_delta = _admit_prefix_miss(
                model, req, prefix_cache, paged_kv, prefix_key, prefix_anchors, use_cow
            )
    except Exception:
        if paged_kv is not None:
            paged_kv.free_sequence(req.request_id)
        raise

    first_tok = int(torch.argmax(logits[0, -1]).item())
    seq = _ActiveSeq(
        req=req,
        kv_cache=None if paged_kv is not None else seq_kv,
        next_token=first_tok,
        generated=[first_tok],
    )
    return seq, ops_delta, prefix_hits_delta


def _admit_ready_requests(
    model: NanoLLM,
    pending: list[BatchRequest],
    active: list[_ActiveSeq],
    prefix_cache: PrefixKVBlockCache,
    step_idx: int,
    paged_kv: PagedKVCache | None = None,
    peak: _PagedPoolPeak | None = None,
    prefix_anchors: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Admit arrived requests at this iteration boundary using prefix KV cache when available."""
    ops_delta = 0
    prefix_hits_delta = 0
    while pending and pending[0].arrival_step <= step_idx:
        req = pending.pop(0)
        seq, req_ops, req_hits = _admit_single_request(
            model, req, prefix_cache, paged_kv, prefix_anchors=prefix_anchors
        )
        if paged_kv is not None and peak is not None:
            peak.update(paged_kv)
        active.append(seq)
        ops_delta += req_ops
        prefix_hits_delta += req_hits
    return ops_delta, prefix_hits_delta


def _step_single_sequence(
    model: NanoLLM,
    seq: _ActiveSeq,
    paged_kv: PagedKVCache | None,
) -> int:
    """Decode one token for `seq`, reading/appending live PagedKVCache when configured."""
    step_inp = torch.tensor([[seq.next_token]], dtype=torch.long)
    if paged_kv is not None:
        past_len = paged_kv.seq_lengths[seq.req.request_id]
        past_kvs = _gather_paged_past_kvs(paged_kv, seq.req.request_id)
        logits, new_kv = model(step_inp, past_kvs=past_kvs)
        _append_paged_kvs(paged_kv, seq.req.request_id, new_kv, start_offset=past_len)
    else:
        logits, new_kv = model(step_inp, past_kvs=seq.kv_cache)
        seq.kv_cache = new_kv
    tok = int(torch.argmax(logits[0, -1]).item())
    seq.next_token = tok
    seq.generated.append(tok)
    return tok


def _step_active_sequences(
    model: NanoLLM,
    active: list[_ActiveSeq],
    eos_id: int,
    paged_kv: PagedKVCache | None = None,
    peak: _PagedPoolPeak | None = None,
) -> tuple[list[_ActiveSeq], int, int]:
    """Run one decode iteration across non-finished active sequences."""
    still_active: list[_ActiveSeq] = []
    ops_delta = 0
    completed_delta = 0
    for seq in active:
        if seq.next_token == eos_id or len(seq.generated) >= seq.req.max_new_tokens:
            completed_delta += len(seq.generated)
            if paged_kv is not None:
                paged_kv.free_sequence(seq.req.request_id)
            continue
        tok = _step_single_sequence(model, seq, paged_kv)
        if paged_kv is not None and peak is not None:
            peak.update(paged_kv)
        ops_delta += 1
        if tok == eos_id or len(seq.generated) >= seq.req.max_new_tokens:
            completed_delta += len(seq.generated)
            if paged_kv is not None:
                paged_kv.free_sequence(seq.req.request_id)
        else:
            still_active.append(seq)
    return still_active, ops_delta, completed_delta


def _release_prefix_anchors(
    paged_kv: PagedKVCache | None,
    prefix_anchors: dict[str, str] | None,
) -> None:
    if paged_kv is None or not prefix_anchors:
        return
    for anchor_id in prefix_anchors.values():
        paged_kv.free_sequence(anchor_id)


def _execute_continuous_batch(
    model: NanoLLM,
    requests: list[BatchRequest],
    *,
    eos_id: int = 3,
    prefix_block_tokens: int = 8,
    paged_kv: PagedKVCache | None = None,
    enable_prefix_cow: bool = False,
) -> tuple[ServingComparisonReport, _PagedPoolPeak]:
    """Execute static baseline vs continuous batching and return metrics plus peak paged stats."""
    peak = _PagedPoolPeak()
    if not requests:
        return (
            ServingComparisonReport(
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
            ),
            peak,
        )
    if paged_kv is not None:
        _validate_paged_kv(model, paged_kv)
    if any(not req.prompt_ids for req in requests):
        raise ValueError("All BatchRequest entries must have non-empty prompt_ids.")
    model.eval()

    static_ops, static_generated, static_sec = _run_static_batch_baseline(model, requests)

    prefix_cache = PrefixKVBlockCache(block_tokens=prefix_block_tokens)
    prefix_anchors: dict[str, str] | None = (
        {} if (paged_kv is not None and enable_prefix_cow) else None
    )
    cow_start = paged_kv.cow_copies if paged_kv is not None else 0
    pending = sorted(requests, key=lambda r: r.arrival_step)
    active: list[_ActiveSeq] = []
    cont_ops = 0
    prefix_token_hits = 0
    completed_tokens = 0
    step_idx = 0

    t_cont0 = time.perf_counter()
    try:
        with torch.inference_mode():
            while pending or active:
                admit_ops, hit_delta = _admit_ready_requests(
                    model,
                    pending,
                    active,
                    prefix_cache,
                    step_idx,
                    paged_kv=paged_kv,
                    peak=peak,
                    prefix_anchors=prefix_anchors,
                )
                cont_ops += admit_ops
                prefix_token_hits += hit_delta

                active, step_ops, done_delta = _step_active_sequences(
                    model,
                    active,
                    eos_id,
                    paged_kv=paged_kv,
                    peak=peak,
                )
                cont_ops += step_ops
                completed_tokens += done_delta
                step_idx += 1
    except Exception:
        if paged_kv is not None:
            for seq in active:
                paged_kv.free_sequence(seq.req.request_id)
        raise
    finally:
        _release_prefix_anchors(paged_kv, prefix_anchors)

    cont_sec = max(1e-6, time.perf_counter() - t_cont0)
    eliminated_pct = round((1.0 - (cont_ops / max(1, static_ops))) * 100.0, 2)
    static_tps = round(static_generated / static_sec, 1)
    cont_tps = round(completed_tokens / cont_sec, 1)
    cow_delta = (paged_kv.cow_copies - cow_start) if paged_kv is not None else 0

    report = ServingComparisonReport(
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
        cow_copies=cow_delta,
        peak_shared_blocks=peak.shared_blocks,
    )
    return report, peak


def run_continuous_batch_benchmark(
    model: NanoLLM,
    requests: list[BatchRequest],
    *,
    eos_id: int = 3,
    prefix_block_tokens: int = 8,
    paged_kv: PagedKVCache | None = None,
    enable_prefix_cow: bool = False,
) -> ServingComparisonReport:
    """Compare Naive Static Batching vs Iteration-Level Continuous Batching + Prefix Cache."""
    report, _ = _execute_continuous_batch(
        model,
        requests,
        eos_id=eos_id,
        prefix_block_tokens=prefix_block_tokens,
        paged_kv=paged_kv,
        enable_prefix_cow=enable_prefix_cow,
    )
    return report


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
    cow_copies: int = 0
    peak_shared_blocks: int = 0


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
    paged = PagedKVCache(
        num_layers=cfg.n_layers,
        num_blocks=64,
        block_size=8,
        n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
        head_dim=cfg.d_model // cfg.n_heads,
    )
    cb, peak = _execute_continuous_batch(
        gqa_model, reqs, paged_kv=paged, enable_prefix_cow=True
    )

    elem_bytes = paged.k_pool.element_size()
    per_tok_bytes = 2 * paged.num_layers * paged.n_kv_heads * paged.head_dim * elem_bytes
    physical_cap = peak.allocated_blocks * paged.block_size
    used_bytes = physical_cap * per_tok_bytes
    contiguous_max_bytes = peak.active_seqs * cfg.max_seq_len * per_tok_bytes
    savings_x = round(contiguous_max_bytes / max(1, used_bytes), 2) if used_bytes > 0 else 1.0
    frag_pct = (
        round(((physical_cap - peak.logical_tokens) / max(1, physical_cap)) * 100.0, 2)
        if physical_cap > 0
        else 0.0
    )

    return UnifiedServingReport(
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads or cfg.n_heads,
        kv_head_reduction_x=round(cfg.n_heads / (cfg.n_kv_heads or cfg.n_heads), 2),
        paged_kv_bytes_used=used_bytes,
        contiguous_max_bytes=contiguous_max_bytes,
        paged_memory_savings_x=savings_x,
        internal_fragmentation_pct=frag_pct,
        prefix_hit_rate=cb.prefix_hit_rate,
        padding_waste_eliminated_pct=cb.padding_waste_eliminated_pct,
        compute_ops_reduction_x=cb.compute_ops_reduction_x,
        continuous_tokens_per_sec=cb.continuous_tokens_per_sec,
        cow_copies=cb.cow_copies,
        peak_shared_blocks=cb.peak_shared_blocks,
    )
