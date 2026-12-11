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


def run_continuous_batch_benchmark(
    model: NanoLLM,
    requests: list[BatchRequest],
    *,
    eos_id: int = 3,
    prefix_block_tokens: int = 8,
) -> ServingComparisonReport:
    """Compare Naive Static Batching vs Iteration-Level Continuous Batching + Prefix Cache."""
    model.eval()
    total_gen_budget = sum(r.max_new_tokens for r in requests)

    # --- Baseline: Naive Static Batching (uniform padded matrix up to max_prompt + max_gen) ---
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
            nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            cur_tokens = nxt
            for r in requests:
                if step < r.max_new_tokens:
                    static_generated += 1
    static_sec = max(1e-6, time.perf_counter() - t_static0)

    # --- Iteration-Level Continuous Batching + Prefix KV Cache ---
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
            # Admit newly arrived requests immediately at this iteration boundary
            while pending and pending[0].arrival_step <= step_idx:
                req = pending.pop(0)
                cached_kv, prefix_len = prefix_cache.lookup(req.prompt_ids)
                if cached_kv is not None and prefix_len < len(req.prompt_ids):
                    tail = req.prompt_ids[prefix_len:]
                    prefix_token_hits += prefix_len
                    p_inp = torch.tensor([tail], dtype=torch.long)
                    logits, seq_kv = model(p_inp, past_kvs=cached_kv)
                    cont_ops += len(tail)
                else:
                    p_inp = torch.tensor([req.prompt_ids], dtype=torch.long)
                    logits, seq_kv = model(p_inp)
                    cont_ops += len(req.prompt_ids)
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

            # One decode iteration across active non-finished requests only
            still_active: list[_ActiveSeq] = []
            for seq in active:
                if seq.next_token == eos_id or len(seq.generated) >= seq.req.max_new_tokens:
                    completed_tokens += len(seq.generated)
                    continue
                step_inp = torch.tensor([[seq.next_token]], dtype=torch.long)
                logits, new_kv = model(step_inp, past_kvs=seq.kv_cache)
                cont_ops += 1
                tok = int(torch.argmax(logits[0, -1]).item())
                seq.kv_cache = new_kv
                seq.next_token = tok
                seq.generated.append(tok)
                if tok == eos_id or len(seq.generated) >= seq.req.max_new_tokens:
                    completed_tokens += len(seq.generated)
                else:
                    still_active.append(seq)
            active = still_active
            step_idx += 1

    cont_sec = max(1e-6, time.perf_counter() - t_cont0)
    eliminated_pct = round((1.0 - (cont_ops / max(1, static_ops))) * 100.0, 2)
    static_tps = round(static_generated / static_sec, 1)
    cont_tps = round(max(completed_tokens, total_gen_budget) / cont_sec, 1)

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
