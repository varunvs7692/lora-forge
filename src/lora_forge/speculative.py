"""Exact greedy Speculative Decoding (Draft + Parallel Target Verification with KV-Cache)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from lora_forge.model import NanoLLM


@dataclass(frozen=True)
class SpeculativeStats:
    """Throughput and acceptance statistics from speculative decoding."""

    token_ids: list[int]
    total_ms: float
    tokens_generated: int
    tokens_per_sec: float
    target_forward_calls: int
    proposed_draft_tokens: int
    accepted_draft_tokens: int
    acceptance_rate: float
    tokens_per_target_call: float


def _slice_kvs(
    kvs: list[tuple[torch.Tensor, torch.Tensor]],
    keep_len: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Truncate cached key/value tensors to `keep_len` after rejected draft tokens."""
    return [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in kvs]


def _hit_eos(generated: list[int], eos_id: int | None) -> bool:
    """Return True when generation ended on `eos_id`."""
    return eos_id is not None and bool(generated) and generated[-1] == eos_id


def _propose_draft_tokens(
    draft_model: NanoLLM,
    start_token: int,
    draft_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
    remaining: int,
    eos_id: int | None,
) -> tuple[list[int], list[tuple[torch.Tensor, torch.Tensor]] | None]:
    """Draft proposes up to `remaining` greedy tokens sequentially."""
    draft_tokens: list[int] = []
    cur_draft_kvs = draft_kvs
    draft_input_tok = start_token
    for _ in range(remaining):
        d_inp = torch.tensor([[draft_input_tok]], dtype=torch.long)
        d_logits, cur_draft_kvs = draft_model(d_inp, past_kvs=cur_draft_kvs)
        d_tok = int(torch.argmax(d_logits[0, -1, :]).item())
        draft_tokens.append(d_tok)
        draft_input_tok = d_tok
        if eos_id is not None and d_tok == eos_id:
            break
    return draft_tokens, cur_draft_kvs


def _count_greedy_accepts(
    draft_tokens: list[int],
    t_logits: torch.Tensor,
) -> tuple[int, int | None]:
    """Compare draft proposals against parallel target logits and return mismatch correction."""
    n_accept = 0
    for idx, d_tok in enumerate(draft_tokens):
        target_pred = int(torch.argmax(t_logits[0, idx, :]).item())
        if target_pred != d_tok:
            return n_accept, target_pred
        n_accept += 1
    return n_accept, None


def _append_verified_tokens(
    generated: list[int],
    seq: list[int],
    draft_tokens: list[int],
    n_accept: int,
    correction_tok: int | None,
    t_logits: torch.Tensor,
    max_new_tokens: int,
    max_seq_len: int,
    eos_id: int | None,
) -> None:
    """Append accepted draft tokens plus target correction or bonus token."""
    for idx in range(n_accept):
        tok = draft_tokens[idx]
        generated.append(tok)
        seq.append(tok)
        if eos_id is not None and tok == eos_id:
            return

    if _hit_eos(generated, eos_id) or len(generated) >= max_new_tokens:
        return
    if correction_tok is None and len(seq) < max_seq_len:
        # All draft tokens accepted: emit bonus token from final target position
        correction_tok = int(torch.argmax(t_logits[0, n_accept, :]).item())
    if correction_tok is not None:
        generated.append(correction_tok)
        seq.append(correction_tok)


def _sync_kv_caches(
    new_target_kvs: list[tuple[torch.Tensor, torch.Tensor]],
    base_kv_len: int,
    n_accept: int,
    draft_model: NanoLLM,
    prev_draft_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
    cur_draft_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
    seq: list[int],
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]] | None,
]:
    """Synchronize target and draft KV-caches to `len(seq) - 1`."""
    keep_limit = len(seq) - 1
    target_keep = min(base_kv_len + 1 + n_accept, keep_limit)
    target_kvs = _slice_kvs(new_target_kvs, target_keep)

    draft_kvs = prev_draft_kvs
    if cur_draft_kvs is not None:
        draft_keep = min(cur_draft_kvs[0][0].size(-2), keep_limit)
        draft_kvs = _slice_kvs(cur_draft_kvs, draft_keep)
        if draft_keep < keep_limit:
            missing = torch.tensor([seq[draft_keep:-1]], dtype=torch.long)
            _, draft_kvs = draft_model(missing, past_kvs=draft_kvs)
    return target_kvs, draft_kvs


@torch.inference_mode()
def speculative_generate(
    target_model: NanoLLM,
    draft_model: NanoLLM,
    prompt_ids: list[int],
    max_new_tokens: int = 44,
    gamma: int = 4,
    eos_id: int | None = None,
) -> SpeculativeStats:
    """Decode autoregressively using draft proposals verified in parallel by target model.

    Guarantees exact greedy equivalence with `target_model.generate_with_stats`.
    """
    target_model.eval()
    draft_model.eval()
    started = time.perf_counter()

    seq = list(prompt_ids)
    generated: list[int] = []
    target_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    draft_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    target_calls = 0
    proposed = 0
    accepted = 0

    # Prime KV-caches on initial prompt except final token so target predicts first step cleanly
    if len(seq) > 1:
        prefix = torch.tensor([seq[:-1]], dtype=torch.long)
        _, target_kvs = target_model(prefix, past_kvs=None)
        _, draft_kvs = draft_model(prefix, past_kvs=None)

    max_seq_len = target_model.cfg.max_seq_len
    while len(generated) < max_new_tokens and len(seq) < max_seq_len:
        remaining = min(gamma, max_new_tokens - len(generated), max_seq_len - len(seq))
        if remaining <= 0:
            break

        # 1. Draft proposes up to `remaining` tokens sequentially
        draft_tokens, cur_draft_kvs = _propose_draft_tokens(
            draft_model, seq[-1], draft_kvs, remaining, eos_id
        )
        proposed += len(draft_tokens)

        # 2. Target verifies `[seq[-1], *draft_tokens]` in ONE single parallel forward pass
        t_inp = torch.tensor([[seq[-1], *draft_tokens]], dtype=torch.long)
        base_kv_len = target_kvs[0][0].size(-2) if target_kvs is not None else 0
        t_logits, new_target_kvs = target_model(t_inp, past_kvs=target_kvs)
        target_calls += 1

        # 3. Greedy acceptance check + bonus/correction token from target
        n_accept, correction_tok = _count_greedy_accepts(draft_tokens, t_logits)
        accepted += n_accept
        _append_verified_tokens(
            generated,
            seq,
            draft_tokens,
            n_accept,
            correction_tok,
            t_logits,
            max_new_tokens,
            max_seq_len,
            eos_id,
        )

        # 4. Synchronize both KV-caches to `len(seq) - 1`
        target_kvs, draft_kvs = _sync_kv_caches(
            new_target_kvs, base_kv_len, n_accept, draft_model, draft_kvs, cur_draft_kvs, seq
        )
        if _hit_eos(generated, eos_id):
            break

    total_ms = max(0.01, (time.perf_counter() - started) * 1000.0)
    tps = len(generated) / (total_ms / 1000.0)
    return SpeculativeStats(
        token_ids=generated,
        total_ms=round(total_ms, 3),
        tokens_generated=len(generated),
        tokens_per_sec=round(tps, 1),
        target_forward_calls=target_calls,
        proposed_draft_tokens=proposed,
        accepted_draft_tokens=accepted,
        acceptance_rate=round(accepted / max(1, proposed), 4),
        tokens_per_target_call=round(len(generated) / max(1, target_calls), 2),
    )
