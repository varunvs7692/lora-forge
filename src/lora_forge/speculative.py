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

    while len(generated) < max_new_tokens and len(seq) < target_model.cfg.max_seq_len:
        remaining = min(
            gamma,
            max_new_tokens - len(generated),
            target_model.cfg.max_seq_len - len(seq),
        )
        if remaining <= 0:
            break

        # 1. Draft proposes up to `remaining` tokens sequentially
        draft_tokens: list[int] = []
        cur_draft_kvs = draft_kvs
        draft_input_tok = seq[-1]
        for _ in range(remaining):
            d_inp = torch.tensor([[draft_input_tok]], dtype=torch.long)
            d_logits, cur_draft_kvs = draft_model(d_inp, past_kvs=cur_draft_kvs)
            d_tok = int(torch.argmax(d_logits[0, -1, :]).item())
            draft_tokens.append(d_tok)
            draft_input_tok = d_tok
            if eos_id is not None and d_tok == eos_id:
                break

        proposed += len(draft_tokens)

        # 2. Target verifies `[seq[-1], *draft_tokens]` in ONE single parallel forward pass
        verify_seq = [seq[-1], *draft_tokens]
        t_inp = torch.tensor([verify_seq], dtype=torch.long)
        base_kv_len = target_kvs[0][0].size(-2) if target_kvs is not None else 0
        t_logits, new_target_kvs = target_model(t_inp, past_kvs=target_kvs)
        target_calls += 1

        # 3. Greedy acceptance check + bonus/correction token from target
        n_accept = 0
        correction_tok: int | None = None
        for idx, d_tok in enumerate(draft_tokens):
            target_pred = int(torch.argmax(t_logits[0, idx, :]).item())
            if target_pred == d_tok:
                n_accept += 1
            else:
                correction_tok = target_pred
                break

        accepted += n_accept
        for idx in range(n_accept):
            tok = draft_tokens[idx]
            generated.append(tok)
            seq.append(tok)
            if eos_id is not None and tok == eos_id:
                correction_tok = None
                break

        if (eos_id is None or not generated or generated[-1] != eos_id) and len(
            generated
        ) < max_new_tokens:
            if correction_tok is None and len(seq) < target_model.cfg.max_seq_len:
                # All draft tokens accepted: emit bonus token from final target position
                correction_tok = int(torch.argmax(t_logits[0, n_accept, :]).item())
            if correction_tok is not None:
                generated.append(correction_tok)
                seq.append(correction_tok)

        # Synchronize both KV-caches to `len(seq) - 1` (leaving last token un-fed for next iter)
        target_keep = base_kv_len + 1 + n_accept
        if target_keep <= len(seq) - 1:
            target_kvs = _slice_kvs(new_target_kvs, target_keep)
        else:
            target_kvs = _slice_kvs(new_target_kvs, len(seq) - 1)

        # Re-sync draft KV-cache cleanly to prefix[:-1]
        if cur_draft_kvs is not None:
            draft_keep = min(cur_draft_kvs[0][0].size(-2), len(seq) - 1)
            draft_kvs = _slice_kvs(cur_draft_kvs, draft_keep)
            if draft_keep < len(seq) - 1:
                missing = torch.tensor([seq[draft_keep:-1]], dtype=torch.long)
                _, draft_kvs = draft_model(missing, past_kvs=draft_kvs)

        if eos_id is not None and generated and generated[-1] == eos_id:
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
