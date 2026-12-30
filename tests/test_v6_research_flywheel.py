"""Tests for lora-forge v6: unified GQA+PagedKV serving, pure-RL GRPO, and Data Flywheel."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from lora_forge.api import create_app
from lora_forge.flywheel_distill import (
    load_flywheel_records,
    parse_patch_json,
    run_flywheel_distillation,
)
from lora_forge.hf_post_train import run_hf_grpo_ablation
from lora_forge.model import ModelConfig, NanoLLM
from lora_forge.paged_kv import PagedKVCache
from lora_forge.serving_engine import (
    BatchRequest,
    PrefixKVBlockCache,
    _ActiveSeq,
    _admit_ready_requests,
    _append_paged_kvs,
    _gather_paged_past_kvs,
    _PagedPoolPeak,
    _step_active_sequences,
    run_continuous_batch_benchmark,
    run_unified_serving_benchmark,
)


def test_nanollm_gqa_kv_shapes_and_unified_serving() -> None:
    cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=8,
        n_kv_heads=2,
        n_layers=2,
        d_ff=128,
        max_seq_len=64,
    )
    model = NanoLLM(cfg)
    inp = torch.randint(0, 128, (1, 6))
    logits, kvs = model(inp)
    assert logits.shape == (1, 6, 128)
    assert len(kvs) == 2
    assert kvs[0][0].shape == (1, 2, 6, 8)  # B, n_kv_heads=2, T=6, head_dim=8

    stats = model.generate_with_stats([1, 2, 3], max_new_tokens=8, use_cache=True)
    assert stats.tokens_generated == 8

    rep = run_unified_serving_benchmark(seed=42)
    assert rep.kv_head_reduction_x == 4.0
    assert rep.paged_memory_savings_x >= 4.0
    assert rep.prefix_hit_rate >= 0.50
    assert rep.compute_ops_reduction_x > 1.0


def test_live_paged_kv_decode_equivalence_and_reclamation() -> None:
    torch.manual_seed(17)
    cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=8,
        n_kv_heads=2,
        n_layers=2,
        d_ff=128,
        max_seq_len=64,
    )
    model = NanoLLM(cfg)
    model.eval()

    # Step-by-step logit and token equivalence across multiple block boundaries (block_size=4).
    prompt = [1, 7, 13, 19, 23, 29, 31]
    paged = PagedKVCache(num_layers=2, num_blocks=16, block_size=4, n_kv_heads=2, head_dim=8)
    with torch.inference_mode():
        inp = torch.tensor([prompt], dtype=torch.long)
        logits_c, kv_c = model(inp)
        logits_p, kv_p = model(inp)
        _append_paged_kvs(paged, "seq", kv_p)
        assert torch.allclose(logits_p, logits_c, atol=1e-6)
        tok_c = int(torch.argmax(logits_c[0, -1]).item())
        tok_p = int(torch.argmax(logits_p[0, -1]).item())
        assert tok_p == tok_c

        for _ in range(12):
            step_c = torch.tensor([[tok_c]], dtype=torch.long)
            step_p = torch.tensor([[tok_p]], dtype=torch.long)
            logits_c, kv_c = model(step_c, past_kvs=kv_c)
            past_len = paged.seq_lengths["seq"]
            logits_p, new_kv_p = model(step_p, past_kvs=_gather_paged_past_kvs(paged, "seq"))
            _append_paged_kvs(paged, "seq", new_kv_p, start_offset=past_len)
            assert torch.allclose(logits_p, logits_c, atol=1e-6)
            tok_c = int(torch.argmax(logits_c[0, -1]).item())
            tok_p = int(torch.argmax(logits_p[0, -1]).item())
            assert tok_p == tok_c

    assert paged.seq_lengths["seq"] == len(prompt) + 12
    assert len(paged.page_tables["seq"]) == 5  # 19 tokens / block_size=4 -> 5 blocks
    paged.free_sequence("seq")
    assert len(paged.free_blocks) == 16

    # Continuous batching with live PagedKVCache matches contiguous tokens and reclaims all blocks.
    prefix = [1, 14, 29, 44, 51, 63, 72, 88]
    reqs = [
        BatchRequest("r1", prefix + [11, 12], max_new_tokens=6, arrival_step=0),
        BatchRequest("r2", prefix + [19, 20, 21], max_new_tokens=14, arrival_step=0),
        BatchRequest("r3", prefix + [31, 32], max_new_tokens=8, arrival_step=1),
    ]
    append_calls = 0
    gather_calls = 0
    live_paged = PagedKVCache(num_layers=2, num_blocks=32, block_size=4, n_kv_heads=2, head_dim=8)
    orig_append = live_paged.append_kv
    orig_gather = live_paged.gather_kv

    def spy_append(*args: object, **kwargs: object) -> None:
        nonlocal append_calls
        append_calls += 1
        orig_append(*args, **kwargs)  # type: ignore[arg-type]

    def spy_gather(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal gather_calls
        gather_calls += 1
        return orig_gather(*args, **kwargs)  # type: ignore[arg-type]

    live_paged.append_kv = spy_append  # type: ignore[method-assign]
    live_paged.gather_kv = spy_gather  # type: ignore[method-assign]

    cont_rep = run_continuous_batch_benchmark(model, reqs, eos_id=3)
    paged_rep = run_continuous_batch_benchmark(model, reqs, eos_id=3, paged_kv=live_paged)
    assert paged_rep.prefix_token_hits == cont_rep.prefix_token_hits
    assert paged_rep.prefix_hit_rate == cont_rep.prefix_hit_rate
    assert paged_rep.static_forward_token_ops == cont_rep.static_forward_token_ops
    assert paged_rep.continuous_forward_token_ops == cont_rep.continuous_forward_token_ops
    assert paged_rep.padding_waste_eliminated_pct == cont_rep.padding_waste_eliminated_pct
    assert paged_rep.compute_ops_reduction_x == cont_rep.compute_ops_reduction_x
    assert paged_rep.total_generated_tokens == cont_rep.total_generated_tokens
    assert append_calls > 0 and gather_calls > 0
    assert len(live_paged.free_blocks) == live_paged.num_blocks
    assert live_paged.page_tables == {}
    assert live_paged.seq_lengths == {}

    # Exact generated token lists match across contiguous and live PagedKVCache step loops.
    def _collect_generated(use_paged: bool) -> dict[str, list[int]]:
        pc = PrefixKVBlockCache(block_tokens=8)
        pending = sorted(reqs, key=lambda r: r.arrival_step)
        active: list[_ActiveSeq] = []
        done: dict[str, list[int]] = {}
        pkv = (
            PagedKVCache(num_layers=2, num_blocks=32, block_size=4, n_kv_heads=2, head_dim=8)
            if use_paged
            else None
        )
        peak = _PagedPoolPeak()
        step_idx = 0
        with torch.inference_mode():
            while pending or active:
                _admit_ready_requests(model, pending, active, pc, step_idx, paged_kv=pkv, peak=peak)
                if use_paged:
                    assert all(seq.kv_cache is None for seq in active)
                before = {seq.req.request_id: seq for seq in active}
                active, _, _ = _step_active_sequences(
                    model, active, eos_id=3, paged_kv=pkv, peak=peak
                )
                active_ids = {seq.req.request_id for seq in active}
                for rid, seq in before.items():
                    if rid not in active_ids:
                        done[rid] = list(seq.generated)
                step_idx += 1
        if pkv is not None:
            assert peak.allocated_blocks > 0
            assert len(pkv.free_blocks) == pkv.num_blocks
        return done

    assert _collect_generated(use_paged=True) == _collect_generated(use_paged=False)

    # Empty batch and duplicate active request_id edge cases.
    empty_paged = PagedKVCache(num_layers=2, num_blocks=8, block_size=4, n_kv_heads=2, head_dim=8)
    empty_rep = run_continuous_batch_benchmark(model, [], paged_kv=empty_paged)
    assert empty_rep.num_requests == 0
    assert len(empty_paged.free_blocks) == 8

    dup_paged = PagedKVCache(num_layers=2, num_blocks=16, block_size=4, n_kv_heads=2, head_dim=8)
    with pytest.raises(ValueError, match="Duplicate active request_id"):
        run_continuous_batch_benchmark(
            model,
            [
                BatchRequest("dup", prefix + [1], max_new_tokens=4, arrival_step=0),
                BatchRequest("dup", prefix + [2], max_new_tokens=4, arrival_step=0),
            ],
            paged_kv=dup_paged,
        )


def test_flywheel_disjoint_split_and_json_parser(tmp_path: Path) -> None:
    jsonl = tmp_path / "fw.jsonl"
    rows = [
        {
            "task_id": "t1",
            "split": "train",
            "resolved": True,
            "prompt_text": "p1",
            "completion_text": "{}",
            "buggy_file": "a.py",
        },
        {
            "task_id": "t2",
            "split": "train",
            "resolved": False,
            "prompt_text": "p2",
            "completion_text": "{}",
            "buggy_file": "b.py",
        },
        {
            "task_id": "t3",
            "split": "eval_heldout",
            "resolved": True,
            "prompt_text": "p3",
            "completion_text": "{}",
            "buggy_file": "c.py",
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    tr, ev = load_flywheel_records(jsonl)
    assert [r["task_id"] for r in tr] == ["t1"]  # unresolved t2 filtered by rejection sampling
    assert [r["task_id"] for r in ev] == ["t3"]

    rows.append(
        {
            "task_id": "t1",
            "split": "eval_heldout",
            "resolved": True,
            "prompt_text": "p1",
            "completion_text": "{}",
            "buggy_file": "a.py",
        }
    )
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        load_flywheel_records(jsonl)

    f, code, ok = parse_patch_json('prefix {"file": "pkg/a.py", "patched_code": "x = 1"} tail')
    assert ok is True and f == "pkg/a.py" and code == "x = 1"


def test_lora_research_summary_endpoint() -> None:
    app = create_app()
    client = TestClient(app)
    res = client.get("/api/research/summary")
    assert res.status_code == 200
    body = res.json()
    assert body["unified_serving"]["kv_head_reduction_x"] == 4.0


@pytest.mark.slow
def test_hf_grpo_pure_rl_ablation_slow() -> None:
    res = run_hf_grpo_ablation(steps=2, group_size=2)
    assert res["sft_assisted_grpo"].pure_rl is False
    assert res["pure_rl_sparse"].pure_rl is True
    assert res["pure_rl_dense_shaped"].pure_rl is True


@pytest.mark.slow
def test_flywheel_distillation_smollm2_slow() -> None:
    fw_path = (
        Path(__file__).resolve().parents[2]
        / "forge-agent"
        / ".forge"
        / "flywheel_trajectories.jsonl"
    )
    rep = run_flywheel_distillation(
        trajectories_path=fw_path,
        epochs=1,
        max_new_tokens=64,
        run_sandbox=False,
    )
    assert rep.train_trajectories >= 4
    assert rep.heldout_tasks >= 2
