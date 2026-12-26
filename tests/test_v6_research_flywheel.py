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
from lora_forge.serving_engine import run_unified_serving_benchmark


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
    assert rep.paged_memory_savings_x > 1.0
    assert rep.compute_ops_reduction_x > 1.0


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
