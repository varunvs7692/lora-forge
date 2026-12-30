"""Tests for diff-hunk flywheel reconstruction, reward shaping, scaling law, and precision."""

from __future__ import annotations

import json

from lora_forge.dora_qlora import estimate_weight_bytes, inject_peft
from lora_forge.flywheel_distill import parse_diff_hunk_json
from lora_forge.hf_post_train import _score_tool_reward
from lora_forge.model import ModelConfig, NanoLLM
from lora_forge.scaling_frontier import run_pretraining_scaling_law


def test_parse_diff_hunk_json_reconstructs_exact_and_indented_patches() -> None:
    buggy = "def add(x, y):\n    return x - y\n"
    raw_ok = json.dumps(
        {"file": "pkg/a.py", "search": "    return x - y", "replace": "    return x + y"}
    )
    f, code, ok = parse_diff_hunk_json(raw_ok, buggy)
    assert ok is True
    assert f == "pkg/a.py"
    assert code is not None
    assert "x + y" in code

    raw_miss = json.dumps({"file": "pkg/a.py", "search": "nonexistent()", "replace": "pass"})
    f2, code2, ok2 = parse_diff_hunk_json(raw_miss, buggy)
    assert ok2 is True
    assert f2 == "pkg/a.py"
    assert code2 is None


def test_reward_shaping_distinguishes_sparse_from_dense_partial_credit() -> None:
    partial = 'Okay here is {"tool": "search_logs", "svc": "auth-svc"'  # missing closing brace
    r_sparse, ok_s = _score_tool_reward(partial, "auth-svc", reward_mode="sparse")
    r_dense, ok_d = _score_tool_reward(partial, "auth-svc", reward_mode="dense_shaped")
    assert ok_s is False and ok_d is False
    assert r_sparse == 0.0
    assert r_dense > 0.30

    exact = '{"tool": "search_logs", "svc": "auth-svc"}'
    r_s_full, ok_s2 = _score_tool_reward(exact, "auth-svc", reward_mode="sparse")
    r_d_full, ok_d2 = _score_tool_reward(exact, "auth-svc", reward_mode="dense_shaped")
    assert ok_s2 and ok_d2
    assert r_s_full == 1.0
    assert r_d_full == 1.0

    # Edge cases: non-dict JSON, reversed braces, wrong tool, wrong svc, uppercase TOOL substring.
    assert _score_tool_reward("[1, 2, 3]", "auth-svc", reward_mode="sparse") == (0.0, False)
    assert _score_tool_reward("} auth-svc TOOL {", "auth-svc", reward_mode="dense_shaped") == (
        0.4,
        False,
    )
    assert _score_tool_reward(
        '{"tool": "bad_tool", "svc": "other"}', "auth-svc", reward_mode="sparse"
    ) == (0.0, True)
    assert _score_tool_reward(
        '{"tool": "bad_tool", "svc": "other"}', "auth-svc", reward_mode="dense_shaped"
    ) == (0.47, True)
    nested = '{"tool": "search_logs", "svc": "auth-svc", "meta": {"env": "prod"}}'
    assert _score_tool_reward(nested, "auth-svc", reward_mode="sparse") == (1.0, True)
    assert _score_tool_reward(nested, "auth-svc", reward_mode="dense_shaped") == (1.0, True)
    trailing = 'Result: {"tool": "query_metrics", "svc": "auth-svc"} note: {extra}'
    assert _score_tool_reward(trailing, "auth-svc", reward_mode="sparse") == (1.0, True)


def test_pretraining_scaling_law_tracks_flops_and_loss() -> None:
    rep = run_pretraining_scaling_law(epochs=6, seed=42)
    assert len(rep.points) == 3
    assert rep.points[0].compute_flops < rep.points[1].compute_flops < rep.points[2].compute_flops
    assert all(p.val_loss > 0.0 for p in rep.points)
    assert rep.points[2].val_loss < rep.points[0].val_loss
    assert rep.power_law_exponent_alpha < 0.0


def test_nf4_peft_reduces_weight_bytes_on_nanolm() -> None:
    m = NanoLLM(ModelConfig(vocab_size=256, d_model=128, n_heads=4, n_layers=2, d_ff=256))
    fp32_b = estimate_weight_bytes(m)
    inject_peft(m, method="qlora", target_modules=("q_proj", "v_proj", "up_proj", "down_proj"))
    nf4_b = estimate_weight_bytes(m)
    assert nf4_b < fp32_b
