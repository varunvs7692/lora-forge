"""Tests validating the composite GitHub Action Serving Check (action.yml)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _extract_embedded_script() -> str:
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    marker_start = text.index("python - <<'PY'\n") + len("python - <<'PY'\n")
    marker_end = text.index("\n        PY", marker_start)
    return textwrap.dedent(text[marker_start:marker_end])


def _run_embedded(
    tmp_path: Path,
    payload: dict[str, float],
    min_paged: str,
    min_prefix: str,
) -> tuple[subprocess.CompletedProcess[str], dict[str, str], str]:
    (tmp_path / "lora_serve.json").write_text(json.dumps(payload), encoding="utf-8")
    gh_out = tmp_path / "github_output.txt"
    gh_sum = tmp_path / "github_summary.md"
    gh_out.write_text("", encoding="utf-8")
    gh_sum.write_text("", encoding="utf-8")

    env = {
        **os.environ,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(gh_out),
        "GITHUB_STEP_SUMMARY": str(gh_sum),
        "MIN_PAGED_SAVINGS": min_paged,
        "MIN_PREFIX_HIT_RATE": min_prefix,
    }
    proc = subprocess.run(
        [sys.executable, "-c", _extract_embedded_script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    outputs = dict(
        line.split("=", 1)
        for line in gh_out.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    summary = gh_sum.read_text(encoding="utf-8")
    return proc, outputs, summary


def test_action_yml_structure_and_node24() -> None:
    action_path = ROOT / "action.yml"
    assert action_path.exists()
    text = action_path.read_text(encoding="utf-8")

    assert "using: 'composite'" in text
    assert "actions/setup-python@v7" in text
    assert "loraforge unified-serve --json" in text
    for required in (
        "min-paged-savings:",
        "min-prefix-hit-rate:",
        "passed:",
        "kv-head-reduction-x:",
        "paged-memory-savings-x:",
        "padding-waste-eliminated-pct:",
        "compute-ops-reduction-x:",
        "prefix-hit-rate:",
    ):
        assert required in text

    ast.parse(_extract_embedded_script())


def test_action_yml_embedded_pass_branch(tmp_path: Path) -> None:
    payload = {
        "paged_memory_savings_x": 16.0,
        "prefix_hit_rate": 0.75,
        "kv_head_reduction_x": 4.0,
        "padding_waste_eliminated_pct": 55.71,
        "compute_ops_reduction_x": 2.26,
        "continuous_tokens_per_sec": 680.7,
    }
    proc, outputs, summary = _run_embedded(tmp_path, payload, "4.0", "0.50")
    assert proc.returncode == 0
    assert outputs["passed"] == "true"
    assert float(outputs["paged_memory_savings_x"]) == 16.0
    assert float(outputs["prefix_hit_rate"]) == 0.75
    assert "**PASS**" in summary


def test_action_yml_embedded_fail_branch(tmp_path: Path) -> None:
    payload = {
        "paged_memory_savings_x": 2.5,
        "prefix_hit_rate": 0.30,
        "kv_head_reduction_x": 4.0,
        "padding_waste_eliminated_pct": 40.0,
        "compute_ops_reduction_x": 1.5,
        "continuous_tokens_per_sec": 500.0,
    }
    proc, outputs, summary = _run_embedded(tmp_path, payload, "4.0", "0.50")
    assert proc.returncode == 1
    assert outputs["passed"] == "false"
    assert "**FAIL**" in summary
    assert "paged_memory_savings_x 2.50 < 4.00" in summary
    assert "prefix_hit_rate 0.30 < 0.50" in summary
    assert "Violations:" in proc.stderr


@pytest.mark.parametrize(
    ("min_paged", "min_prefix"),
    [
        ("nan", "0.50"),
        ("inf", "0.50"),
        ("-1.0", "0.50"),
        ("4.0", "nan"),
        ("4.0", "-0.1"),
        ("4.0", "1.5"),
    ],
)
def test_action_yml_rejects_invalid_thresholds(
    tmp_path: Path,
    min_paged: str,
    min_prefix: str,
) -> None:
    payload = {
        "paged_memory_savings_x": 16.0,
        "prefix_hit_rate": 0.75,
        "kv_head_reduction_x": 4.0,
        "padding_waste_eliminated_pct": 55.71,
        "compute_ops_reduction_x": 2.26,
        "continuous_tokens_per_sec": 680.7,
    }
    proc, _, _ = _run_embedded(tmp_path, payload, min_paged, min_prefix)
    assert proc.returncode == 1
    assert "Invalid min-" in proc.stderr
