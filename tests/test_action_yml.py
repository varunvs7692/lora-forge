"""Tests validating the composite GitHub Action Serving Check (action.yml)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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

    marker_start = text.index("python - <<'PY'\n") + len("python - <<'PY'\n")
    marker_end = text.index("\n        PY", marker_start)
    snippet = textwrap.dedent(text[marker_start:marker_end])
    ast.parse(snippet)
