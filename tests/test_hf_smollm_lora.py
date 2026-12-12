"""Test real HuggingFace SmolLM2-135M-Instruct LoRA injection, training, save, and merge."""

from __future__ import annotations

from pathlib import Path

import pytest

from lora_forge.hf_lora import run_hf_smol_lora_demo


@pytest.mark.slow
def test_real_smollm2_135m_lora_injection_and_loss_drop(tmp_path: Path) -> None:
    adapter_file = tmp_path / "smol_lora.pt"
    res = run_hf_smol_lora_demo(
        model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
        steps=4,
        lr=1e-3,
        adapter_out=adapter_file,
    )
    assert res.total_params > 100_000_000
    assert res.trainable_pct < 2.0
    assert res.final_loss < res.initial_loss
    assert adapter_file.exists()
    assert res.adapter_size_kb > 10.0
    assert res.adapted_output == res.merged_output
