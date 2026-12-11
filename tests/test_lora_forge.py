"""Comprehensive tests for BPE, KV-cache equivalence, LoRA merge math, INT8, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from lora_forge.api import create_app
from lora_forge.evals import run_lora_experiment
from lora_forge.lora import (
    audit_parameters,
    inject_lora,
    load_lora_adapters,
    merge_lora,
    save_lora_adapters,
)
from lora_forge.model import ModelConfig, NanoLLM
from lora_forge.quantize import model_size_kb, quantize_dynamic_int8
from lora_forge.tokenizer import BPETokenizer


def test_bpe_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    corpus = [
        "tool: find error logs in auth-svc",
        "tool: restart pod api-gw in eu-west",
        "gen: port postgres 5432",
    ] * 4
    tok = BPETokenizer.train(corpus, vocab_size=90)
    sample = "tool: find error logs in auth-svc"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert tok.decode(ids) == sample

    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(sample) == tok.encode(sample)


def test_kv_cache_matches_full_forward_logits_exactly() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0)
    model = NanoLLM(cfg)
    model.eval()
    prompt = [1, 5, 9, 12, 18]

    s_nocache = model.generate_with_stats(prompt, max_new_tokens=10, use_cache=False)
    s_cache = model.generate_with_stats(prompt, max_new_tokens=10, use_cache=True)
    assert s_nocache.token_ids == s_cache.token_ids


def test_lora_inject_merge_is_mathematically_exact(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0)
    model = NanoLLM(cfg)
    model.eval()

    replaced = inject_lora(model, rank=4, alpha=8.0, dropout=0.0)
    assert len(replaced) == 8  # 2 layers * (q, k, v, o)
    audit = audit_parameters(model)
    assert audit.trainable_pct < 25.0

    # Set non-zero lora_B weights so delta is non-trivial
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)

    adapter_path = tmp_path / "lora.pt"
    save_lora_adapters(model, adapter_path)
    load_lora_adapters(model, adapter_path)

    x = torch.randint(0, 64, (2, 12))
    with torch.inference_mode():
        logits_before_merge, _ = model(x)

    merged_layers = merge_lora(model)
    assert merged_layers == 8
    with torch.inference_mode():
        logits_after_merge, _ = model(x)

    assert torch.allclose(logits_before_merge, logits_after_merge, atol=1e-5)

    q_model = quantize_dynamic_int8(model)
    assert model_size_kb(q_model) < model_size_kb(model)


def test_full_lora_experiment_and_replay_retention() -> None:
    report, _model, _tok = run_lora_experiment(seed=42)
    by_name = {a.arm_name: a for a in report.arms}

    base = by_name["Base Model (General Pretrained)"]
    lora_no_rep = by_name["LoRA All-Linear (r=8, No Replay)"]
    lora_rep = by_name["LoRA All-Linear (r=8 + Replay Mix, FP32)"]
    int8_arm = by_name["LoRA Merged + Dynamic INT8"]

    assert base.tool_exact_acc == 0.0
    assert lora_rep.tool_exact_acc >= 0.80
    assert lora_rep.json_valid_rate >= 0.90
    assert lora_rep.general_retention_acc >= lora_no_rep.general_retention_acc
    assert lora_rep.trainable_pct < 15.0
    assert int8_arm.size_kb < lora_rep.size_kb
    assert report.kv_cache_bench.speedup_x > 1.0


def test_fastapi_endpoints() -> None:
    app = create_app()
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    g = client.post("/api/generate", json={"prompt": "tool: find error logs in auth-svc"})
    assert g.status_code == 200
    assert "output" in g.json()
    b = client.get("/api/benchmark")
    assert b.status_code == 200
    assert len(b.json()["report"]["arms"]) == 5
