"""Tests for DPO preference alignment, GRPO RLVR rewards, and exact Speculative Decoding."""

from __future__ import annotations

import copy

import torch

from lora_forge.dataset import all_corpus_texts, build_datasets
from lora_forge.lora import inject_lora, merge_lora
from lora_forge.model import ModelConfig, NanoLLM
from lora_forge.post_train import build_preference_pairs, train_dpo, train_grpo
from lora_forge.speculative import speculative_generate
from lora_forge.tokenizer import BPETokenizer
from lora_forge.trainer import train_instruction_lm


def test_dpo_and_grpo_post_training() -> None:
    torch.manual_seed(42)
    datasets = build_datasets(seed=42)
    tok = BPETokenizer.train(all_corpus_texts(datasets), vocab_size=340)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=160,
        dropout=0.0,
    )
    model = NanoLLM(cfg)
    train_instruction_lm(
        model,
        [*datasets["general_train"], *datasets["tool_train"][:10]],
        tok,
        epochs=25,
        batch_size=16,
        lr=4e-3,
    )
    inject_lora(model, target_modules=("q_proj", "v_proj", "o_proj"), rank=4, alpha=8.0)

    ref_model = copy.deepcopy(model)
    pairs = build_preference_pairs(datasets["tool_train"][:10])
    dpo_res = train_dpo(model, ref_model, pairs, tok, epochs=8, lr=3e-3)
    assert dpo_res.preference_acc >= 0.70
    assert dpo_res.reward_margin > 0.0

    grpo_res = train_grpo(model, datasets["tool_train"], tok, group_size=4, steps=6, lr=1e-3)
    assert grpo_res.steps == 6
    assert grpo_res.final_mean_reward >= 0.0


def test_speculative_decoding_matches_target_exactly() -> None:
    torch.manual_seed(17)
    datasets = build_datasets(seed=42)
    tok = BPETokenizer.train(all_corpus_texts(datasets), vocab_size=340)

    target_cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=3, d_ff=128, dropout=0.0
    )
    draft_cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=1, d_ff=128, dropout=0.0
    )
    target = NanoLLM(target_cfg)
    draft = NanoLLM(draft_cfg)

    # Train target briefly and distill/train draft on same data so acceptance > 0
    train_data = datasets["tool_train"][:16]
    train_instruction_lm(target, train_data, tok, epochs=35, batch_size=16, lr=5e-3)
    train_instruction_lm(draft, train_data, tok, epochs=35, batch_size=16, lr=5e-3)
    merge_lora(target)

    prompt = [tok.bos_id, *tok.encode(train_data[0].prompt), tok.sep_id]
    greedy_stats = target.generate_with_stats(prompt, max_new_tokens=32, eos_id=tok.eos_id)
    spec_stats = speculative_generate(
        target, draft, prompt, max_new_tokens=32, gamma=4, eos_id=tok.eos_id
    )

    assert spec_stats.token_ids == greedy_stats.token_ids
    assert spec_stats.target_forward_calls <= len(greedy_stats.token_ids)
    assert spec_stats.tokens_per_target_call >= 1.0
