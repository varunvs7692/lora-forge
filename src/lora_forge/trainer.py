"""Instruction-masked causal LM trainer for base pretraining, Full FT, and LoRA."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from lora_forge.dataset import Example
from lora_forge.model import NanoLLM
from lora_forge.tokenizer import BPETokenizer


@dataclass(frozen=True)
class TrainResult:
    """Training telemetry returned after fitting a model or LoRA adapter."""

    final_loss: float
    train_sec: float
    epochs: int


def encode_instruction_batch(
    batch: list[Example],
    tokenizer: BPETokenizer,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `<bos> prompt <sep> target <eos>` with `-100` loss masking on prompt tokens."""
    seqs: list[list[int]] = []
    labels_list: list[list[int]] = []

    for ex in batch:
        prompt_ids = [tokenizer.bos_id, *tokenizer.encode(ex.prompt), tokenizer.sep_id]
        target_ids = [*tokenizer.encode(ex.target), tokenizer.eos_id]
        full = (prompt_ids + target_ids)[:max_seq_len]
        # Shift for next-token prediction; mask prompt tokens so loss trains only on target
        inp = full[:-1]
        tgt = full[1:]
        prompt_mask_len = max(0, len(prompt_ids) - 1)
        masked_tgt = [
            -100 if idx < prompt_mask_len else tok for idx, tok in enumerate(tgt)
        ]
        seqs.append(inp)
        labels_list.append(masked_tgt)

    max_len = max(len(s) for s in seqs)
    padded_x = torch.full((len(seqs), max_len), tokenizer.pad_id, dtype=torch.long)
    padded_y = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for row, (inp, tgt) in enumerate(zip(seqs, labels_list, strict=True)):
        padded_x[row, : len(inp)] = torch.tensor(inp, dtype=torch.long)
        padded_y[row, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    return padded_x, padded_y


def train_instruction_lm(
    model: NanoLLM,
    examples: list[Example],
    tokenizer: BPETokenizer,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 3e-3,
    seed: int = 42,
) -> TrainResult:
    """Train trainable parameters of `model` on masked instruction examples."""
    rng = random.Random(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Model has zero trainable parameters.")

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    started = time.perf_counter()
    final_loss = 0.0
    model.train()

    for _ in range(epochs):
        shuffled = list(examples)
        rng.shuffle(shuffled)
        epoch_loss = 0.0
        steps = 0
        for i in range(0, len(shuffled), batch_size):
            batch = shuffled[i : i + batch_size]
            x, y = encode_instruction_batch(batch, tokenizer, model.cfg.max_seq_len)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=-100,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        scheduler.step()
        final_loss = epoch_loss / max(1, steps)

    return TrainResult(
        final_loss=round(final_loss, 4),
        train_sec=round(time.perf_counter() - started, 3),
        epochs=epochs,
    )
