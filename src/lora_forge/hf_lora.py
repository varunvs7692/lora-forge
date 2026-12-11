"""Real HuggingFace pretrained Causal LM fine-tuning via custom LoRALinear injection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_forge.lora import audit_parameters, inject_lora, merge_lora, save_lora_adapters


@dataclass(frozen=True)
class HFPretrainedLoRAResult:
    """Measured telemetry from fine-tuning a real HuggingFace LLM with custom LoRALinear."""

    model_name: str
    total_params: int
    trainable_params: int
    trainable_pct: float
    initial_loss: float
    final_loss: float
    train_sec: float
    adapter_size_kb: float
    sample_prompt: str
    base_output: str
    adapted_output: str
    merged_output: str


def _greedy_generate(
    model: Any,
    tokenizer: Any,
    inputs: Any,
    max_new_tokens: int = 22,
) -> str:
    with torch.inference_mode():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return str(
        tokenizer.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    ).strip()


def run_hf_smol_lora_demo(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    steps: int = 12,
    lr: float = 8e-4,
    adapter_out: Path | None = None,
) -> HFPretrainedLoRAResult:
    """Load real pretrained HF CausalLM weights, inject custom LoRALinear, train, and merge."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    model.eval()

    test_prompt = "Extract incident JSON -> service=auth-svc level=error ->"
    inputs = tokenizer(test_prompt, return_tensors="pt")
    base_output = _greedy_generate(model, tokenizer, inputs)

    # Inject our first-principles LoRALinear directly into real HuggingFace attention layers
    inject_lora(
        model,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    audit = audit_parameters(model)

    train_pairs = [
        (
            "Extract incident JSON -> service=auth-svc level=error ->",
            ' {"tool":"search_logs","svc":"auth-svc","lvl":"error"}',
        ),
        (
            "Extract incident JSON -> service=api-gw level=warn ->",
            ' {"tool":"search_logs","svc":"api-gw","lvl":"warn"}',
        ),
        (
            "Extract incident JSON -> service=billing-db level=error ->",
            ' {"tool":"search_logs","svc":"billing-db","lvl":"error"}',
        ),
        (
            "Extract incident JSON -> service=worker-pool level=warn ->",
            ' {"tool":"search_logs","svc":"worker-pool","lvl":"warn"}',
        ),
    ]

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    started = time.perf_counter()
    model.train()
    initial_loss = 0.0
    final_loss = 0.0

    encoded_examples = []
    for prompt, target in train_pairs:
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        t_ids = [*tokenizer.encode(target, add_special_tokens=False), tokenizer.eos_token_id]
        full = p_ids + t_ids
        inp_t = torch.tensor([full[:-1]], dtype=torch.long)
        tgt_t = torch.tensor(
            [[-100 if idx < len(p_ids) - 1 else tok for idx, tok in enumerate(full[1:])]],
            dtype=torch.long,
        )
        encoded_examples.append((inp_t, tgt_t))

    for step in range(steps):
        total_loss = 0.0
        for inp_t, tgt_t in encoded_examples:
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=inp_t).logits
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                tgt_t.view(-1),
                ignore_index=-100,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        avg = total_loss / len(encoded_examples)
        if step == 0:
            initial_loss = avg
        final_loss = avg

    train_sec = round(time.perf_counter() - started, 2)
    model.eval()
    adapted_output = _greedy_generate(model, tokenizer, inputs)

    adapter_kb = 0.0
    if adapter_out is not None:
        save_lora_adapters(model, adapter_out)
        adapter_kb = round(adapter_out.stat().st_size / 1024.0, 2)

    merge_lora(model)
    merged_output = _greedy_generate(model, tokenizer, inputs)

    return HFPretrainedLoRAResult(
        model_name=model_name,
        total_params=audit.total_params,
        trainable_params=audit.trainable_params,
        trainable_pct=audit.trainable_pct,
        initial_loss=round(initial_loss, 4),
        final_loss=round(final_loss, 4),
        train_sec=train_sec,
        adapter_size_kb=adapter_kb,
        sample_prompt=test_prompt,
        base_output=base_output,
        adapted_output=adapted_output,
        merged_output=merged_output,
    )
