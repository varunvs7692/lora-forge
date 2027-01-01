"""Closed-loop Data Flywheel: distill forge-agent passing trajectories into SmolLM2."""

from __future__ import annotations

import ast
import math
import time
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_forge.dora_qlora import PEFTMethod, inject_peft, merge_peft
from lora_forge.flywheel_dpo import run_iterative_flywheel_dpo
from lora_forge.flywheel_io import (
    FlywheelDistillationReport,
    FlywheelHeldoutEval,
    IterativeFlywheelReport,
    _run_pytest_sandbox,
    default_flywheel_jsonl_path,
    load_flywheel_records,
    load_lora_research_summary,
    lora_research_summary_path,
    parse_diff_hunk_json,
    parse_patch_json,
    save_lora_research_section,
)


def evaluate_heldout_trajectories(
    model: Any,
    tokenizer: Any,
    heldout_records: list[dict[str, Any]],
    arm_name: str,
    max_new_tokens: int = 230,
    run_sandbox: bool = True,
    representation: Literal["full_module", "diff_hunk"] = "full_module",
) -> FlywheelHeldoutEval:
    """Measure held-out completion NLL, JSON validity, AST validity, & pytest pass@1."""
    model.eval()
    nll_losses: list[float] = []
    json_hits = 0
    file_hits = 0
    ast_hits = 0
    pytest_hits = 0
    latencies: list[float] = []
    per_task: list[dict[str, Any]] = []

    use_hunk = representation == "diff_hunk"
    for rec in heldout_records:
        if use_hunk and rec.get("diff_hunk_prompt") and rec.get("diff_hunk_completion"):
            prompt = str(rec["diff_hunk_prompt"])
            gold_comp = " " + str(rec["diff_hunk_completion"])
        else:
            prompt = str(rec["prompt_text"])
            gold_comp = " " + str(rec["completion_text"])
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(gold_comp, add_special_tokens=False)
        full_ids = p_ids + c_ids
        inp = torch.tensor([full_ids[:-1]], dtype=torch.long)
        tgt = torch.tensor([full_ids[1:]], dtype=torch.long)

        with torch.inference_mode():
            logits = model(input_ids=inp).logits
            start_idx = max(0, len(p_ids) - 1)
            comp_logits = logits[:, start_idx:, :]
            comp_tgt = tgt[:, start_idx:]
            nll = F.cross_entropy(
                comp_logits.reshape(-1, comp_logits.size(-1)),
                comp_tgt.reshape(-1),
            )
            nll_losses.append(float(nll.item()))

            enc = tokenizer(prompt, return_tensors="pt")
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

        decoded = str(
            tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        )
        if use_hunk:
            pred_file, pred_code, json_ok = parse_diff_hunk_json(
                decoded, str(rec.get("buggy_code", ""))
            )
        else:
            pred_file, pred_code, json_ok = parse_patch_json(decoded)
        target_file = str(rec["buggy_file"])
        file_ok = bool(json_ok and pred_file == target_file)
        ast_ok = False
        if json_ok and pred_code is not None:
            try:
                ast.parse(pred_code)
                ast_ok = True
            except SyntaxError:
                ast_ok = False

        passed = False
        if run_sandbox and ast_ok and pred_code is not None and isinstance(rec.get("files"), dict):
            passed = _run_pytest_sandbox(
                files=rec["files"],
                target_file=target_file,
                code=pred_code,
            )

        json_hits += int(json_ok)
        file_hits += int(file_ok)
        ast_hits += int(ast_ok)
        pytest_hits += int(passed)
        per_task.append(
            {
                "task_id": rec["task_id"],
                "nll": round(nll_losses[-1], 4),
                "json_valid": json_ok,
                "file_match": file_ok,
                "ast_valid": ast_ok,
                "pytest_pass": passed,
            }
        )

    n = max(1, len(heldout_records))
    mean_nll = sum(nll_losses) / n
    return FlywheelHeldoutEval(
        arm=arm_name,
        num_tasks=len(heldout_records),
        mean_nll=round(mean_nll, 4),
        perplexity=round(math.exp(min(mean_nll, 20.0)), 2),
        json_valid_rate=round(json_hits / n, 4),
        file_match_rate=round(file_hits / n, 4),
        ast_valid_rate=round(ast_hits / n, 4),
        pytest_pass_rate=round(pytest_hits / n, 4),
        mean_latency_ms=round(sum(latencies) / n, 1),
        per_task=per_task,
    )


def run_flywheel_distillation(
    trajectories_path: Path | str | None = None,
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    method: PEFTMethod = "lora",
    epochs: int = 5,
    lr: float = 1.5e-3,
    max_new_tokens: int = 230,
    seed: int = 42,
    run_sandbox: bool = True,
) -> FlywheelDistillationReport:
    """Train LoRA/NF4-QLoRA on forge-agent passing runs & evaluate strictly heldout tasks."""
    torch.manual_seed(seed)
    src_path = Path(trajectories_path or default_flywheel_jsonl_path())
    train_recs, heldout_recs = load_flywheel_records(src_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    total_params = sum(p.numel() for p in model.parameters())

    base_eval = evaluate_heldout_trajectories(
        model=model,
        tokenizer=tokenizer,
        heldout_records=heldout_recs,
        arm_name=f"{model_name} (Base Zero-Shot)",
        max_new_tokens=max_new_tokens,
        run_sandbox=run_sandbox,
    )

    inject_peft(
        model,
        method=method,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    encoded_train: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    eos = tokenizer.eos_token or ""
    for rec in train_recs:
        p_ids = tokenizer.encode(str(rec["prompt_text"]), add_special_tokens=False)
        c_ids = tokenizer.encode(" " + str(rec["completion_text"]) + eos, add_special_tokens=False)
        ids = p_ids + c_ids
        inp = torch.tensor([ids[:-1]], dtype=torch.long)
        tgt = torch.tensor([ids[1:]], dtype=torch.long)
        mask = torch.zeros_like(tgt, dtype=torch.bool)
        mask[:, max(0, len(p_ids) - 1) :] = True
        encoded_train.append((inp, tgt, mask))

    losses: list[float] = []
    t0 = time.perf_counter()
    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(len(encoded_train)).tolist()
        for idx in perm:
            inp, tgt, mask = encoded_train[idx]
            logits = model(input_ids=inp).logits
            masked_tgt = tgt.masked_fill(~mask, -100)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                masked_tgt.reshape(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

    train_sec = round(time.perf_counter() - t0, 2)
    merge_peft(model)

    distilled_eval = evaluate_heldout_trajectories(
        model=model,
        tokenizer=tokenizer,
        heldout_records=heldout_recs,
        arm_name=f"{model_name} (Flywheel {method.upper()})",
        max_new_tokens=max_new_tokens,
        run_sandbox=run_sandbox,
    )

    ppl_drop = (
        round(
            ((base_eval.perplexity - distilled_eval.perplexity) / max(1e-6, base_eval.perplexity))
            * 100.0,
            2,
        )
        if base_eval.perplexity > 0
        else 0.0
    )
    return FlywheelDistillationReport(
        model_name=model_name,
        peft_method=method,
        trajectories_path=str(src_path),
        train_trajectories=len(train_recs),
        heldout_tasks=len(heldout_recs),
        train_task_ids=[str(r["task_id"]) for r in train_recs],
        heldout_task_ids=[str(r["task_id"]) for r in heldout_recs],
        total_params=total_params,
        trainable_params=trainable_params,
        trainable_pct=round(100.0 * trainable_params / max(1, total_params), 3),
        epochs=epochs,
        initial_train_loss=round(losses[0], 4),
        final_train_loss=round(losses[-1], 4),
        train_sec=train_sec,
        base_eval=base_eval,
        distilled_eval=distilled_eval,
        perplexity_reduction_pct=ppl_drop,
        json_valid_gain=round(distilled_eval.json_valid_rate - base_eval.json_valid_rate, 4),
        pytest_pass_gain=round(distilled_eval.pytest_pass_rate - base_eval.pytest_pass_rate, 4),
    )


__all__ = [
    "FlywheelDistillationReport",
    "FlywheelHeldoutEval",
    "IterativeFlywheelReport",
    "default_flywheel_jsonl_path",
    "evaluate_heldout_trajectories",
    "load_flywheel_records",
    "load_lora_research_summary",
    "lora_research_summary_path",
    "parse_diff_hunk_json",
    "parse_patch_json",
    "run_flywheel_distillation",
    "run_iterative_flywheel_dpo",
    "save_lora_research_section",
]
