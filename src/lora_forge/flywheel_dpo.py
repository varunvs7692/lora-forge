"""Stage-1 diff-hunk LoRA SFT and Stage-2 pytest execution-feedback DPO pipeline."""

from __future__ import annotations

import ast
import copy
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_forge.dora_qlora import inject_peft, merge_peft
from lora_forge.flywheel_io import (
    IterativeFlywheelReport,
    _run_pytest_sandbox,
    default_flywheel_jsonl_path,
    load_flywheel_records,
    parse_diff_hunk_json,
)


def _hf_seq_log_prob(model: Any, prompt_ids: list[int], comp_ids: list[int]) -> torch.Tensor:
    full = prompt_ids + comp_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long)
    tgt = torch.tensor([full[1:]], dtype=torch.long)
    logits = model(input_ids=inp).logits
    lp = F.log_softmax(logits, dim=-1)
    tok_lp = torch.gather(lp, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    start = max(0, len(prompt_ids) - 1)
    return tok_lp[0, start:].sum()


def _encode_diff_hunk_sft_examples(
    train_recs: list[dict[str, Any]],
    tokenizer: Any,
    eos: str,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Tokenize diff-hunk SFT examples with completion-only loss masks."""
    encoded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for rec in train_recs:
        p_txt = str(rec.get("diff_hunk_prompt") or rec["prompt_text"])
        c_txt = str(rec.get("diff_hunk_completion") or rec["completion_text"])
        p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
        c_ids = tokenizer.encode(" " + c_txt + eos, add_special_tokens=False)
        ids = p_ids + c_ids
        inp = torch.tensor([ids[:-1]], dtype=torch.long)
        tgt = torch.tensor([ids[1:]], dtype=torch.long)
        mask = torch.zeros_like(tgt, dtype=torch.bool)
        mask[:, max(0, len(p_ids) - 1) :] = True
        encoded.append((inp, tgt, mask))
    return encoded


def _run_diff_hunk_sft_stage(
    model: Any,
    encoded_train: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sft_epochs: int,
) -> None:
    """Stage 1: inject LoRA, run compact diff-hunk SFT, and merge adapter weights."""
    inject_peft(
        model,
        method="lora",
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        rank=8,
        alpha=16.0,
        dropout=0.0,
    )
    sft_trainable = [p for p in model.parameters() if p.requires_grad]
    sft_opt = torch.optim.AdamW(sft_trainable, lr=2.5e-3, weight_decay=0.01)

    model.train()
    for _ in range(sft_epochs):
        for idx in torch.randperm(len(encoded_train)).tolist():
            inp, tgt, mask = encoded_train[idx]
            logits = model(input_ids=inp).logits
            masked_tgt = tgt.masked_fill(~mask, -100)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                masked_tgt.reshape(-1),
                ignore_index=-100,
            )
            sft_opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(sft_trainable, 1.0)
            sft_opt.step()

    merge_peft(model)


def _verify_diff_hunk_candidate(
    dec: str,
    buggy_code: str,
    target_file: str,
    files: Any,
    run_sandbox: bool,
) -> bool:
    """Verify one sampled diff-hunk JSON completion via AST check and pytest sandbox."""
    if not run_sandbox or not isinstance(files, dict):
        return False
    pred_file, pred_code, json_ok = parse_diff_hunk_json(dec, buggy_code)
    if not json_ok or pred_file != target_file or pred_code is None:
        return False
    try:
        ast.parse(pred_code)
    except SyntaxError:
        return False
    return _run_pytest_sandbox(files, target_file, pred_code)


def _collect_on_policy_dpo_pairs(
    model: Any,
    tokenizer: Any,
    train_recs: list[dict[str, Any]],
    samples_per_task: int,
    max_new_tokens: int,
    run_sandbox: bool,
) -> tuple[list[tuple[str, str, str]], int]:
    """Sample on-policy diffs on train tasks and harvest pytest-verified DPO pairs."""
    model.eval()
    dpo_pairs: list[tuple[str, str, str]] = []
    total_rollouts = 0
    for rec in train_recs:
        p_txt = str(rec.get("diff_hunk_prompt") or rec["prompt_text"])
        chosen_txt = str(rec.get("diff_hunk_completion") or rec["completion_text"])
        target_file = str(rec["buggy_file"])
        buggy_code = str(rec.get("buggy_code", ""))
        enc = tokenizer(p_txt, return_tensors="pt")
        rejected_candidate: str | None = None

        for _ in range(samples_per_task):
            total_rollouts += 1
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.85,
                    pad_token_id=tokenizer.pad_token_id,
                )
            dec = str(
                tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            ).strip()
            passed = _verify_diff_hunk_candidate(
                dec, buggy_code, target_file, rec.get("files"), run_sandbox
            )
            if passed:
                chosen_txt = dec
            elif rejected_candidate is None and dec and dec != chosen_txt:
                rejected_candidate = dec

        if rejected_candidate is None:
            rejected_candidate = '{"file": "' + target_file + '", "search": "noop", "replace": ""}'
        dpo_pairs.append((p_txt, chosen_txt, rejected_candidate))
    return dpo_pairs, total_rollouts


def _compute_dpo_pair_loss(
    model: Any,
    ref_model: Any,
    p_ids: list[int],
    w_ids: list[int],
    r_ids: list[int],
    beta: float,
) -> tuple[torch.Tensor, float]:
    """Compute DPO logistic loss and reward margin for one preference pair."""
    pi_w = _hf_seq_log_prob(model, p_ids, w_ids)
    pi_l = _hf_seq_log_prob(model, p_ids, r_ids)
    with torch.no_grad():
        ref_w = _hf_seq_log_prob(ref_model, p_ids, w_ids)
        ref_l = _hf_seq_log_prob(ref_model, p_ids, r_ids)
    rw = beta * (pi_w - ref_w)
    rl = beta * (pi_l - ref_l)
    return -F.logsigmoid(rw - rl), float((rw - rl).item())


def _run_execution_dpo_stage(
    model: Any,
    tokenizer: Any,
    dpo_pairs: list[tuple[str, str, str]],
    eos: str,
    dpo_epochs: int,
    beta: float,
) -> tuple[list[float], float, float]:
    """Stage 2: run LoRA DPO over harvested preference pairs and merge adapter weights."""
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    inject_peft(
        model,
        method="lora",
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    dpo_trainable = [p for p in model.parameters() if p.requires_grad]
    dpo_opt = torch.optim.AdamW(dpo_trainable, lr=8.0e-4, weight_decay=0.01)

    encoded_pairs = [
        (
            tokenizer.encode(p, add_special_tokens=False),
            tokenizer.encode(" " + w + eos, add_special_tokens=False),
            tokenizer.encode(" " + r + eos, add_special_tokens=False),
        )
        for p, w, r in dpo_pairs
    ]
    dpo_losses: list[float] = []
    last_acc = 0.0
    last_margin = 0.0
    model.train()
    for _ in range(dpo_epochs):
        margins: list[float] = []
        correct = 0
        batch_losses: list[torch.Tensor] = []
        for p_ids, w_ids, r_ids in encoded_pairs:
            loss_t, margin = _compute_dpo_pair_loss(model, ref_model, p_ids, w_ids, r_ids, beta)
            batch_losses.append(loss_t)
            margins.append(margin)
            if margin > 0.0:
                correct += 1
        step_loss = torch.stack(batch_losses).mean()
        dpo_opt.zero_grad(set_to_none=True)
        step_loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(dpo_trainable, 1.0)
        dpo_opt.step()
        dpo_losses.append(float(step_loss.item()))
        last_acc = correct / max(1, len(encoded_pairs))
        last_margin = sum(margins) / max(1, len(margins))

    merge_peft(model)
    return dpo_losses, last_acc, last_margin


def run_iterative_flywheel_dpo(
    trajectories_path: Path | str | None = None,
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    sft_epochs: int = 6,
    dpo_epochs: int = 4,
    samples_per_task: int = 3,
    beta: float = 0.15,
    max_new_tokens: int = 150,
    seed: int = 42,
    run_sandbox: bool = True,
) -> IterativeFlywheelReport:
    """Run compact Diff-Hunk LoRA SFT followed by on-policy pytest Execution-Feedback DPO."""
    from lora_forge.flywheel_distill import evaluate_heldout_trajectories

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    src_path = Path(trajectories_path or default_flywheel_jsonl_path())
    train_recs, heldout_recs = load_flywheel_records(src_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = tokenizer.eos_token or ""

    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    base_eval = evaluate_heldout_trajectories(
        model=model,
        tokenizer=tokenizer,
        heldout_records=heldout_recs,
        arm_name=f"{model_name} (Base Diff-Hunk)",
        max_new_tokens=max_new_tokens,
        run_sandbox=run_sandbox,
        representation="diff_hunk",
    )

    encoded_train = _encode_diff_hunk_sft_examples(train_recs, tokenizer, eos)
    _run_diff_hunk_sft_stage(model, encoded_train, sft_epochs)
    sft_eval = evaluate_heldout_trajectories(
        model=model,
        tokenizer=tokenizer,
        heldout_records=heldout_recs,
        arm_name=f"{model_name} (Stage-1 Diff-Hunk SFT)",
        max_new_tokens=max_new_tokens,
        run_sandbox=run_sandbox,
        representation="diff_hunk",
    )

    dpo_pairs, total_rollouts = _collect_on_policy_dpo_pairs(
        model, tokenizer, train_recs, samples_per_task, max_new_tokens, run_sandbox
    )
    dpo_losses, last_acc, last_margin = _run_execution_dpo_stage(
        model, tokenizer, dpo_pairs, eos, dpo_epochs, beta
    )
    dpo_eval = evaluate_heldout_trajectories(
        model=model,
        tokenizer=tokenizer,
        heldout_records=heldout_recs,
        arm_name=f"{model_name} (Stage-2 Execution-DPO)",
        max_new_tokens=max_new_tokens,
        run_sandbox=run_sandbox,
        representation="diff_hunk",
    )

    return IterativeFlywheelReport(
        model_name=model_name,
        train_tasks=len(train_recs),
        heldout_tasks=len(heldout_recs),
        sft_epochs=sft_epochs,
        dpo_epochs=dpo_epochs,
        dpo_pairs_collected=len(dpo_pairs),
        dpo_execution_rollouts=total_rollouts,
        dpo_initial_loss=round(dpo_losses[0], 4),
        dpo_final_loss=round(dpo_losses[-1], 4),
        dpo_preference_acc=round(last_acc, 4),
        dpo_reward_margin=round(last_margin, 4),
        base_eval=base_eval,
        sft_eval=sft_eval,
        dpo_eval=dpo_eval,
        total_sec=round(time.perf_counter() - t0, 2),
    )


__all__ = ["run_iterative_flywheel_dpo"]
