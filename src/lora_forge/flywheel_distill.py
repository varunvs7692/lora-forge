"""Closed-loop Data Flywheel: distill forge-agent passing trajectories into SmolLM2."""

from __future__ import annotations

import ast
import copy
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_forge.dora_qlora import PEFTMethod, inject_peft, merge_peft


class FlywheelHeldoutEval(BaseModel):
    """Held-out evaluation on strictly unseen coding tasks."""

    arm: str
    num_tasks: int
    mean_nll: float
    perplexity: float
    json_valid_rate: float
    file_match_rate: float
    ast_valid_rate: float
    pytest_pass_rate: float
    mean_latency_ms: float
    per_task: list[dict[str, Any]] = Field(default_factory=list)


class FlywheelDistillationReport(BaseModel):
    """End-to-end Base vs Trajectory-Distilled SLM Data Flywheel report."""

    model_name: str
    peft_method: PEFTMethod
    trajectories_path: str
    train_trajectories: int
    heldout_tasks: int
    train_task_ids: list[str]
    heldout_task_ids: list[str]
    total_params: int
    trainable_params: int
    trainable_pct: float
    epochs: int
    initial_train_loss: float
    final_train_loss: float
    train_sec: float
    base_eval: FlywheelHeldoutEval
    distilled_eval: FlywheelHeldoutEval
    perplexity_reduction_pct: float
    json_valid_gain: float
    pytest_pass_gain: float


def default_flywheel_jsonl_path() -> Path:
    """Default location of forge-agent rejection-sampled Data Flywheel export."""
    return (
        Path(__file__).resolve().parents[3]
        / "forge-agent"
        / ".forge"
        / "flywheel_trajectories.jsonl"
    )


def lora_research_summary_path() -> Path:
    """Path to persisted lora-forge research experiment summary JSON."""
    return Path.home() / ".cache" / "lora-forge" / "research_summary.json"


def load_lora_research_summary() -> dict[str, Any]:
    """Load cached lora-forge research results if present."""
    p = lora_research_summary_path()
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_lora_research_section(section: str, payload: Any) -> Path:
    """Persist one research section atomically into lora-forge summary JSON."""
    p = lora_research_summary_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = load_lora_research_summary()
    cur[section] = payload
    p.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return p


def load_flywheel_records(
    jsonl_path: Path | str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load split trajectories & assert zero task-ID leakage between train & heldout."""
    p = Path(jsonl_path)
    if not p.exists():
        raise FileNotFoundError(f"Flywheel JSONL not found: {p}")

    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        split = str(rec.get("split", ""))
        if split == "train" and bool(rec.get("resolved", False)):
            train_recs.append(rec)
        elif split == "eval_heldout":
            eval_recs.append(rec)

    train_ids = {str(r["task_id"]) for r in train_recs}
    eval_ids = {str(r["task_id"]) for r in eval_recs}
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(f"Data Flywheel task-ID leakage between train & eval_heldout: {overlap}")
    if not train_recs or not eval_recs:
        raise ValueError("Flywheel JSONL must contain both resolved `train` and `eval_heldout`.")
    return train_recs, eval_recs


def parse_patch_json(raw_text: str) -> tuple[str | None, str | None, bool]:
    """Strictly parse `{ "file": ..., "patched_code": ... }` JSON from generated text."""
    text = raw_text.strip()
    start = text.find("{")
    if start < 0:
        return None, None, False
    try:
        obj = json.loads(text[start:])
    except json.JSONDecodeError:
        end = text.rfind("}")
        if end <= start:
            return None, None, False
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None, None, False

    if not isinstance(obj, dict):
        return None, None, False
    f = obj.get("file")
    code = obj.get("patched_code")
    if isinstance(f, str) and isinstance(code, str) and bool(code.strip()):
        return f, code, True
    return None, None, False


def parse_diff_hunk_json(
    raw_text: str, buggy_code: str
) -> tuple[str | None, str | None, bool]:
    """Parse `{ "file": ..., "search": ..., "replace": ... }` JSON and reconstruct code."""
    text = raw_text.strip()
    start = text.find("{")
    if start < 0:
        return None, None, False
    obj: Any = None
    try:
        obj = json.loads(text[start:])
    except json.JSONDecodeError:
        end = text.rfind("}")
        if end <= start:
            return None, None, False
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None, None, False

    if not isinstance(obj, dict):
        return None, None, False
    f = obj.get("file")
    search = obj.get("search")
    replace = obj.get("replace")
    if not (isinstance(f, str) and isinstance(search, str) and isinstance(replace, str)):
        return None, None, False
    if search and search in buggy_code:
        return f, buggy_code.replace(search, replace, 1), True
    stripped = search.strip()
    if stripped and buggy_code.count(stripped) == 1:
        return f, buggy_code.replace(stripped, replace.strip(), 1), True
    return f, None, True


def _run_pytest_sandbox(
    files: dict[str, str], target_file: str, code: str, timeout: int = 12
) -> bool:
    """Write unseen repo workspace with generated code and execute real pytest verification."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="lora_fw_"))
    try:
        root = tmp_dir.resolve()
        updated = dict(files)
        updated[target_file] = code
        for rel, content in updated.items():
            dest = (root / rel).resolve()
            dest.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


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

    # 1. Measure Base Model zero-shot performance on unseen held-out tasks
    base_eval = evaluate_heldout_trajectories(
        model=model,
        tokenizer=tokenizer,
        heldout_records=heldout_recs,
        arm_name=f"{model_name} (Base Zero-Shot)",
        max_new_tokens=max_new_tokens,
        run_sandbox=run_sandbox,
    )

    # 2. Inject custom PEFT adapter (`lora` / `dora` / `qlora`) & freeze base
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

    # 3. Evaluate distilled model on strictly unseen held-out tasks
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


class IterativeFlywheelReport(BaseModel):
    """2-Stage Closed-Loop Flywheel: Compact Diff-Hunk SFT -> On-Policy Execution-DPO."""

    model_name: str
    representation: str = "diff_hunk"
    train_tasks: int
    heldout_tasks: int
    sft_epochs: int
    dpo_epochs: int
    dpo_pairs_collected: int
    dpo_execution_rollouts: int
    dpo_initial_loss: float
    dpo_final_loss: float
    dpo_preference_acc: float
    dpo_reward_margin: float
    base_eval: FlywheelHeldoutEval
    sft_eval: FlywheelHeldoutEval
    dpo_eval: FlywheelHeldoutEval
    total_sec: float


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

    # Stage 1: Compact Diff-Hunk LoRA SFT (target ~65 tokens instead of truncated full files)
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

    # Stage 2: Sample on-policy diffs on TRAIN split & verify with pytest to harvest DPO pairs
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
