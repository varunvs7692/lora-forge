"""Real HF SmolLM2 Layer-Skip Self-Speculative Decoding & GRPO (SFT-assisted / pure-RL ablation)."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_forge.lora import inject_lora


@dataclass(frozen=True)
class HFSelfSpeculativeResult:
    """Measured exact self-speculative decoding metrics on real SmolLM2-135M-Instruct."""

    model_name: str
    full_layers: int
    draft_layers: int
    gamma: int
    prompt: str
    generated_tokens: int
    target_forward_passes: int
    accepted_draft_tokens: int
    total_draft_tokens: int
    acceptance_rate: float
    tokens_per_target_pass: float
    exact_match_with_target: bool
    output_text: str


@dataclass(frozen=True)
class HFGRPOResult:
    """Verifiable-reward GRPO metrics on SmolLM2-135M (SFT-assisted by default or pure RL)."""

    model_name: str
    steps: int
    group_size: int
    initial_reward: float
    final_reward: float
    initial_valid_json_rate: float
    final_valid_json_rate: float
    mean_kl: float
    elapsed_sec: float
    pure_rl: bool = False
    reward_mode: str = "dense_shaped"


def _encode_self_spec_prompt(tokenizer: Any, prompt: str) -> list[int]:
    """Encode prompt using the tokenizer chat template when supported."""
    if hasattr(tokenizer, "apply_chat_template"):
        formatted = str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
        return list(tokenizer(formatted, return_tensors="pt")["input_ids"][0].tolist())
    return list(tokenizer.encode(prompt, return_tensors="pt")[0].tolist())


def _greedy_generate_reference(
    model: Any,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int | None,
) -> list[int]:
    """Generate the exact greedy baseline token sequence from the full target model."""
    ref_ids = list(prompt_ids)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            out = model(input_ids=torch.tensor([ref_ids], dtype=torch.long), use_cache=False)
            nxt = int(out.logits[0, -1].argmax().item())
            ref_ids.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
    return ref_ids


def _propose_layer_skip_draft(
    model: Any,
    full_layers: Any,
    draft_layer_list: nn.ModuleList,
    eff_draft: int,
    total_layers: int,
    cur_ids: list[int],
    step_gamma: int,
) -> list[int]:
    """Temporarily truncate model layers and greedily propose `step_gamma` draft tokens."""
    draft_seq = list(cur_ids)
    draft_toks: list[int] = []
    try:
        model.model.layers = draft_layer_list
        model.config.num_hidden_layers = eff_draft
        for _ in range(step_gamma):
            d_out = model(
                input_ids=torch.tensor([draft_seq], dtype=torch.long),
                use_cache=False,
            )
            d_tok = int(d_out.logits[0, -1].argmax().item())
            draft_toks.append(d_tok)
            draft_seq.append(d_tok)
    finally:
        model.model.layers = full_layers
        model.config.num_hidden_layers = total_layers
    return draft_toks


def _verify_layer_skip_draft(
    cur_ids: list[int],
    prompt_len: int,
    draft_toks: list[int],
    t_logits: torch.Tensor,
    max_new_tokens: int,
    eos_id: int | None,
) -> tuple[int, bool]:
    """Accept matching draft tokens, emit correction or bonus token, and report EOS hit."""
    prefix_end = len(cur_ids) - 1
    accepted = 0
    all_accepted = True
    for idx, d_tok in enumerate(draft_toks):
        t_tok = int(t_logits[prefix_end + idx].argmax().item())
        if d_tok == t_tok:
            cur_ids.append(d_tok)
            accepted += 1
            if eos_id is not None and d_tok == eos_id:
                all_accepted = False
                break
        else:
            cur_ids.append(t_tok)
            all_accepted = False
            break

    if all_accepted and (len(cur_ids) - prompt_len) < max_new_tokens:
        bonus_tok = int(t_logits[prefix_end + len(draft_toks)].argmax().item())
        cur_ids.append(bonus_tok)

    hit_eos = eos_id is not None and bool(cur_ids) and cur_ids[-1] == eos_id
    return accepted, hit_eos


def run_hf_self_speculative(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    prompt: str = "Write Python code for fibonacci fib(n).",
    max_new_tokens: int = 20,
    draft_layers: int = 22,
    gamma: int = 4,
) -> HFSelfSpeculativeResult:
    """Layer-Skip Self-Speculative Decoding matching exact target greedy output."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    model.eval()
    full_layers = model.model.layers
    total_layers = len(full_layers)
    eff_draft = max(1, min(draft_layers, total_layers - 1))
    draft_layer_list = nn.ModuleList(list(full_layers[:eff_draft]))
    eos_id: int | None = tokenizer.eos_token_id

    prompt_ids = _encode_self_spec_prompt(tokenizer, prompt)
    ref_ids = _greedy_generate_reference(model, prompt_ids, max_new_tokens, eos_id)

    cur_ids = list(prompt_ids)
    target_passes = 0
    accepted_draft = 0
    proposed_draft = 0

    with torch.inference_mode():
        while len(cur_ids) - len(prompt_ids) < max_new_tokens:
            rem = max_new_tokens - (len(cur_ids) - len(prompt_ids))
            draft_toks = _propose_layer_skip_draft(
                model,
                full_layers,
                draft_layer_list,
                eff_draft,
                total_layers,
                cur_ids,
                min(gamma, rem),
            )
            proposed_draft += len(draft_toks)
            verify_inp = torch.tensor([cur_ids + draft_toks], dtype=torch.long)
            t_logits = model(input_ids=verify_inp, use_cache=False).logits[0]
            target_passes += 1

            step_accepted, hit_eos = _verify_layer_skip_draft(
                cur_ids, len(prompt_ids), draft_toks, t_logits, max_new_tokens, eos_id
            )
            accepted_draft += step_accepted
            if hit_eos:
                break

    gen_spec = cur_ids[len(prompt_ids) :]
    gen_ref = ref_ids[len(prompt_ids) :]
    output_text = str(tokenizer.decode(gen_spec, skip_special_tokens=True)).strip()
    if not output_text:
        output_text = str(tokenizer.decode(gen_ref, skip_special_tokens=False)).strip()
    return HFSelfSpeculativeResult(
        model_name=model_name,
        full_layers=total_layers,
        draft_layers=eff_draft,
        gamma=gamma,
        prompt=prompt,
        generated_tokens=len(gen_spec),
        target_forward_passes=target_passes,
        accepted_draft_tokens=accepted_draft,
        total_draft_tokens=proposed_draft,
        acceptance_rate=round(accepted_draft / max(1, proposed_draft), 4),
        tokens_per_target_pass=round(len(gen_spec) / max(1, target_passes), 3),
        exact_match_with_target=(gen_spec == gen_ref),
        output_text=output_text,
    )


_VALID_TOOL_NAMES = frozenset({"search_logs", "query_metrics"})


def _parse_tool_json(raw_text: str) -> dict[str, Any] | None:
    """Extract and parse the first braced JSON object from raw model output."""
    candidate = raw_text.strip()
    start = candidate.find("{")
    try:
        if start >= 0:
            obj, _ = json.JSONDecoder().raw_decode(candidate, start)
        else:
            obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _dense_tool_reward(
    raw_text: str,
    parsed: dict[str, Any] | None,
    expected_svc: str,
) -> float:
    """Compute shaped partial-credit reward for verifiable JSON tool calls."""
    reward = 0.0
    if "{" in raw_text:
        reward += 0.10
    if "tool" in raw_text.lower():
        reward += 0.12
    if expected_svc in raw_text:
        reward += 0.18
    if parsed is not None:
        reward += 0.25
        if parsed.get("tool") in _VALID_TOOL_NAMES:
            reward += 0.15
        if parsed.get("svc") == expected_svc:
            reward += 0.20
    return round(min(1.0, reward), 4)


def _score_tool_reward(
    raw_text: str,
    expected_svc: str,
    reward_mode: Literal["sparse", "dense_shaped"] = "dense_shaped",
) -> tuple[float, bool]:
    """Programmatic verifiable reward for GRPO (sparse exact-match vs dense shaped)."""
    parsed = _parse_tool_json(raw_text)
    valid_json = parsed is not None
    if reward_mode == "sparse":
        exact = bool(
            parsed is not None
            and parsed.get("tool") in _VALID_TOOL_NAMES
            and parsed.get("svc") == expected_svc
        )
        return (1.0 if exact else 0.0), valid_json
    return _dense_tool_reward(raw_text, parsed, expected_svc), valid_json


def _eval_grpo_batch(
    policy: Any,
    tokenizer: Any,
    tasks: list[tuple[str, str]],
    reward_mode: Literal["sparse", "dense_shaped"],
) -> tuple[float, float]:
    """Evaluate greedy tool-call reward and valid JSON rate across GRPO tasks."""
    policy.eval()
    rewards: list[float] = []
    valid_cnt = 0
    for prompt_txt, svc in tasks:
        enc = tokenizer(prompt_txt, return_tensors="pt")
        with torch.no_grad():
            out = policy.generate(
                **enc,
                max_new_tokens=24,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        txt = str(tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True))
        r, ok = _score_tool_reward(txt, svc, reward_mode=reward_mode)
        rewards.append(r)
        valid_cnt += int(ok)
    return round(sum(rewards) / len(rewards), 4), round(valid_cnt / len(tasks), 4)


def _sample_grpo_rollouts(
    policy: Any,
    tokenizer: Any,
    p_ids: torch.Tensor,
    svc: str,
    group_size: int,
    pure_rl: bool,
    reward_mode: Literal["sparse", "dense_shaped"],
) -> list[tuple[torch.Tensor, float]]:
    """Collect a GRPO rollout group, seeding rollout 0 with gold JSON when SFT-assisted."""
    p_len = p_ids.shape[1]
    rollouts: list[tuple[torch.Tensor, float]] = []
    policy.eval()
    with torch.no_grad():
        for g in range(group_size):
            if g == 0 and not pure_rl:
                target_str = f'{{"tool":"search_logs","svc":"{svc}"}}'
                t_ids = [
                    *tokenizer.encode(target_str, add_special_tokens=False),
                    int(tokenizer.eos_token_id),
                ]
                seq = torch.cat([p_ids, torch.tensor([t_ids], dtype=torch.long)], dim=1)
                rollouts.append((seq, 1.0))
                continue
            gen = policy.generate(
                input_ids=p_ids,
                max_new_tokens=24,
                do_sample=True,
                temperature=0.85,
                pad_token_id=tokenizer.pad_token_id,
            )
            txt = str(tokenizer.decode(gen[0][p_len:], skip_special_tokens=True))
            rew, _ = _score_tool_reward(txt, svc, reward_mode=reward_mode)
            rollouts.append((gen, rew))
    return rollouts


def _compute_grpo_objective(
    policy: Any,
    ref_model: Any,
    rollouts: list[tuple[torch.Tensor, float]],
    advs: torch.Tensor,
    p_len: int,
    kl_values: list[float],
) -> torch.Tensor:
    """Compute the mean policy-gradient + KL-penalty objective for one rollout group."""
    total_obj = torch.tensor(0.0, dtype=torch.float32)
    for (seq, _), adv in zip(rollouts, advs, strict=True):
        if seq.shape[1] <= p_len:
            continue
        inp = seq[:, :-1]
        tgt = seq[:, 1:]
        mask = torch.zeros_like(tgt, dtype=torch.float32)
        mask[:, p_len - 1 :] = 1.0

        p_logits = policy(input_ids=inp).logits
        log_probs = F.log_softmax(p_logits, dim=-1)
        tok_lp = torch.gather(log_probs, -1, tgt.unsqueeze(-1)).squeeze(-1) * mask

        with torch.no_grad():
            r_logits = ref_model(input_ids=inp).logits
            r_lp = (
                torch.gather(F.log_softmax(r_logits, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1)
                * mask
            )

        kl = ((tok_lp - r_lp).abs() * mask).sum() / mask.sum().clamp(min=1.0)
        kl_values.append(float(kl.item()))
        mean_lp = tok_lp.sum() / mask.sum().clamp(min=1.0)
        total_obj = total_obj + (-(adv * mean_lp) + 0.01 * kl) / len(rollouts)
    return total_obj


def _compute_teacher_nll_loss(
    policy: Any,
    tokenizer: Any,
    p_ids: torch.Tensor,
    svc: str,
    p_len: int,
) -> torch.Tensor:
    """Compute auxiliary teacher-forcing NLL loss for cold-start GRPO stabilization."""
    target_str = f'{{"tool":"search_logs","svc":"{svc}"}}'
    teacher_ids = tokenizer.encode(target_str, add_special_tokens=False)
    teacher_seq = torch.cat([p_ids, torch.tensor([teacher_ids], dtype=torch.long)], dim=1)
    teacher_inp = teacher_seq[:, :-1]
    teacher_tgt = teacher_seq[:, 1:]
    teacher_logits = policy(input_ids=teacher_inp).logits
    teacher_mask = torch.zeros_like(teacher_tgt, dtype=torch.float32)
    teacher_mask[:, p_len - 1 :] = 1.0
    teacher_nll = F.cross_entropy(
        teacher_logits.reshape(-1, teacher_logits.size(-1)),
        teacher_tgt.reshape(-1),
        reduction="none",
    ).view_as(teacher_tgt)
    return (teacher_nll * teacher_mask).sum() / teacher_mask.sum().clamp(min=1.0)


def run_hf_grpo_rlvr(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    steps: int = 12,
    group_size: int = 4,
    lr: float = 2.0e-3,
    seed: int = 42,
    pure_rl: bool = False,
    reward_mode: Literal["sparse", "dense_shaped"] = "dense_shaped",
) -> HFGRPOResult:
    """Run GRPO on HF SmolLM2-135M (default: SFT-assisted, or pure RL when ``pure_rl=True``).

    When ``pure_rl=False``, rollout ``g == 0`` is seeded with the gold JSON target (reward ``1.0``)
    and an auxiliary ``0.1 * teacher_loss`` NLL term stabilizes cold-start optimization.
    Evaluation runs on the same 2 prompts used during training (``auth-svc`` and ``api-gw``).
    """
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    ref_model: Any = copy.deepcopy(policy)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    inject_lora(
        policy,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)

    tasks = [
        ("Extract tool call JSON for auth-svc logs ->", "auth-svc"),
        ("Extract tool call JSON for api-gw logs ->", "api-gw"),
    ]
    init_r, init_valid = _eval_grpo_batch(policy, tokenizer, tasks, reward_mode)
    kl_values: list[float] = []

    for step in range(steps):
        prompt_txt, svc = tasks[step % len(tasks)]
        p_ids = tokenizer(prompt_txt, return_tensors="pt")["input_ids"]
        p_len = p_ids.shape[1]

        rollouts = _sample_grpo_rollouts(
            policy, tokenizer, p_ids, svc, group_size, pure_rl, reward_mode
        )
        rews = torch.tensor([r for _, r in rollouts], dtype=torch.float32)
        advs = (rews - rews.mean()) / (rews.std(unbiased=False) + 1e-4)

        policy.train()
        opt.zero_grad(set_to_none=True)
        total_obj = _compute_grpo_objective(policy, ref_model, rollouts, advs, p_len, kl_values)
        if not pure_rl:
            # Auxiliary teacher-forcing term stabilizes cold-start reward climb.
            total_obj = total_obj + 0.1 * _compute_teacher_nll_loss(
                policy, tokenizer, p_ids, svc, p_len
            )

        if total_obj.requires_grad:
            total_obj.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

    fin_r, fin_valid = _eval_grpo_batch(policy, tokenizer, tasks, reward_mode)
    elapsed = round(time.perf_counter() - t0, 2)
    return HFGRPOResult(
        model_name=model_name,
        steps=steps,
        group_size=group_size,
        initial_reward=init_r,
        final_reward=fin_r,
        initial_valid_json_rate=init_valid,
        final_valid_json_rate=fin_valid,
        mean_kl=round(sum(kl_values) / max(1, len(kl_values)), 4),
        elapsed_sec=elapsed,
        pure_rl=pure_rl,
        reward_mode=reward_mode,
    )


def run_hf_grpo_ablation(
    steps: int = 8,
    group_size: int = 4,
    seed: int = 42,
) -> dict[str, HFGRPOResult]:
    """Compare Sparse Pure-RL, Dense-Shaped Pure-RL, & SFT-Assisted GRPO side-by-side."""
    sft_assisted = run_hf_grpo_rlvr(
        steps=steps, group_size=group_size, seed=seed, pure_rl=False, reward_mode="dense_shaped"
    )
    pure_sparse = run_hf_grpo_rlvr(
        steps=steps, group_size=group_size, seed=seed, pure_rl=True, reward_mode="sparse"
    )
    pure_shaped = run_hf_grpo_rlvr(
        steps=steps, group_size=group_size, seed=seed, pure_rl=True, reward_mode="dense_shaped"
    )
    return {
        "sft_assisted_grpo": sft_assisted,
        "pure_rl_sparse": pure_sparse,
        "pure_rl_dense_shaped": pure_shaped,
    }
