"""Post-training alignment: Direct Preference Optimization (DPO) and GRPO (RLVR)."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lora_forge.dataset import Example
from lora_forge.model import NanoLLM
from lora_forge.tokenizer import BPETokenizer


@dataclass(frozen=True)
class PreferencePair:
    """Prompt paired with preferred (chosen) and dispreferred (rejected) completions."""

    prompt: str
    chosen: str
    rejected: str


@dataclass(frozen=True)
class DPOResult:
    """Metrics from Direct Preference Optimization."""

    final_loss: float
    reward_margin: float
    preference_acc: float
    steps: int


@dataclass(frozen=True)
class GRPOResult:
    """Metrics from Group Relative Policy Optimization (RLVR)."""

    initial_mean_reward: float
    final_mean_reward: float
    steps: int


def sequence_log_prob(
    model: NanoLLM,
    prompt_ids: list[int],
    response_ids: list[int],
) -> torch.Tensor:
    """Compute summed log-probability of `response_ids` conditioned on `prompt_ids`."""
    full = prompt_ids + response_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long)
    tgt = torch.tensor([full[1:]], dtype=torch.long)
    logits, _ = model(inp)
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    start = max(0, len(prompt_ids) - 1)
    return token_lp[0, start:].sum()


def build_preference_pairs(examples: list[Example], seed: int = 42) -> list[PreferencePair]:
    """Create DPO pairs contrasting exact JSON tool calls against wrong-tool / malformed JSON."""
    rng = random.Random(seed)
    pairs: list[PreferencePair] = []
    for idx, ex in enumerate(examples):
        if idx % 2 == 0:
            # Wrong tool / wrong arg rejection
            try:
                obj = json.loads(ex.target)
                obj["tool"] = "noop_invalid"
                rejected = json.dumps(obj)
            except json.JSONDecodeError:
                rejected = '{"tool": "noop_invalid"}'
        else:
            # Malformed truncated JSON rejection
            rejected = ex.target[: max(4, len(ex.target) // 2)]
        pairs.append(PreferencePair(prompt=ex.prompt, chosen=ex.target, rejected=rejected))
    rng.shuffle(pairs)
    return pairs


def train_dpo(
    policy: NanoLLM,
    ref_model: NanoLLM,
    pairs: list[PreferencePair],
    tokenizer: BPETokenizer,
    beta: float = 0.2,
    epochs: int = 12,
    lr: float = 2e-3,
) -> DPOResult:
    """Optimize trainable policy parameters with the exact DPO objective."""
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Policy model has zero trainable parameters.")

    optimizer = torch.optim.AdamW(trainable, lr=lr)
    policy.train()
    last_loss = 0.0
    last_margin = 0.0
    last_acc = 0.0
    steps = 0

    for _ in range(epochs):
        losses: list[torch.Tensor] = []
        margins: list[float] = []
        correct = 0
        for pair in pairs:
            p_ids = [tokenizer.bos_id, *tokenizer.encode(pair.prompt), tokenizer.sep_id]
            w_ids = [*tokenizer.encode(pair.chosen), tokenizer.eos_id]
            l_ids = [*tokenizer.encode(pair.rejected), tokenizer.eos_id]

            pi_w = sequence_log_prob(policy, p_ids, w_ids)
            pi_l = sequence_log_prob(policy, p_ids, l_ids)
            with torch.no_grad():
                ref_w = sequence_log_prob(ref_model, p_ids, w_ids)
                ref_l = sequence_log_prob(ref_model, p_ids, l_ids)

            r_w = beta * (pi_w - ref_w)
            r_l = beta * (pi_l - ref_l)
            loss = -F.logsigmoid(r_w - r_l)
            losses.append(loss)

            margin = float((r_w - r_l).item())
            margins.append(margin)
            if margin > 0.0:
                correct += 1

        batch_loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        batch_loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        steps += 1
        last_loss = float(batch_loss.item())
        last_margin = sum(margins) / max(1, len(margins))
        last_acc = correct / max(1, len(pairs))

    return DPOResult(
        final_loss=round(last_loss, 4),
        reward_margin=round(last_margin, 4),
        preference_acc=round(last_acc, 4),
        steps=steps,
    )


def verifiable_tool_reward(pred_text: str, target_json: str) -> float:
    """Programmatic verifiable reward (RLVR) for JSON schema + tool accuracy."""
    try:
        pred = json.loads(pred_text)
        gold = json.loads(target_json)
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(pred, dict):
        return 0.0
    reward = 0.35
    if pred.get("tool") == gold.get("tool"):
        reward += 0.30
    if pred == gold:
        reward += 0.35
    return round(reward, 4)


@torch.no_grad()
def _sample_completion(
    model: NanoLLM,
    prompt_ids: list[int],
    eos_id: int,
    max_new_tokens: int = 36,
    temperature: float = 0.85,
) -> list[int]:
    model.eval()
    seq = list(prompt_ids)
    generated: list[int] = []
    past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    for _ in range(max_new_tokens):
        if len(seq) >= model.cfg.max_seq_len:
            break
        inp = torch.tensor([[seq[-1]]] if past_kvs is not None else [seq], dtype=torch.long)
        logits, past_kvs = model(inp, past_kvs=past_kvs)
        next_logits = logits[0, -1, :] / max(1e-3, temperature)
        probs = F.softmax(next_logits, dim=-1)
        tok = int(torch.multinomial(probs, num_samples=1).item())
        generated.append(tok)
        seq.append(tok)
        if tok == eos_id:
            break
    return generated


def train_grpo(
    policy: NanoLLM,
    examples: list[Example],
    tokenizer: BPETokenizer,
    group_size: int = 4,
    steps: int = 12,
    kl_coef: float = 0.05,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> GRPOResult:
    """Optimize LoRA policy using Group Relative Policy Optimization with verifiable rewards."""
    torch.manual_seed(seed)
    ref_model = copy.deepcopy(policy)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    trainable = [p for p in policy.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Policy model has zero trainable parameters.")
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    initial_reward = 0.0
    final_reward = 0.0
    subset = examples[:8]

    for step in range(steps):
        step_rewards: list[float] = []
        pg_losses: list[torch.Tensor] = []

        for ex in subset:
            p_ids = [tokenizer.bos_id, *tokenizer.encode(ex.prompt), tokenizer.sep_id]
            rollouts: list[list[int]] = []
            rewards: list[float] = []
            for _ in range(group_size):
                comp_ids = _sample_completion(policy, p_ids, eos_id=tokenizer.eos_id)
                decoded = tokenizer.decode(comp_ids, skip_special=True).strip()
                r = verifiable_tool_reward(decoded, ex.target)
                rollouts.append(comp_ids)
                rewards.append(r)

            step_rewards.extend(rewards)
            mean_r = sum(rewards) / len(rewards)
            std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
            advantages = [(r - mean_r) / (std_r + 1e-4) for r in rewards]

            policy.train()
            for comp_ids, adv in zip(rollouts, advantages, strict=True):
                if not comp_ids:
                    continue
                pi_lp = sequence_log_prob(policy, p_ids, comp_ids)
                with torch.no_grad():
                    ref_lp = sequence_log_prob(ref_model, p_ids, comp_ids)
                kl_pen = kl_coef * ((pi_lp - ref_lp) ** 2)
                pg_losses.append(-(adv * pi_lp) + kl_pen)

        if pg_losses:
            loss = torch.stack(pg_losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        avg_r = sum(step_rewards) / max(1, len(step_rewards))
        if step == 0:
            initial_reward = avg_r
        final_reward = avg_r

    return GRPOResult(
        initial_mean_reward=round(initial_reward, 4),
        final_mean_reward=round(final_reward, 4),
        steps=steps,
    )
