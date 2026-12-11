"""HuggingFace SmolLM2 fine-tuning & unseen eval (LoRA vs DoRA vs NF4 QLoRA)."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_forge.dora_qlora import (
    PEFTMethod,
    estimate_weight_bytes,
    inject_peft,
    merge_peft,
)
from lora_forge.lora import audit_parameters, inject_lora, merge_lora, save_lora_adapters


@dataclass(frozen=True)
class ToolExample:
    """Single prompt -> target JSON tool invocation example."""

    prompt: str
    expected: dict[str, str]

    @property
    def target_json(self) -> str:
        return " " + json.dumps(self.expected, separators=(",", ":"))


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
    unseen_eval_exact: float


@dataclass(frozen=True)
class PEFTBenchmarkRow:
    """Generalization & footprint comparison across LoRA, DoRA, and 4-bit NF4 QLoRA."""

    method: str
    total_params: int
    trainable_params: int
    trainable_pct: float
    weight_mb: float
    initial_loss: float
    final_loss: float
    train_sec: float
    unseen_json_valid_rate: float
    unseen_exact_match_rate: float


def build_structured_tool_split() -> tuple[list[ToolExample], list[ToolExample]]:
    """Create disjoint train (20) and strictly unseen validation (8) multi-tool examples."""
    train_specs = [
        ("logs", "auth-svc", "error", {"tool": "search_logs", "svc": "auth-svc", "lvl": "error"}),
        ("logs", "api-gw", "warn", {"tool": "search_logs", "svc": "api-gw", "lvl": "warn"}),
        (
            "logs",
            "billing-db",
            "error",
            {"tool": "search_logs", "svc": "billing-db", "lvl": "error"},
        ),
        (
            "logs",
            "worker-pool",
            "warn",
            {"tool": "search_logs", "svc": "worker-pool", "lvl": "warn"},
        ),
        (
            "logs",
            "kafka-relay",
            "critical",
            {"tool": "search_logs", "svc": "kafka-relay", "lvl": "critical"},
        ),
        (
            "metrics",
            "redis-cache",
            "p99",
            {"tool": "query_metrics", "svc": "redis-cache", "metric": "p99"},
        ),
        (
            "metrics",
            "checkout-gw",
            "cpu",
            {"tool": "query_metrics", "svc": "checkout-gw", "metric": "cpu"},
        ),
        (
            "metrics",
            "payments-api",
            "rps",
            {"tool": "query_metrics", "svc": "payments-api", "metric": "rps"},
        ),
        (
            "metrics",
            "billing-db",
            "iops",
            {"tool": "query_metrics", "svc": "billing-db", "metric": "iops"},
        ),
        (
            "metrics",
            "auth-svc",
            "err_rate",
            {"tool": "query_metrics", "svc": "auth-svc", "metric": "err_rate"},
        ),
        (
            "traces",
            "checkout-gw",
            "502",
            {"tool": "trace_spans", "svc": "checkout-gw", "code": "502"},
        ),
        (
            "traces",
            "payments-api",
            "504",
            {"tool": "trace_spans", "svc": "payments-api", "code": "504"},
        ),
        ("traces", "api-gw", "429", {"tool": "trace_spans", "svc": "api-gw", "code": "429"}),
        (
            "traces",
            "kafka-relay",
            "500",
            {"tool": "trace_spans", "svc": "kafka-relay", "code": "500"},
        ),
        (
            "traces",
            "redis-cache",
            "timeout",
            {"tool": "trace_spans", "svc": "redis-cache", "code": "timeout"},
        ),
        (
            "restart",
            "worker-pool",
            "oom",
            {"tool": "restart_pod", "svc": "worker-pool", "reason": "oom"},
        ),
        (
            "restart",
            "kafka-relay",
            "deadlock",
            {"tool": "restart_pod", "svc": "kafka-relay", "reason": "deadlock"},
        ),
        (
            "restart",
            "api-gw",
            "crashloop",
            {"tool": "restart_pod", "svc": "api-gw", "reason": "crashloop"},
        ),
        (
            "restart",
            "billing-db",
            "disk_full",
            {"tool": "restart_pod", "svc": "billing-db", "reason": "disk_full"},
        ),
        (
            "restart",
            "payments-api",
            "oom",
            {"tool": "restart_pod", "svc": "payments-api", "reason": "oom"},
        ),
    ]

    # Completely unseen service names + combinations NEVER present in training data
    eval_specs = [
        (
            "logs",
            "inventory-svc",
            "error",
            {"tool": "search_logs", "svc": "inventory-svc", "lvl": "error"},
        ),
        (
            "logs",
            "fraud-engine",
            "critical",
            {"tool": "search_logs", "svc": "fraud-engine", "lvl": "critical"},
        ),
        (
            "metrics",
            "vector-index",
            "p99",
            {"tool": "query_metrics", "svc": "vector-index", "metric": "p99"},
        ),
        (
            "metrics",
            "search-router",
            "cpu",
            {"tool": "query_metrics", "svc": "search-router", "metric": "cpu"},
        ),
        (
            "traces",
            "gateway-edge",
            "502",
            {"tool": "trace_spans", "svc": "gateway-edge", "code": "502"},
        ),
        (
            "traces",
            "webhook-sink",
            "504",
            {"tool": "trace_spans", "svc": "webhook-sink", "code": "504"},
        ),
        (
            "restart",
            "order-worker",
            "oom",
            {"tool": "restart_pod", "svc": "order-worker", "reason": "oom"},
        ),
        (
            "restart",
            "quota-proxy",
            "crashloop",
            {"tool": "restart_pod", "svc": "quota-proxy", "reason": "crashloop"},
        ),
    ]

    def _make(rows: list[tuple[str, str, str, dict[str, str]]]) -> list[ToolExample]:
        out: list[ToolExample] = []
        for kind, svc, arg, expected in rows:
            prompt = f"Extract tool JSON -> action={kind} service={svc} arg={arg} ->"
            out.append(ToolExample(prompt=prompt, expected=expected))
        return out

    return _make(train_specs), _make(eval_specs)


def _greedy_generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 34,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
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


def evaluate_tool_examples(
    model: Any,
    tokenizer: Any,
    examples: list[ToolExample],
) -> tuple[float, float, list[str]]:
    """Measure JSON parse validity & exact schema/entity match on unseen prompts."""
    model.eval()
    valid = 0
    exact = 0
    outputs: list[str] = []
    for ex in examples:
        raw = _greedy_generate(model, tokenizer, ex.prompt)
        # Trim at closing brace if trailing whitespace/prose occurs
        candidate = raw
        if "{" in raw and "}" in raw:
            candidate = raw[raw.index("{") : raw.index("}") + 1]
        outputs.append(raw)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                valid += 1
                if parsed == ex.expected:
                    exact += 1
        except json.JSONDecodeError:
            continue
    total = max(1, len(examples))
    return round(valid / total, 4), round(exact / total, 4), outputs


def _encode_minibatches(
    tokenizer: Any,
    examples: list[ToolExample],
    batch_size: int = 4,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    pad_id = int(tokenizer.pad_token_id)
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx in range(0, len(examples), batch_size):
        chunk = examples[idx : idx + batch_size]
        seqs: list[tuple[list[int], list[int]]] = []
        max_len = 0
        for ex in chunk:
            p_ids = tokenizer.encode(ex.prompt, add_special_tokens=True)
            t_ids = [
                *tokenizer.encode(ex.target_json, add_special_tokens=False),
                tokenizer.eos_token_id,
            ]
            full = p_ids + t_ids
            inp = full[:-1]
            tgt = [-100 if pos < len(p_ids) - 1 else tok for pos, tok in enumerate(full[1:])]
            seqs.append((inp, tgt))
            max_len = max(max_len, len(inp))
        inp_pad = [inp + [pad_id] * (max_len - len(inp)) for inp, _ in seqs]
        mask_pad = [[1] * len(inp) + [0] * (max_len - len(inp)) for inp, _ in seqs]
        tgt_pad = [tgt + [-100] * (max_len - len(tgt)) for _, tgt in seqs]
        batches.append(
            (
                torch.tensor(inp_pad, dtype=torch.long),
                torch.tensor(mask_pad, dtype=torch.long),
                torch.tensor(tgt_pad, dtype=torch.long),
            )
        )
    return batches


def run_hf_peft_benchmark(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    methods: tuple[PEFTMethod, ...] = ("lora", "dora", "qlora"),
    steps: int = 20,
    lr: float = 1.8e-3,
    eval_limit: int = 6,
) -> list[PEFTBenchmarkRow]:
    """Compare Base vs LoRA vs DoRA vs NF4 QLoRA on strictly unseen tool-calling prompts."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    train_set, eval_set = build_structured_tool_split()
    eval_slice = eval_set[:eval_limit]
    batches = _encode_minibatches(tokenizer, train_set, batch_size=4)

    base_valid, base_exact, _ = evaluate_tool_examples(base_model, tokenizer, eval_slice)
    base_audit = audit_parameters(base_model)
    rows: list[PEFTBenchmarkRow] = [
        PEFTBenchmarkRow(
            method="base_zeroshot",
            total_params=base_audit.total_params,
            trainable_params=0,
            trainable_pct=0.0,
            weight_mb=round(estimate_weight_bytes(base_model) / (1024.0 * 1024.0), 2),
            initial_loss=0.0,
            final_loss=0.0,
            train_sec=0.0,
            unseen_json_valid_rate=base_valid,
            unseen_exact_match_rate=base_exact,
        )
    ]

    for method in methods:
        model = copy.deepcopy(base_model)
        inject_peft(
            model,
            method=method,
            target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
            rank=4,
            alpha=8.0,
            block_size=32,
        )
        audit = audit_parameters(model)
        weight_mb = round(estimate_weight_bytes(model) / (1024.0 * 1024.0), 2)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr)

        started = time.perf_counter()
        model.train()
        init_loss = 0.0
        fin_loss = 0.0
        for step in range(steps):
            inp_t, mask_t, tgt_t = batches[step % len(batches)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=inp_t, attention_mask=mask_t).logits
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), tgt_t.view(-1), ignore_index=-100
            )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            val = float(loss.item())
            if step == 0:
                init_loss = val
            fin_loss = val
        train_sec = round(time.perf_counter() - started, 2)

        merge_peft(model)
        valid_r, exact_r, _ = evaluate_tool_examples(model, tokenizer, eval_slice)
        rows.append(
            PEFTBenchmarkRow(
                method=method,
                total_params=audit.total_params,
                trainable_params=audit.trainable_params,
                trainable_pct=audit.trainable_pct,
                weight_mb=weight_mb,
                initial_loss=round(init_loss, 4),
                final_loss=round(fin_loss, 4),
                train_sec=train_sec,
                unseen_json_valid_rate=valid_r,
                unseen_exact_match_rate=exact_r,
            )
        )

    return rows


def run_hf_smol_lora_demo(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    steps: int = 12,
    lr: float = 1e-3,
    adapter_out: Path | None = None,
) -> HFPretrainedLoRAResult:
    """Fine-tune real SmolLM2-135M with LoRALinear & check unseen held-out accuracy."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    train_set, eval_set = build_structured_tool_split()
    test_ex = eval_set[0]  # Strictly unseen 'inventory-svc'
    base_output = _greedy_generate(model, tokenizer, test_ex.prompt)

    inject_lora(
        model,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    audit = audit_parameters(model)
    batches = _encode_minibatches(tokenizer, train_set, batch_size=4)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    started = time.perf_counter()
    model.train()
    initial_loss = 0.0
    final_loss = 0.0

    for step in range(steps):
        total_loss = 0.0
        for inp_t, mask_t, tgt_t in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=inp_t, attention_mask=mask_t).logits
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), tgt_t.view(-1), ignore_index=-100
            )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        avg = total_loss / len(batches)
        if step == 0:
            initial_loss = avg
        final_loss = avg

    train_sec = round(time.perf_counter() - started, 2)
    adapted_output = _greedy_generate(model, tokenizer, test_ex.prompt)

    adapter_kb = 0.0
    if adapter_out is not None:
        save_lora_adapters(model, adapter_out)
        adapter_kb = round(adapter_out.stat().st_size / 1024.0, 2)

    merge_lora(model)
    merged_output = _greedy_generate(model, tokenizer, test_ex.prompt)
    _, exact_rate, _ = evaluate_tool_examples(model, tokenizer, eval_set[:4])

    return HFPretrainedLoRAResult(
        model_name=model_name,
        total_params=audit.total_params,
        trainable_params=audit.trainable_params,
        trainable_pct=audit.trainable_pct,
        initial_loss=round(initial_loss, 4),
        final_loss=round(final_loss, 4),
        train_sec=train_sec,
        adapter_size_kb=adapter_kb,
        sample_prompt=test_ex.prompt,
        base_output=base_output,
        adapted_output=adapted_output,
        merged_output=merged_output,
        unseen_eval_exact=exact_rate,
    )
