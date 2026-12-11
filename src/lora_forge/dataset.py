"""Structured general-retention and JSON tool-calling datasets for LoRA ablation."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    """Prompt-target pair for causal instruction fine-tuning."""

    prompt: str
    target: str
    kind: str  # "general" | "tool"


def build_datasets(seed: int = 42) -> dict[str, list[Example]]:
    """Build deterministic general pretrain/retention and JSON tool-calling splits."""
    rng = random.Random(seed)

    # 1. General knowledge + entity vocabulary pretraining corpus
    general_pairs = [
        ("gen: port postgres", "5432"),
        ("gen: port redis", "6379"),
        ("gen: port http", "80"),
        ("gen: port https", "443"),
        ("gen: status 200", "ok"),
        ("gen: status 401", "unauthorized"),
        ("gen: status 404", "not_found"),
        ("gen: status 429", "rate_limit"),
        ("gen: status 503", "unavailable"),
        ("gen: add 2 3", "5"),
        ("gen: add 4 5", "9"),
        ("gen: add 6 2", "8"),
        ("gen: add 3 4", "7"),
        ("gen: proto grpc", "http2"),
        ("gen: proto rest", "http1"),
        ("gen: cache lfu", "freq"),
        ("gen: cache lru", "recent"),
        ("gen: db acid", "tx"),
        ("gen: svc auth-svc", "auth-svc"),
        ("gen: svc api-gw", "api-gw"),
        ("gen: svc billing-db", "billing-db"),
        ("gen: svc worker-pool", "worker-pool"),
        ("gen: reg us-east", "us-east"),
        ("gen: reg eu-west", "eu-west"),
        ("gen: reg ap-south", "ap-south"),
    ]
    general_all = [Example(prompt=p, target=t, kind="general") for p, t in general_pairs]

    # 2. Structured JSON tool-calling corpus (4 tools x services x params)
    services = ["auth-svc", "api-gw", "billing-db", "worker-pool"]
    regions = ["us-east", "eu-west", "ap-south"]
    levels = ["error", "warn"]
    counts = [2, 4, 8]

    tool_all: list[Example] = []
    for svc in services:
        for lvl in levels:
            tool_all.append(
                Example(
                    prompt=f"tool: find {lvl} logs in {svc}",
                    target=json.dumps({"tool": "search_logs", "svc": svc, "lvl": lvl}),
                    kind="tool",
                )
            )
        for reg in regions:
            tool_all.append(
                Example(
                    prompt=f"tool: restart pod {svc} in {reg}",
                    target=json.dumps({"tool": "restart_pod", "svc": svc, "reg": reg}),
                    kind="tool",
                )
            )
        for n in counts:
            tool_all.append(
                Example(
                    prompt=f"tool: scale {svc} to {n}",
                    target=json.dumps({"tool": "scale_workers", "svc": svc, "n": n}),
                    kind="tool",
                )
            )
        for op in ("count", "sum"):
            tool_all.append(
                Example(
                    prompt=f"tool: sql {op} rows in {svc}",
                    target=json.dumps({"tool": "query_sql", "db": svc, "op": op}),
                    kind="tool",
                )
            )

    rng.shuffle(tool_all)
    split = int(len(tool_all) * 0.75)
    tool_train = tool_all[:split]
    tool_eval = tool_all[split:]

    return {
        "general_train": general_all,
        "general_eval": general_all[:12],
        "tool_train": tool_train,
        "tool_eval": tool_eval,
    }


def all_corpus_texts(datasets: dict[str, list[Example]]) -> list[str]:
    """Collect all prompt and target strings to train a shared BPE vocabulary."""
    texts: list[str] = []
    for group in datasets.values():
        for ex in group:
            texts.append(ex.prompt)
            texts.append(ex.target)
    return texts
