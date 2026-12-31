"""Tests for CoW prefix sharing in PagedKVCache, LoRAAdapterRegistry, and OpenAI routes."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from lora_forge.adapter_registry import LoRAAdapterRegistry
from lora_forge.api import create_app
from lora_forge.lora import inject_lora
from lora_forge.openai_compat import DEFAULT_MODEL_ID
from lora_forge.paged_kv import PagedKVCache


def test_paged_kv_cow_fork_isolation_and_reclamation() -> None:
    cache = PagedKVCache(num_layers=2, num_blocks=6, block_size=4, n_kv_heads=2, head_dim=4)
    k_prefix = torch.randn(2, 6, 4)  # fills blk 0 (4 tok) + partial blk 1 (2 tok)
    v_prefix = torch.randn(2, 6, 4)
    for layer in range(2):
        cache.append_kv("parent", layer, k_prefix, v_prefix)

    parent_blocks_before = list(cache.page_tables["parent"])
    free_before = len(cache.free_blocks)
    assert len(parent_blocks_before) == 2

    shared = cache.fork_sequence("parent", "child")
    assert shared == parent_blocks_before
    assert cache.shared_block_count() == 2
    assert len(cache.free_blocks) == free_before  # zero extra blocks allocated on fork

    with pytest.raises(KeyError):
        cache.fork_sequence("missing", "x")
    with pytest.raises(ValueError, match="already exists"):
        cache.fork_sequence("parent", "child")

    # Mutate partial shared block 1 on child -> must trigger exactly 1 CoW copy across layers.
    k_child = torch.full((2, 1, 4), 7.0)
    v_child = torch.full((2, 1, 4), -3.0)
    for layer in range(2):
        cache.append_kv("child", layer, k_child, v_child)
    assert cache.cow_copies == 1
    assert cache.shared_block_count() == 1  # full block 0 still shared!

    pk_parent, pv_parent = cache.gather_kv("parent", 0)
    pk_child, pv_child = cache.gather_kv("child", 0)
    assert torch.allclose(pk_parent, k_prefix)
    assert torch.allclose(pv_parent, v_prefix)
    assert pk_child.shape == (2, 7, 4)
    assert torch.allclose(pk_child[:, :6, :], k_prefix)
    assert torch.allclose(pk_child[:, 6:, :], k_child)
    assert torch.allclose(pv_child[:, 6:, :], v_child)

    # Free parent first -> shared block 0 must stay alive for child.
    cache.free_sequence("parent")
    assert cache.shared_block_count() == 0
    pk_child_after, _ = cache.gather_kv("child", 0)
    assert torch.allclose(pk_child_after[:, :6, :], k_prefix)

    # Free child -> 100% block reclamation.
    cache.free_sequence("child")
    assert len(cache.free_blocks) == cache.num_blocks
    assert cache.block_ref_counts == {}
    assert cache.page_tables == {}


def test_paged_kv_cow_memory_error_is_atomic() -> None:
    cache = PagedKVCache(num_layers=2, num_blocks=2, block_size=4, n_kv_heads=2, head_dim=4)
    k = torch.randn(2, 6, 4)
    v = torch.randn(2, 6, 4)
    for layer in range(2):
        cache.append_kv("p", layer, k, v)
    cache.fork_sequence("p", "c")
    assert len(cache.free_blocks) == 0

    with pytest.raises(MemoryError):
        cache.append_kv("c", 0, torch.randn(2, 1, 4), torch.randn(2, 1, 4))
    assert cache.cow_copies == 0
    assert cache.shared_block_count() == 2
    assert cache.seq_lengths["c"] == 6
    cache.free_sequence("p")
    cache.free_sequence("c")
    assert len(cache.free_blocks) == 2


def test_lora_adapter_registry_isolation_and_validation() -> None:
    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.q_proj(x)
            return out

    torch.manual_seed(7)
    model = TinyBlock()
    inject_lora(model, target_modules=("q_proj",), rank=2, alpha=4.0, dropout=0.0)
    base_weight_before = model.q_proj.base.weight.clone()  # type: ignore[union-attr]
    x = torch.randn(2, 8)
    y_init = model(x).detach().clone()

    reg = LoRAAdapterRegistry()
    adapter_a = {
        "q_proj.lora_A": torch.ones(2, 8) * 0.25,
        "q_proj.lora_B": torch.ones(8, 2) * 0.5,
    }
    reg.register("tenant_a", adapter_a)
    assert reg.list_adapters() == ["tenant_a"]

    with pytest.raises(ValueError, match="finite"):
        reg.register("bad_nan", {"q_proj.lora_B": torch.tensor([[float("nan"), 0.0]])})
    with pytest.raises(ValueError, match="lora_A or lora_B"):
        reg.register("bad_key", {"q_proj.base.weight": torch.zeros(8, 8)})

    reg.activate(model, "tenant_a", scale=1.0)
    assert reg.active_adapter(model) == "tenant_a"
    y_adapted = model(x).detach().clone()
    assert not torch.allclose(y_adapted, y_init)
    assert torch.equal(model.q_proj.base.weight, base_weight_before)  # type: ignore[union-attr]

    reg.deactivate(model)
    assert reg.active_adapter(model) is None
    assert torch.allclose(model(x).detach(), y_init)
    assert torch.equal(model.q_proj.base.weight, base_weight_before)  # type: ignore[union-attr]


def test_openai_compat_models_and_chat_completions() -> None:
    client = TestClient(create_app())
    models_res = client.get("/v1/models")
    assert models_res.status_code == 200
    assert models_res.json()["data"][0]["id"] == DEFAULT_MODEL_ID

    json_res = client.post(
        "/v1/chat/completions",
        json={
            "model": DEFAULT_MODEL_ID,
            "messages": [{"role": "user", "content": "tool: find error logs in auth-svc"}],
            "max_tokens": 12,
            "stream": False,
        },
    )
    assert json_res.status_code == 200
    body = json_res.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == (
        body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )

    sse_res = client.post(
        "/v1/chat/completions",
        json={
            "model": DEFAULT_MODEL_ID,
            "messages": [{"role": "user", "content": "tool: find error logs"}],
            "max_tokens": 8,
            "stream": True,
        },
    )
    assert sse_res.status_code == 200
    assert "text/event-stream" in sse_res.headers["content-type"]
    lines = [ln for ln in sse_res.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    first = json.loads(lines[0].removeprefix("data: "))
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"]["role"] == "assistant"

    # Existing /api/generate stays backwards-compatible.
    gen_res = client.post("/api/generate", json={"prompt": "hello world", "max_new_tokens": 8})
    assert gen_res.status_code == 200
    assert "output" in gen_res.json()
