"""Runtime multi-tenant LoRA adapter registry with non-mutating attach/detach."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRAAdapterRegistry:
    """Store named LoRA A/B tensor deltas and swap them without mutating frozen base weights."""

    def __init__(self) -> None:
        self._adapters: dict[str, dict[str, torch.Tensor]] = {}
        self._snapshots: dict[int, dict[str, torch.Tensor]] = {}
        self._active: dict[int, str] = {}

    def register(self, name: str, state: dict[str, torch.Tensor]) -> None:
        """Register a named LoRA adapter state dict after validating finite A/B tensors."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Adapter name must be non-empty.")
        if not state:
            raise ValueError(f"Adapter {clean_name!r} state dict must be non-empty.")
        stored: dict[str, torch.Tensor] = {}
        for key, tensor in state.items():
            if not (key.endswith(".lora_A") or key.endswith(".lora_B")):
                raise ValueError(f"Adapter key must target lora_A or lora_B, got {key!r}")
            is_finite = isinstance(tensor, torch.Tensor) and bool(
                torch.isfinite(tensor).all().item()
            )
            if not is_finite:
                raise ValueError(f"Adapter tensor {key!r} must contain only finite values.")
            stored[key] = tensor.detach().cpu().clone()
        self._adapters[clean_name] = stored

    def list_adapters(self) -> list[str]:
        """Return sorted names of registered adapters."""
        return sorted(self._adapters)

    def active_adapter(self, model: nn.Module) -> str | None:
        """Return currently active adapter name for `model`, or None."""
        return self._active.get(id(model))

    def remove(self, name: str) -> None:
        """Delete a registered adapter by name."""
        if name not in self._adapters:
            raise KeyError(f"Unknown adapter: {name!r}")
        self._adapters.pop(name)

    def activate(self, model: nn.Module, name: str, scale: float = 1.0) -> None:
        """Atomically validate and apply adapter `name` to `model`'s LoRA parameters."""
        if name not in self._adapters:
            raise KeyError(f"Unknown adapter: {name!r}")
        if not math.isfinite(scale):
            raise ValueError("Adapter scale must be finite.")
        params = dict(model.named_parameters())
        adapter = self._adapters[name]
        for key, tensor in adapter.items():
            if key not in params:
                raise KeyError(f"Model missing expected LoRA parameter: {key!r}")
            if params[key].shape != tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {key!r}: model={tuple(params[key].shape)} "
                    f"vs adapter={tuple(tensor.shape)}"
                )
        model_id = id(model)
        if model_id not in self._snapshots:
            self._snapshots[model_id] = {
                k: v.detach().cpu().clone()
                for k, v in params.items()
                if k.endswith(".lora_A") or k.endswith(".lora_B")
            }
        with torch.no_grad():
            for key, base_val in self._snapshots[model_id].items():
                params[key].copy_(base_val.to(device=params[key].device, dtype=params[key].dtype))
            for key, tensor in adapter.items():
                tgt = params[key]
                src = tensor.to(device=tgt.device, dtype=tgt.dtype)
                tgt.copy_(src * scale if key.endswith(".lora_B") else src)
        self._active[model_id] = name

    def deactivate(self, model: nn.Module) -> None:
        """Restore `model`'s LoRA parameters to their pre-activation snapshot."""
        model_id = id(model)
        snap = self._snapshots.pop(model_id, None)
        self._active.pop(model_id, None)
        if snap is None:
            return
        params = dict(model.named_parameters())
        with torch.no_grad():
            for key, base_val in snap.items():
                if key in params:
                    params[key].copy_(
                        base_val.to(device=params[key].device, dtype=params[key].dtype)
                    )


__all__ = ["LoRAAdapterRegistry"]
