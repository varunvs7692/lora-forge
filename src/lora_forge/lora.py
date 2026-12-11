"""LoRA (Low-Rank Adaptation) layers, injection, parameter auditing, and zero-overhead merge."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ParamAudit:
    """Summary of frozen vs trainable parameter counts."""

    total_params: int
    trainable_params: int
    trainable_pct: float


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen `nn.Linear`: y = xW^T + (alpha/r) * x A^T B^T."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_features = base.in_features
        out_features = base.out_features
        self.lora_A = nn.Parameter(
            torch.empty(rank, in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        adapted = F.linear(
            F.linear(self.lora_dropout(x), self.lora_A),
            self.lora_B,
        )
        out: torch.Tensor = base_out + self.scaling * adapted
        return out

    def merge_to_linear(self) -> nn.Linear:
        """Fold LoRA delta weights into a standalone `nn.Linear` for zero-overhead inference."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            merged.weight.copy_(self.base.weight + delta)
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def audit_parameters(model: nn.Module) -> ParamAudit:
    """Count total and trainable parameters in `model`."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = round((trainable / max(1, total)) * 100.0, 2)
    return ParamAudit(total_params=total, trainable_params=trainable, trainable_pct=pct)


def inject_lora(
    model: nn.Module,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.05,
) -> list[str]:
    """Freeze base model and replace matching `nn.Linear` submodules with `LoRALinear`."""
    for param in model.parameters():
        param.requires_grad = False

    replaced: list[str] = []

    def _walk(module: nn.Module, prefix: str = "") -> None:
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and name in target_modules:
                setattr(
                    module,
                    name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced.append(full)
            else:
                _walk(child, full)

    _walk(model)
    return replaced


def merge_lora(model: nn.Module) -> int:
    """Merge all `LoRALinear` layers back into plain `nn.Linear` modules."""
    merged_count = 0

    def _walk(module: nn.Module) -> None:
        nonlocal merged_count
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merge_to_linear())
                merged_count += 1
            else:
                _walk(child)

    _walk(model)
    return merged_count


def save_lora_adapters(model: nn.Module, path: Path) -> None:
    """Save only LoRA A/B weights (ignoring frozen base weights)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    adapter_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if "lora_A" in k or "lora_B" in k
    }
    torch.save(adapter_state, path)


def load_lora_adapters(model: nn.Module, path: Path) -> None:
    """Load saved LoRA adapter weights into an injected model."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
