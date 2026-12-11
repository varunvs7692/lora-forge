"""DoRA (Weight-Decomposed Low-Rank Adaptation, ICML 2024) & NF4 4-bit QLoRA modules."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from lora_forge.lora import LoRALinear
from lora_forge.nf4 import dequantize_nf4, quantize_nf4

PEFTMethod = Literal["lora", "dora", "qlora"]


class DoRALinear(nn.Module):
    """DoRA layer decoupling magnitude and direction: y = x (m * normalize_row(W0 + s*B@A))^T."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("DoRA rank must be positive")
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        with torch.no_grad():
            row_norms = base.weight.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        self.magnitude = nn.Parameter(row_norms.clone())

    def _effective_weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        directional = self.base.weight + delta
        col_norm = directional.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
        eff: torch.Tensor = self.magnitude * (directional / col_norm)
        return eff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_w = self._effective_weight()
        return F.linear(self.dropout(x), eff_w, self.base.bias)

    def merge_to_linear(self) -> nn.Linear:
        """Fold directional delta + magnitude vector into a single `nn.Linear`."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self._effective_weight())
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


class NF4QLoRALinear(nn.Module):
    """4-bit NF4 QLoRA layer storing frozen quantized uint8 base nibbles + trainable LoRA A/B."""

    packed_uint8: torch.Tensor
    absmax_scales: torch.Tensor

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        block_size: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("QLoRA rank must be positive")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.block_size = block_size
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        q = quantize_nf4(base.weight, block_size=block_size)
        self.register_buffer("packed_uint8", q.packed_uint8)
        self.register_buffer("absmax_scales", q.absmax_scales)
        self._orig_shape = q.original_shape
        self._numel = q.numel
        self._dtype = base.weight.dtype

        if base.bias is not None:
            self.register_buffer("base_bias", base.bias.detach().clone())
        else:
            self.base_bias: torch.Tensor | None = None

        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=dev, dtype=self._dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=dev, dtype=self._dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def dequantized_base_weight(self) -> torch.Tensor:
        """Reconstruct frozen base weight from packed 4-bit nibbles + FP16 block scales."""
        from lora_forge.nf4 import NF4Tensor

        q_view = NF4Tensor(
            packed_uint8=self.packed_uint8,
            absmax_scales=self.absmax_scales,
            original_shape=self._orig_shape,
            block_size=self.block_size,
            numel=self._numel,
        )
        return dequantize_nf4(q_view).to(self._dtype)

    def storage_bytes(self) -> int:
        """Actual storage bytes for packed NF4 base + trainable LoRA adapters."""
        nf4_b = int(self.packed_uint8.numel() + self.absmax_scales.numel() * 2)
        lora_b = int((self.lora_A.numel() + self.lora_B.numel()) * self.lora_A.element_size())
        bias_b = (
            int(self.base_bias.numel() * self.base_bias.element_size())
            if self.base_bias is not None
            else 0
        )
        return nf4_b + lora_b + bias_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base_w = self.dequantized_base_weight()
        base_out = F.linear(x, base_w, self.base_bias)
        adapted = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + self.scaling * adapted

    def merge_to_linear(self) -> nn.Linear:
        """Dequantize frozen NF4 weights and fold LoRA delta into a standard `nn.Linear`."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_bias is not None,
            device=self.lora_A.device,
            dtype=self._dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(
                self.dequantized_base_weight() + (self.lora_B @ self.lora_A) * self.scaling
            )
            if self.base_bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base_bias)
        return merged


def inject_peft(
    model: nn.Module,
    method: PEFTMethod = "dora",
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.0,
    block_size: int = 32,
) -> list[str]:
    """Freeze model and wrap matching `nn.Linear` modules with LoRA, DoRA, or NF4 QLoRA."""
    for p in model.parameters():
        p.requires_grad = False

    replaced: list[str] = []
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(
            full_name == name or full_name.endswith(f".{name}") for name in target_modules
        ):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            targets.append((parent, attr, mod))
            replaced.append(full_name)

    for parent, attr, lin in targets:
        wrapped: nn.Module
        if method == "lora":
            wrapped = LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout)
        elif method == "dora":
            wrapped = DoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout)
        else:
            wrapped = NF4QLoRALinear(
                lin, rank=rank, alpha=alpha, block_size=block_size, dropout=dropout
            )
        setattr(parent, attr, wrapped)
    return replaced


def merge_peft(model: nn.Module) -> int:
    """Merge all LoRA / DoRA / NF4 QLoRA wrappers in-place back into `nn.Linear`."""
    count = 0
    targets: list[tuple[nn.Module, str, nn.Module]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, DoRALinear, NF4QLoRALinear)):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            targets.append((parent, attr, mod))
    for parent, attr, wrapper in targets:
        assert isinstance(wrapper, (LoRALinear, DoRALinear, NF4QLoRALinear))
        setattr(parent, attr, wrapper.merge_to_linear())
        count += 1
    return count


def estimate_weight_bytes(model: nn.Module) -> int:
    """Measure live weight + adapter byte footprint accounting for packed NF4 layers."""
    seen_data_ptrs: set[int] = set()
    total = 0
    for mod in model.modules():
        if isinstance(mod, NF4QLoRALinear):
            total += mod.storage_bytes()
            seen_data_ptrs.add(mod.packed_uint8.data_ptr())
            seen_data_ptrs.add(mod.absmax_scales.data_ptr())
            seen_data_ptrs.add(mod.lora_A.data_ptr())
            seen_data_ptrs.add(mod.lora_B.data_ptr())
            if mod.base_bias is not None:
                seen_data_ptrs.add(mod.base_bias.data_ptr())
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.data_ptr() not in seen_data_ptrs:
            seen_data_ptrs.add(tensor.data_ptr())
            total += int(tensor.numel() * tensor.element_size())
    return total
