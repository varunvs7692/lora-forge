"""Post-training dynamic INT8 quantization and memory footprint comparison."""

from __future__ import annotations

import io
import warnings

import torch
import torch.nn as nn

from lora_forge.model import NanoLLM


def model_size_kb(model: nn.Module) -> float:
    """Measure serialized state_dict size in kilobytes."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(len(buf.getvalue()) / 1024.0, 2)


def quantize_dynamic_int8(model: NanoLLM) -> NanoLLM:
    """Apply PyTorch dynamic qint8 quantization to all linear layers after LoRA merge."""
    model.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        quantized: NanoLLM = torch.ao.quantization.quantize_dynamic(  # type: ignore[no-untyped-call]
            model,
            {nn.Linear},
            dtype=torch.qint8,
        )
    return quantized
