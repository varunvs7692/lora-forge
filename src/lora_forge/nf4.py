"""QLoRA 4-bit NormalFloat (NF4) block-wise quantization & bit-packing from scratch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

# Exact 16-level NormalFloat4 codebook from Dettmers et al. (QLoRA, 2023)
NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


@dataclass(frozen=True)
class NF4Tensor:
    """Packed 4-bit block-wise quantized weight tensor."""

    packed_uint8: torch.Tensor
    absmax_scales: torch.Tensor
    original_shape: tuple[int, ...]
    block_size: int
    numel: int

    def storage_bytes(self) -> int:
        """Total bytes consumed by packed nibbles + FP16/FP32 block scales."""
        return int(self.packed_uint8.numel() + (self.absmax_scales.numel() * 2))


def quantize_nf4(weight: torch.Tensor, block_size: int = 32) -> NF4Tensor:
    """Quantize FP32 weight tensor into packed 4-bit NormalFloat nibbles with block absmax."""
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError("block_size must be a positive even integer")
    flat = weight.detach().to(torch.float32).reshape(-1)
    numel = flat.numel()
    pad_len = (-numel) % block_size
    if pad_len:
        flat = torch.cat([flat, torch.zeros(pad_len, dtype=torch.float32)])

    blocks = flat.view(-1, block_size)
    absmax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    normalized = blocks / absmax

    # Nearest-neighbor mapping to 16-entry NF4 quantile codebook
    codebook = NF4_CODEBOOK.to(weight.device)
    dists = torch.abs(normalized.unsqueeze(-1) - codebook)
    indices = torch.argmin(dists, dim=-1).to(torch.uint8).reshape(-1)

    # Pack two 4-bit indices into every uint8 byte
    even = indices[0::2]
    odd = indices[1::2]
    packed = (even << 4) | odd
    return NF4Tensor(
        packed_uint8=packed,
        absmax_scales=absmax.squeeze(-1).to(torch.float16),
        original_shape=tuple(weight.shape),
        block_size=block_size,
        numel=numel,
    )


def dequantize_nf4(q_tensor: NF4Tensor) -> torch.Tensor:
    """Unpack 4-bit NF4 nibbles and rescale back to FP32."""
    packed = q_tensor.packed_uint8
    even = (packed >> 4) & 0x0F
    odd = packed & 0x0F
    indices = torch.stack([even, odd], dim=-1).reshape(-1).long()

    codebook = NF4_CODEBOOK.to(packed.device)
    vals = codebook[indices].view(-1, q_tensor.block_size)
    rescaled = (vals * q_tensor.absmax_scales.to(torch.float32).unsqueeze(-1)).reshape(-1)
    return rescaled[: q_tensor.numel].view(q_tensor.original_shape)


@dataclass(frozen=True)
class NF4BenchmarkStats:
    """Compression ratio and reconstruction fidelity of NF4 vs FP32."""

    fp32_bytes: int
    nf4_bytes: int
    compression_ratio_x: float
    rmse: float
    cosine_similarity: float


def benchmark_nf4_layer(linear: nn.Linear, block_size: int = 32) -> NF4BenchmarkStats:
    """Measure NF4 memory compression and reconstruction error on an `nn.Linear` weight."""
    w = linear.weight.detach().to(torch.float32)
    q = quantize_nf4(w, block_size=block_size)
    recon = dequantize_nf4(q)
    rmse = float(torch.sqrt(torch.mean((w - recon) ** 2)).item())
    cos = float(
        torch.nn.functional.cosine_similarity(w.reshape(1, -1), recon.reshape(1, -1)).item()
    )
    fp32_b = int(w.numel() * 4)
    nf4_b = q.storage_bytes()
    return NF4BenchmarkStats(
        fp32_bytes=fp32_b,
        nf4_bytes=nf4_b,
        compression_ratio_x=round(fp32_b / max(1, nf4_b), 2),
        rmse=round(rmse, 6),
        cosine_similarity=round(cos, 6),
    )
