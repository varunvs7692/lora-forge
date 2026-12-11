"""Sparse Mixture-of-Experts (MoE) layer with Top-K routing and load-balancing loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MoERoutingStats:
    """Routing telemetry showing expert load balance and auxiliary loss."""

    aux_loss: float
    expert_fractions: list[float]
    load_imbalance_ratio: float


class SparseMoELayer(nn.Module):
    """Token-choice Top-K Mixture-of-Experts FFN with Switch-style load-balancing penalty."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_ff, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_ff, d_model, bias=False),
                )
                for _ in range(num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, MoERoutingStats]:
        """Route each token to top-k experts and return `(output, aux_loss, stats)`."""
        bsz, seq_len, d_model = x.shape
        flat_x = x.view(-1, d_model)  # [T, D]
        n_tokens = flat_x.size(0)

        router_logits = self.router(flat_x)  # [T, E]
        router_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(flat_x)
        dispatch_counts = torch.zeros(self.num_experts, device=x.device)

        for expert_id, expert in enumerate(self.experts):
            mask = topk_idx == expert_id  # [T, K]
            token_hits = mask.any(dim=-1)
            if not token_hits.any():
                continue
            dispatch_counts[expert_id] = mask.float().sum()
            selected_x = flat_x[token_hits]
            expert_out = expert(selected_x)
            # Sum weights if expert selected (at most once per token since topk indices unique)
            token_weight = (topk_weights * mask.float()).sum(dim=-1)[token_hits].unsqueeze(-1)
            output[token_hits] += expert_out * token_weight

        # Switch Transformer load-balancing auxiliary loss: N * sum(f_i * P_i)
        f_i = dispatch_counts / max(1.0, float(n_tokens * self.top_k))
        p_i = router_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(f_i * p_i)

        fractions = [round(float(v), 4) for v in f_i.detach().tolist()]
        max_f = max(fractions) if fractions else 0.0
        min_f = min(fractions) if fractions else 0.0
        imbalance = round(max_f / max(1e-4, min_f), 2) if max_f > 0 else 1.0

        stats = MoERoutingStats(
            aux_loss=round(float(aux_loss.item()), 5),
            expert_fractions=fractions,
            load_imbalance_ratio=imbalance,
        )
        return output.view(bsz, seq_len, d_model), aux_loss, stats
