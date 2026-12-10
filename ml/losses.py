"""Imbalance-aware loss functions for HAM10000 classification."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassBalancedFocalLoss(nn.Module):
    """Class-Balanced Focal Loss (Cui et al., CVPR 2019).

    Uses effective number of samples E_n = (1 - beta^n) / (1 - beta) to weight
    rare classes alongside focal modulating factor (1 - p_t)^gamma.
    """

    def __init__(
        self,
        class_counts: list[int] | np.ndarray,
        beta: float = 0.999,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        counts = np.asarray(class_counts, dtype=np.float64)
        counts = np.maximum(counts, 1.0)
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.maximum(effective_num, 1e-12)
        weights = weights / np.sum(weights) * len(counts)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        target_probs = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        focal_factor = torch.pow(1.0 - target_probs, self.gamma)
        class_w = self.weights[targets]
        loss = -class_w * focal_factor * target_log_probs
        return loss.mean()


def build_loss(
    loss_name: str,
    class_counts: list[int] | np.ndarray,
    device: torch.device,
) -> nn.Module:
    """Factory for 'ce', 'weighted_ce', and 'cb_focal' losses."""
    name = loss_name.lower().strip()
    if name == "ce":
        return nn.CrossEntropyLoss().to(device)
    if name == "weighted_ce":
        counts = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
        weights = 1.0 / counts
        weights = weights / weights.sum() * len(counts)
        return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    if name == "cb_focal":
        return ClassBalancedFocalLoss(class_counts=class_counts).to(device)
    raise ValueError(f"Unsupported loss_name={loss_name!r}. Choose from 'ce', 'weighted_ce', 'cb_focal'.")
