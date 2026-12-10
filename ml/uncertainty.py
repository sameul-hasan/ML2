"""Monte Carlo Dropout uncertainty, Temperature Scaling calibration, and selective triage."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.utils import CLASSES, HIGH_RISK_CLASSES


def enable_mc_dropout(model: nn.Module) -> None:
    """Set model to eval() while keeping nn.Dropout layers active for MC sampling."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    images: torch.Tensor,
    meta: torch.Tensor | None = None,
    n_samples: int = 20,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Run stochastic MC Dropout forward passes and compute uncertainty metrics.

    Returns:
        probs: (B, C) mean predictive probabilities
        entropy: (B,) total predictive entropy H(y|x)
        mutual_info: (B,) epistemic uncertainty (BALD / mutual information)
        variance: (B, C) per-class probability variance across passes
    """
    enable_mc_dropout(model)
    temp = max(float(temperature), 1e-4)

    all_probs: list[torch.Tensor] = []
    for _ in range(n_samples):
        logits = model(images, meta) / temp
        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs)

    stacked = torch.stack(all_probs, dim=0)  # (S, B, C)
    mean_probs = stacked.mean(dim=0)  # (B, C)
    eps = 1e-8

    # Predictive entropy: -sum(p * log(p))
    entropy = -(mean_probs * torch.log(mean_probs.clamp(min=eps))).sum(dim=-1)

    # Expected entropy across MC samples: E[H(y|x, w)]
    sample_entropies = -(stacked * torch.log(stacked.clamp(min=eps))).sum(dim=-1)  # (S, B)
    expected_entropy = sample_entropies.mean(dim=0)

    # Epistemic uncertainty (Mutual Information) >= 0
    mutual_info = (entropy - expected_entropy).clamp(min=0.0)
    variance = stacked.var(dim=0, unbiased=False)

    return {
        "probs": mean_probs,
        "entropy": entropy,
        "mutual_info": mutual_info,
        "variance": variance,
    }


class TemperatureScaler(nn.Module):
    """Post-hoc single-parameter temperature scaling fitted on validation logits."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * init_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = self.temperature.clamp(min=0.05, max=20.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
        """Fit temperature via L-BFGS to minimize validation NLL."""
        device = val_logits.device
        self.to(device)
        nll_criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=100)

        def _eval() -> torch.Tensor:
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(_eval)
        with torch.no_grad():
            self.temperature.clamp_(min=0.05, max=20.0)
        return float(self.temperature.item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop_in_bin
    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multi-class Brier score."""
    num_classes = probs.shape[-1]
    one_hot = np.eye(num_classes, dtype=np.float64)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))


def selective_prediction_curve(
    probs: np.ndarray,
    uncertainties: np.ndarray,
    labels: np.ndarray,
    coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> list[dict[str, float]]:
    """Evaluate accuracy and high-risk sensitivity across selective referral coverages."""
    preds = np.argmax(probs, axis=-1)
    high_risk_indices = {i for i, c in enumerate(CLASSES) if c in HIGH_RISK_CLASSES}
    order = np.argsort(uncertainties)  # lowest uncertainty first

    results: list[dict[str, float]] = []
    n = len(labels)
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        kept_idx = order[:k]
        kept_preds = preds[kept_idx]
        kept_labels = labels[kept_idx]
        acc = float(np.mean(kept_preds == kept_labels))

        hr_mask = np.isin(kept_labels, list(high_risk_indices))
        if np.any(hr_mask):
            hr_sens = float(np.mean(np.isin(kept_preds[hr_mask], list(high_risk_indices))))
        else:
            hr_sens = 1.0

        results.append(
            {
                "coverage": float(cov),
                "n_kept": int(k),
                "accuracy": acc,
                "high_risk_sensitivity": hr_sens,
            }
        )
    return results


def triage_decision(
    probs: np.ndarray,
    entropy: float,
    confidence_threshold: float = 0.70,
    entropy_threshold: float = 0.75,
) -> dict[str, str | float | bool]:
    """Produce clinical triage recommendation from calibrated probabilities and entropy."""
    pred_idx = int(np.argmax(probs))
    pred_class = CLASSES[pred_idx]
    confidence = float(probs[pred_idx])
    is_high_risk = pred_class in HIGH_RISK_CLASSES

    if entropy > entropy_threshold or confidence < confidence_threshold:
        action = "REFER_TO_SPECIALIST"
        reason = (
            f"High predictive uncertainty (entropy={entropy:.3f}, confidence={confidence:.2%}); "
            "specialist dermatoscopic review recommended."
        )
    elif is_high_risk:
        action = "HIGH_RISK_PRIORITY"
        reason = f"High-risk lesion ({pred_class}) detected with {confidence:.2%} confidence; prioritize dermatology referral."
    else:
        action = "AUTO_TRIAGE_LOW_RISK"
        reason = f"Low-risk lesion ({pred_class}) with high confidence ({confidence:.2%}) and low uncertainty."

    return {
        "predicted_class": pred_class,
        "confidence": confidence,
        "entropy": float(entropy),
        "is_high_risk": is_high_risk,
        "triage_action": action,
        "reason": reason,
    }
