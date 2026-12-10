"""Automated smoke tests for the DermTriage ML pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.dataset import META_DIM, encode_metadata
from ml.explainability import GradCAMPlusPlus
from ml.losses import ClassBalancedFocalLoss
from ml.models import build_model
from ml.uncertainty import (
    TemperatureScaler,
    compute_brier_score,
    compute_ece,
    mc_dropout_predict,
    selective_prediction_curve,
    triage_decision,
)
from ml.utils import CLASSES, get_device, seed_everything


@pytest.fixture(scope="module")
def device() -> torch.device:
    seed_everything(42)
    return get_device(prefer_mps=True)


def test_encode_metadata_full_and_missing() -> None:
    vec_full = encode_metadata(age=55, sex="male", localization="back")
    assert vec_full.shape == (META_DIM,)
    assert vec_full.dtype == np.float32
    assert vec_full[1] == 0.0  # missing_age flag is 0

    vec_missing = encode_metadata(age=None, sex=None, localization=None)
    assert vec_missing.shape == (META_DIM,)
    assert vec_missing[0] == 0.0
    assert vec_missing[1] == 1.0  # missing_age flag is 1

    vec_nan = encode_metadata(age=float("nan"), sex="unknown", localization="nonexistent_site")
    assert vec_nan.shape == (META_DIM,)
    assert vec_nan[1] == 1.0


@pytest.mark.parametrize("model_name", ["custom_cnn", "densenet121", "swin_tiny", "derm_triage_net"])
def test_model_forward_pass_and_loss(model_name: str, device: torch.device) -> None:
    model = build_model(model_name, num_classes=len(CLASSES), pretrained=False).to(device)
    images = torch.randn(2, 3, 224, 224, device=device, dtype=torch.float32)
    meta = torch.zeros(2, META_DIM, device=device, dtype=torch.float32)
    targets = torch.tensor([0, 4], device=device, dtype=torch.long)

    logits = model(images, meta)
    assert logits.shape == (2, len(CLASSES))
    assert torch.isfinite(logits).all()

    criterion = ClassBalancedFocalLoss(class_counts=[300, 500, 1000, 100, 1100, 6700, 140]).to(device)
    loss = criterion(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()

    # Check at least one parameter has finite gradient
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_mc_dropout_and_calibration(device: torch.device) -> None:
    model = build_model("custom_cnn", num_classes=len(CLASSES), pretrained=False).to(device)
    images = torch.randn(3, 3, 224, 224, device=device, dtype=torch.float32)
    meta = torch.zeros(3, META_DIM, device=device, dtype=torch.float32)

    out = mc_dropout_predict(model, images, meta, n_samples=5, temperature=1.2)
    probs = out["probs"].cpu().numpy()
    entropy = out["entropy"].cpu().numpy()
    mi = out["mutual_info"].cpu().numpy()

    assert probs.shape == (3, len(CLASSES))
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-4)
    assert np.all(entropy >= 0.0)
    assert np.all(mi >= 0.0)

    # Temperature scaling fit on synthetic logits
    val_logits = torch.randn(40, len(CLASSES)) * 2.5
    val_labels = torch.randint(0, len(CLASSES), (40,))
    nll_before = torch.nn.CrossEntropyLoss()(val_logits, val_labels).item()
    scaler = TemperatureScaler()
    temp = scaler.fit(val_logits, val_labels)
    nll_after = torch.nn.CrossEntropyLoss()(scaler(val_logits), val_labels).item()
    assert 0.05 <= temp <= 20.0
    assert nll_after <= nll_before + 1e-4

    # ECE, Brier, selective curve, and triage decision
    probs_np = torch.softmax(scaler(val_logits), dim=-1).detach().numpy()
    labels_np = val_labels.numpy()
    ece = compute_ece(probs_np, labels_np)
    brier = compute_brier_score(probs_np, labels_np)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 2.0

    uncertainties = np.random.rand(40)
    curve = selective_prediction_curve(probs_np, uncertainties, labels_np)
    assert len(curve) == 6
    assert all(0.0 <= c["accuracy"] <= 1.0 for c in curve)

    decision = triage_decision(probs_np[0], float(entropy[0]))
    assert decision["triage_action"] in {"REFER_TO_SPECIALIST", "HIGH_RISK_PRIORITY", "AUTO_TRIAGE_LOW_RISK"}


@pytest.mark.parametrize("model_name", ["custom_cnn", "derm_triage_net"])
def test_gradcam_plus_plus(model_name: str, device: torch.device) -> None:
    model = build_model(model_name, num_classes=len(CLASSES), pretrained=False).to(device)
    cam = GradCAMPlusPlus(model, model.get_gradcam_target_layer())
    image = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float32)
    meta = torch.zeros(1, META_DIM, device=device, dtype=torch.float32)

    heatmap, target_cls = cam.generate(image, meta)
    cam.remove_hooks()

    assert 0 <= target_cls < len(CLASSES)
    assert heatmap.shape == (224, 224)
    assert np.isfinite(heatmap).all()
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0 + 1e-6
