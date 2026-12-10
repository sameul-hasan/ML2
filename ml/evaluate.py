"""Comprehensive evaluation CLI with bootstrap CIs, calibration, selective triage, and slice analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.dataset import HAM10000Dataset, get_transforms
from ml.models import build_model
from ml.uncertainty import (
    compute_brier_score,
    compute_ece,
    mc_dropout_predict,
    selective_prediction_curve,
)
from ml.utils import CLASSES, HIGH_RISK_CLASSES, get_device, load_config, seed_everything


def _bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds = np.argmax(probs, axis=-1)
    hr_indices = [i for i, c in enumerate(CLASSES) if c in HIGH_RISK_CLASSES]

    accs, baccs, mf1s, hr_sens = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = preds[idx]
        accs.append(accuracy_score(yt, yp))
        baccs.append(balanced_accuracy_score(yt, yp))
        mf1s.append(f1_score(yt, yp, average="macro", zero_division=0))
        hr_mask = np.isin(yt, hr_indices)
        if np.any(hr_mask):
            hr_sens.append(float(np.mean(np.isin(yp[hr_mask], hr_indices))))

    def _ci(arr: list[float]) -> list[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "accuracy_ci95": _ci(accs),
        "balanced_accuracy_ci95": _ci(baccs),
        "macro_f1_ci95": _ci(mf1s),
        "high_risk_sensitivity_ci95": _ci(hr_sens) if hr_sens else [0.0, 0.0],
    }


def _slice_analysis(df: pd.DataFrame, y_true: np.ndarray, preds: np.ndarray) -> dict[str, dict]:
    slices: dict[str, dict] = {"sex": {}, "age_group": {}, "localization": {}}

    # Sex slices
    for sex_val in df["sex"].fillna("unknown").astype(str).str.lower().unique():
        mask = df["sex"].fillna("unknown").astype(str).str.lower().values == sex_val
        if mask.sum() >= 5:
            slices["sex"][sex_val] = {
                "n": int(mask.sum()),
                "accuracy": float(accuracy_score(y_true[mask], preds[mask])),
                "macro_f1": float(f1_score(y_true[mask], preds[mask], average="macro", zero_division=0)),
            }

    # Age buckets
    ages = pd.to_numeric(df["age"], errors="coerce")
    buckets = {
        "<40": (ages < 40).values,
        "40-60": ((ages >= 40) & (ages <= 60)).values,
        "60+": (ages > 60).values,
    }
    for name, mask in buckets.items():
        if mask.sum() >= 5:
            slices["age_group"][name] = {
                "n": int(mask.sum()),
                "accuracy": float(accuracy_score(y_true[mask], preds[mask])),
                "macro_f1": float(f1_score(y_true[mask], preds[mask], average="macro", zero_division=0)),
            }

    # Top localization sites
    top_locs = df["localization"].fillna("unknown").astype(str).str.lower().value_counts().head(6).index
    for loc in top_locs:
        mask = df["localization"].fillna("unknown").astype(str).str.lower().values == loc
        if mask.sum() >= 5:
            slices["localization"][loc] = {
                "n": int(mask.sum()),
                "accuracy": float(accuracy_score(y_true[mask], preds[mask])),
                "macro_f1": float(f1_score(y_true[mask], preds[mask], average="macro", zero_division=0)),
            }

    return slices


def _plot_confusion_matrix(y_true: np.ndarray, preds: np.ndarray, out_path: Path) -> None:
    cm = confusion_matrix(y_true, preds, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Normalized Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_reliability_diagram(probs: np.ndarray, labels: np.ndarray, out_path: Path, n_bins: int = 10) -> None:
    confs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accs = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs, bin_confs = [], []
    for i in range(n_bins):
        mask = (confs >= bins[i]) & (confs <= bins[i + 1]) if i == 0 else (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            bin_accs.append(np.mean(accs[mask]))
            bin_confs.append(np.mean(confs[mask]))

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.plot(bin_confs, bin_accs, "o-", label="Model")
    plt.xlabel("Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _plot_selective_curve(curve: list[dict[str, float]], out_path: Path) -> None:
    covs = [c["coverage"] * 100 for c in curve]
    accs = [c["accuracy"] * 100 for c in curve]
    hrs = [c["high_risk_sensitivity"] * 100 for c in curve]

    plt.figure(figsize=(7, 5))
    plt.plot(covs, accs, "o-", label="Overall Accuracy (%)")
    plt.plot(covs, hrs, "s--", label="High-Risk Sensitivity (%)")
    plt.gca().invert_xaxis()
    plt.xlabel("Auto-Diagnosed Coverage (%) — Lower means more cases referred")
    plt.ylabel("Score (%)")
    plt.title("Selective Triage Performance vs. Referral Coverage")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained DermTriage checkpoint on the test split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model",
        required=True,
        choices=["custom_cnn", "densenet121", "swin_tiny", "convnext_tiny", "derm_triage_net"],
    )
    parser.add_argument("--splits-csv", type=Path, default=Path("data/splits/splits.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    device = get_device(prefer_mps=True)
    mc_samples = args.mc_samples or int(cfg["mc_dropout_samples"])

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    temperature = float(ckpt.get("temperature", 1.0))

    model = build_model(
        model_name=args.model,
        num_classes=len(CLASSES),
        pretrained=False,
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    df = pd.read_csv(args.splits_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_ds = HAM10000Dataset(test_df, transform=get_transforms(image_size=int(cfg["image_size"]), is_train=False))
    test_loader = DataLoader(test_ds, batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=int(cfg["num_workers"]))

    all_probs, all_entropies, all_mi, all_labels = [], [], [], []
    for batch in tqdm(test_loader, desc="MC Dropout Eval"):
        images = batch["image"].to(device, dtype=torch.float32)
        meta = batch["meta"].to(device, dtype=torch.float32)
        out = mc_dropout_predict(model, images, meta, n_samples=mc_samples, temperature=temperature)
        all_probs.append(out["probs"].cpu().numpy())
        all_entropies.append(out["entropy"].cpu().numpy())
        all_mi.append(out["mutual_info"].cpu().numpy())
        all_labels.append(batch["label"].numpy())

    probs = np.concatenate(all_probs, axis=0)
    entropies = np.concatenate(all_entropies, axis=0)
    mutual_info = np.concatenate(all_mi, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    preds = np.argmax(probs, axis=-1)

    hr_indices = [i for i, c in enumerate(CLASSES) if c in HIGH_RISK_CLASSES]
    hr_mask = np.isin(y_true, hr_indices)
    hr_sens = float(np.mean(np.isin(preds[hr_mask], hr_indices))) if np.any(hr_mask) else 0.0

    try:
        macro_auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auroc = 0.0

    selective_curve = selective_prediction_curve(probs, entropies, y_true)
    ci95 = _bootstrap_ci(y_true, probs, n_boot=1000, seed=int(cfg["seed"]))
    slices = _slice_analysis(test_df, y_true, preds)

    summary = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "temperature": temperature,
        "mc_samples": mc_samples,
        "n_test": int(len(y_true)),
        "metrics": {
            "accuracy": float(accuracy_score(y_true, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
            "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
            "macro_auroc": macro_auroc,
            "high_risk_sensitivity": hr_sens,
            "ece": compute_ece(probs, y_true),
            "brier_score": compute_brier_score(probs, y_true),
            "mean_entropy": float(np.mean(entropies)),
            "mean_epistemic_mi": float(np.mean(mutual_info)),
        },
        "bootstrap_ci95": ci95,
        "selective_referral_curve": selective_curve,
        "slice_analysis": slices,
    }

    run_name = args.checkpoint.stem.replace("_best", "")
    out_dir = args.output_dir or Path("artifacts/eval") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _plot_confusion_matrix(y_true, preds, out_dir / "confusion_matrix.png")
    _plot_reliability_diagram(probs, y_true, out_dir / "reliability_diagram.png")
    _plot_selective_curve(selective_curve, out_dir / "selective_referral_curve.png")

    print(f"\nEvaluation saved to {out_dir}")
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
