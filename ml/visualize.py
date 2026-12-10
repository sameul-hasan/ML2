"""Visualization suite: training curves, Grad-CAM++ sample grids, model comparisons, and LaTeX tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ml.explainability import GradCAMPlusPlus, overlay_heatmap
from ml.uncertainty import mc_dropout_predict, triage_decision
from ml.utils import CLASSES


def plot_training_curves(history_json_path: Path, out_path: Path) -> None:
    """Plot 3-panel training/validation curves (Loss, Accuracy/BalAcc, Macro-F1)."""
    with open(history_json_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    if not history:
        raise ValueError(f"Empty training history in {history_json_path}")

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    val_acc = [row["val_acc"] * 100 for row in history]
    val_bacc = [row["val_balanced_acc"] * 100 for row in history]
    train_f1 = [row["train_macro_f1"] * 100 for row in history]
    val_f1 = [row["val_macro_f1"] * 100 for row in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs, train_loss, "o-", label="Train Loss")
    axes[0].plot(epochs, val_loss, "s--", label="Val Loss")
    axes[0].set_title("Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, val_acc, "o-", label="Val Accuracy (%)")
    axes[1].plot(epochs, val_bacc, "s--", label="Val Balanced Acc (%)")
    axes[1].set_title("Validation Accuracy Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, train_f1, "o-", label="Train Macro-F1 (%)")
    axes[2].plot(epochs, val_f1, "s--", label="Val Macro-F1 (%)")
    axes[2].set_title("Macro-F1 vs. Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1 (%)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def _tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    """Undo ImageNet normalization and convert (3, H, W) tensor to PIL RGB image."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = np.clip((arr * std) + mean, 0.0, 1.0)
    return Image.fromarray(np.uint8(arr * 255))


def plot_sample_predictions_grid(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    out_path: Path,
    temperature: float = 1.0,
    mc_samples: int = 8,
    n_samples: int = 8,
) -> None:
    """Plot a 2-row grid of sample predictions (Original top, Grad-CAM++ overlay bottom).

    Selects a mix of correct, misclassified, and highest-entropy samples when available.
    """
    n_total = len(dataset)
    if n_total == 0:
        raise ValueError("Cannot plot sample predictions from an empty dataset.")

    n_pick = min(n_samples, n_total)
    scan_limit = min(n_total, max(n_pick * 3, 24))

    records: list[dict] = []
    for idx in range(scan_limit):
        item = dataset[idx]
        img_t = item["image"].unsqueeze(0).to(device, dtype=torch.float32)
        meta_t = item["meta"].unsqueeze(0).to(device, dtype=torch.float32)
        true_idx = int(item["label"].item())

        mc_out = mc_dropout_predict(model, img_t, meta_t, n_samples=mc_samples, temperature=temperature)
        probs = mc_out["probs"][0].cpu().numpy()
        entropy = float(mc_out["entropy"][0].item())
        pred_idx = int(np.argmax(probs))
        records.append(
            {
                "idx": idx,
                "true_idx": true_idx,
                "pred_idx": pred_idx,
                "probs": probs,
                "entropy": entropy,
                "correct": pred_idx == true_idx,
            }
        )

    correct_recs = [r for r in records if r["correct"]]
    wrong_recs = [r for r in records if not r["correct"]]
    uncertain_recs = sorted(records, key=lambda r: r["entropy"], reverse=True)

    chosen: list[dict] = []
    seen: set[int] = set()
    for pool in (
        wrong_recs[: max(1, n_pick // 3)],
        uncertain_recs[: max(1, n_pick // 3)],
        correct_recs,
        records,
    ):
        for r in pool:
            if r["idx"] not in seen and len(chosen) < n_pick:
                chosen.append(r)
                seen.add(r["idx"])

    cam_engine = GradCAMPlusPlus(model, model.get_gradcam_target_layer())
    fig, axes = plt.subplots(2, len(chosen), figsize=(2.7 * len(chosen), 6.0))
    if len(chosen) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    try:
        for col, rec in enumerate(chosen):
            item = dataset[rec["idx"]]
            img_t = item["image"].unsqueeze(0).to(device, dtype=torch.float32)
            meta_t = item["meta"].unsqueeze(0).to(device, dtype=torch.float32)
            cam_2d, _ = cam_engine.generate(img_t, meta_t, target_class=rec["pred_idx"])

            orig_pil = _tensor_to_pil(item["image"])
            overlay_pil = overlay_heatmap(orig_pil, cam_2d, alpha=0.45)

            decision = triage_decision(rec["probs"], rec["entropy"])
            true_lbl = CLASSES[rec["true_idx"]].upper()
            pred_lbl = CLASSES[rec["pred_idx"]].upper()
            conf_pct = float(decision["confidence"]) * 100.0

            axes[0, col].imshow(orig_pil)
            axes[0, col].set_title(f"True: {true_lbl} | Pred: {pred_lbl}", fontsize=9)
            axes[0, col].axis("off")

            axes[1, col].imshow(overlay_pil)
            axes[1, col].set_title(
                f"Conf: {conf_pct:.1f}% | H={rec['entropy']:.2f}\n{decision['triage_action']}",
                fontsize=8,
            )
            axes[1, col].axis("off")
    finally:
        cam_engine.remove_hooks()

    plt.suptitle("Sample Predictions & Grad-CAM++ Localization", fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def generate_model_comparison(eval_dir: Path, out_dir: Path) -> None:
    """Generate multi-model comparison bar chart and IEEE LaTeX results table."""
    metrics_files = sorted(eval_dir.glob("*/metrics.json"))
    if not metrics_files:
        raise FileNotFoundError(f"No metrics.json files found under {eval_dir}")

    runs: list[dict] = []
    for path in metrics_files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            data["_run_name"] = path.parent.name
            runs.append(data)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Grouped comparison bar chart
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced Acc"),
        ("macro_f1", "Macro-F1"),
        ("macro_auroc", "Macro-AUROC"),
        ("high_risk_sensitivity", "High-Risk Sens."),
    ]
    labels = [r["_run_name"] for r in runs]
    x = np.arange(len(labels))
    width = 0.15

    plt.figure(figsize=(max(9, 2.2 * len(runs)), 5.2))
    for i, (k, title) in enumerate(metric_keys):
        vals = [r["metrics"].get(k, 0.0) * 100.0 for r in runs]
        plt.bar(x + (i - 2) * width, vals, width=width, label=title)

    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel("Score (%)")
    plt.ylim(0, 105)
    plt.title("Multi-Architecture Evaluation Comparison on HAM10000")
    plt.legend(loc="lower right", ncol=2, fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=200)
    plt.close()

    # 2. IEEE booktabs LaTeX table
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Test-Set Performance Comparison on Lesion-Grouped HAM10000 Split}",
        r"\label{tab:auto_results}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Run & Acc (\%) & Bal. Acc (\%) & Macro-F1 (95\% CI) & AUROC & HR Sens. (\%) & ECE $\downarrow$ \\",
        r"\midrule",
    ]
    for r in runs:
        m = r["metrics"]
        ci = r.get("bootstrap_ci95", {}).get("macro_f1_ci95", [0.0, 0.0])
        name_tex = r["_run_name"].replace("_", r"\_")
        lines.append(
            f"{name_tex} & {m['accuracy']*100:.2f} & {m['balanced_accuracy']*100:.2f} & "
            f"{m['macro_f1']*100:.2f} [{ci[0]*100:.1f}, {ci[1]*100:.1f}] & "
            f"{m['macro_auroc']:.3f} & {m['high_risk_sensitivity']*100:.2f} & {m['ece']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    with open(out_dir / "results_table.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate training curves, model comparison plots, and LaTeX table.")
    parser.add_argument("--eval-dir", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/comparison"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for hist_path in sorted(args.ckpt_dir.glob("*_history.json")):
        run_name = hist_path.stem.replace("_history", "")
        plot_training_curves(hist_path, args.out_dir / f"{run_name}_training_curves.png")
        print(f"Saved training curves for {run_name}")

    if args.eval_dir.exists() and any(args.eval_dir.glob("*/metrics.json")):
        generate_model_comparison(args.eval_dir, args.out_dir)
        print(f"Saved model comparison & LaTeX table to {args.out_dir}")


if __name__ == "__main__":
    main()
