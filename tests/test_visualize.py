"""Tests for ml.visualize (training curves, sample predictions grid, and model comparison)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ml.dataset import META_DIM
from ml.models import build_model
from ml.utils import CLASSES
from ml.visualize import (
    generate_model_comparison,
    plot_sample_predictions_grid,
    plot_training_curves,
)


class _SyntheticDataset(Dataset):
    def __init__(self, n: int = 6) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        return {
            "image": torch.randn(3, 224, 224, dtype=torch.float32),
            "meta": torch.zeros(META_DIM, dtype=torch.float32),
            "label": torch.tensor(idx % len(CLASSES), dtype=torch.long),
        }


def test_plot_training_curves_and_comparison(tmp_path: Path) -> None:
    hist_path = tmp_path / "custom_cnn_cb_focal_history.json"
    history = [
        {
            "epoch": 1,
            "train_loss": 1.8,
            "val_loss": 1.6,
            "val_acc": 0.55,
            "val_balanced_acc": 0.42,
            "train_macro_f1": 0.35,
            "val_macro_f1": 0.40,
        },
        {
            "epoch": 2,
            "train_loss": 1.3,
            "val_loss": 1.2,
            "val_acc": 0.65,
            "val_balanced_acc": 0.54,
            "train_macro_f1": 0.48,
            "val_macro_f1": 0.52,
        },
    ]
    hist_path.write_text(json.dumps(history), encoding="utf-8")

    curves_out = tmp_path / "curves.png"
    plot_training_curves(hist_path, curves_out)
    assert curves_out.exists() and curves_out.stat().st_size > 0

    eval_dir = tmp_path / "eval"
    for run_name in ("custom_cnn_cb_focal", "derm_triage_net_cb_focal"):
        run_dir = eval_dir / run_name
        run_dir.mkdir(parents=True)
        (run_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "model": run_name,
                    "metrics": {
                        "accuracy": 0.78,
                        "balanced_accuracy": 0.71,
                        "macro_f1": 0.69,
                        "macro_auroc": 0.91,
                        "high_risk_sensitivity": 0.80,
                        "ece": 0.04,
                    },
                    "bootstrap_ci95": {"macro_f1_ci95": [0.65, 0.73]},
                }
            ),
            encoding="utf-8",
        )

    comp_out = tmp_path / "comparison"
    generate_model_comparison(eval_dir, comp_out)
    assert (comp_out / "model_comparison.png").exists()
    assert (comp_out / "results_table.tex").exists()
    tex = (comp_out / "results_table.tex").read_text(encoding="utf-8")
    assert r"\begin{table}" in tex and "derm\\_triage\\_net\\_cb\\_focal" in tex


def test_plot_sample_predictions_grid(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = build_model("custom_cnn", num_classes=len(CLASSES), pretrained=False).to(device)
    ds = _SyntheticDataset(n=6)
    out_png = tmp_path / "sample_grid.png"
    plot_sample_predictions_grid(model, ds, device, out_png, mc_samples=3, n_samples=4)
    assert out_png.exists() and out_png.stat().st_size > 0
