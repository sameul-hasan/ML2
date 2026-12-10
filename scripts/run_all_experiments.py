#!/usr/bin/env python3
"""Unified experiment runner: trains, evaluates, and compares all benchmark & proposed models.

Usage:
    .venv/bin/python scripts/run_all_experiments.py --epochs 20
    .venv/bin/python scripts/run_all_experiments.py --quick
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_EXPERIMENTS: list[tuple[str, str]] = [
    ("custom_cnn", "ce"),
    ("custom_cnn", "cb_focal"),
    ("densenet121", "cb_focal"),
    ("swin_tiny", "cb_focal"),
    ("derm_triage_net", "cb_focal"),
]


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full DermTriage training, evaluation, and comparison.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--quick", action="store_true", help="Run 1-epoch fast-dev-run across all models.")
    parser.add_argument("--splits-csv", type=Path, default=Path("data/splits/splits.csv"))
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model names to run.")
    args = parser.parse_args()

    if not args.splits_csv.exists():
        raise FileNotFoundError(
            f"{args.splits_csv} not found. Run `.venv/bin/python scripts/download_data.py --source hf` first."
        )

    exps = DEFAULT_EXPERIMENTS
    if args.models:
        allowed = set(args.models)
        exps = [(m, l) for (m, l) in DEFAULT_EXPERIMENTS if m in allowed]

    py = sys.executable
    for model_name, loss_name in exps:
        train_cmd = [
            py, "-m", "ml.train",
            "--model", model_name,
            "--loss", loss_name,
            "--splits-csv", str(args.splits_csv),
            "--epochs", str(1 if args.quick else args.epochs),
        ]
        if args.quick:
            train_cmd.append("--fast-dev-run")
        _run(train_cmd)

        ckpt_path = Path("artifacts/checkpoints") / f"{model_name}_{loss_name}_best.pt"
        eval_cmd = [
            py, "-m", "ml.evaluate",
            "--model", model_name,
            "--checkpoint", str(ckpt_path),
            "--splits-csv", str(args.splits_csv),
            "--mc-samples", "5" if args.quick else "20",
        ]
        _run(eval_cmd)

    _run([py, "-m", "ml.visualize"])
    print("\nAll experiments, evaluations, and visualizations complete!")


if __name__ == "__main__":
    main()
