"""Training CLI for DermTriage models on HAM10000."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.dataset import HAM10000Dataset, get_transforms
from ml.losses import build_loss
from ml.models import build_model
from ml.uncertainty import TemperatureScaler
from ml.utils import CLASSES, CLASS_TO_IDX, get_device, load_config, normalize_dx, seed_everything


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, dict[str, float], torch.Tensor, torch.Tensor]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.set_grad_enabled(is_train):
        for batch in tqdm(loader, leave=False, desc="Train" if is_train else "Val"):
            images = batch["image"].to(device, dtype=torch.float32)
            meta = batch["meta"].to(device, dtype=torch.float32)
            labels = batch["label"].to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images, meta)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

    logits_cat = torch.cat(all_logits, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)
    preds = logits_cat.argmax(dim=-1).numpy()
    metrics = _compute_metrics(labels_cat.numpy(), preds)
    avg_loss = total_loss / max(len(labels_cat), 1)
    return avg_loss, metrics, logits_cat, labels_cat


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DermTriage model on HAM10000.")
    parser.add_argument(
        "--model",
        required=True,
        choices=["custom_cnn", "densenet121", "swin_tiny", "convnext_tiny", "derm_triage_net"],
    )
    parser.add_argument("--loss", default="cb_focal", choices=["ce", "weighted_ce", "cb_focal"])
    parser.add_argument("--splits-csv", type=Path, default=Path("data/splits/splits.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--fast-dev-run", action="store_true", help="Run 1 epoch on small subset for quick check.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    device = get_device(prefer_mps=True)
    print(f"Using device: {device}")

    epochs = 1 if args.fast_dev_run else (args.epochs or int(cfg["epochs"]))
    batch_size = args.batch_size or int(cfg["batch_size"])
    image_size = int(cfg["image_size"])
    num_workers = int(cfg["num_workers"])
    weight_decay = float(cfg["weight_decay"])
    dropout = float(cfg["dropout"])

    df = pd.read_csv(args.splits_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if args.fast_dev_run:
        train_df = train_df.head(min(len(train_df), 64))
        val_df = val_df.head(min(len(val_df), 32))

    train_ds = HAM10000Dataset(train_df, transform=get_transforms(image_size=image_size, is_train=True))
    val_ds = HAM10000Dataset(val_df, transform=get_transforms(image_size=image_size, is_train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Class counts for Class-Balanced Focal Loss
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    for dx in train_df["dx"]:
        counts[CLASS_TO_IDX[normalize_dx(str(dx))]] += 1

    model = build_model(
        model_name=args.model,
        num_classes=len(CLASSES),
        pretrained=not args.no_pretrained,
        dropout=dropout,
    ).to(device)

    criterion = build_loss(args.loss, class_counts=counts, device=device)

    if args.lr is not None:
        lr = args.lr
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif args.model == "custom_cnn":
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=weight_decay)
    else:
        backbone_params = [p for n, p in model.named_parameters() if "backbone" in n]
        head_params = [p for n, p in model.named_parameters() if "backbone" not in n]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": float(cfg["backbone_lr"])},
                {"params": head_params, "lr": float(cfg["head_lr"])},
            ],
            weight_decay=weight_decay,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.model}_{args.loss}"
    best_ckpt_path = args.output_dir / f"{run_name}_best.pt"
    history_path = args.output_dir / f"{run_name}_history.json"

    best_macro_f1 = -1.0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_m, _, _ = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_m, val_logits, val_labels = _run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_m["accuracy"],
            "train_macro_f1": train_m["macro_f1"],
            "val_loss": val_loss,
            "val_acc": val_m["accuracy"],
            "val_balanced_acc": val_m["balanced_accuracy"],
            "val_macro_f1": val_m["macro_f1"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"val_acc={val_m['accuracy']:.4f} val_bacc={val_m['balanced_accuracy']:.4f} "
            f"val_macro_f1={val_m['macro_f1']:.4f}"
        )

        if val_m["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_m["macro_f1"]
            scaler = TemperatureScaler()
            fitted_temp = scaler.fit(val_logits, val_labels)
            torch.save(
                {
                    "model_name": args.model,
                    "loss_name": args.loss,
                    "epoch": epoch,
                    "val_macro_f1": best_macro_f1,
                    "temperature": fitted_temp,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            print(f"  -> Saved new best checkpoint ({best_ckpt_path}, temp={fitted_temp:.3f})")

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete. Best val Macro-F1: {best_macro_f1:.4f}")


if __name__ == "__main__":
    main()
