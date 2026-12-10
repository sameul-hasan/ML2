#!/usr/bin/env python3
"""Download HAM10000 (or load local Kaggle files) and create leakage-free lesion-grouped splits.

Usage:
    .venv/bin/python scripts/download_data.py --source hf
    .venv/bin/python scripts/download_data.py --source local
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm


RAW_DIR = Path("data/raw")
SPLITS_DIR = Path("data/splits")


def _find_local_image(image_id: str, search_dirs: list[Path]) -> Path | None:
    for d in search_dirs:
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = d / f"{image_id}{ext}"
            if candidate.exists():
                return candidate
    return None


def prepare_local(raw_dir: Path) -> pd.DataFrame:
    meta_path = raw_dir / "HAM10000_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Expected {meta_path}. Place Kaggle HAM10000_metadata.csv and image folders in {raw_dir}."
        )

    df = pd.read_csv(meta_path)
    search_dirs = [
        raw_dir / "images",
        raw_dir / "HAM10000_images_part_1",
        raw_dir / "HAM10000_images_part_2",
        raw_dir,
    ]
    existing_dirs = [d for d in search_dirs if d.exists()]

    image_paths: list[str] = []
    for image_id in df["image_id"]:
        found = _find_local_image(str(image_id), existing_dirs)
        if found is None:
            raise FileNotFoundError(f"Could not locate image file for image_id={image_id} in {existing_dirs}")
        image_paths.append(str(found.resolve()))

    df["image_path"] = image_paths
    return df


def prepare_hf(raw_dir: Path) -> pd.DataFrame:
    from datasets import concatenate_datasets, load_dataset

    images_dir = raw_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    dataset_candidates = ["marmal88/skin_cancer", "kyleliang919/ham10000"]
    ds_dict = None
    last_err: Exception | None = None
    for repo_id in dataset_candidates:
        try:
            print(f"Attempting to load Hugging Face dataset: {repo_id}")
            ds_dict = load_dataset(repo_id)
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"Failed to load {repo_id}: {exc}")

    if ds_dict is None:
        raise RuntimeError(f"Could not download HAM10000 from Hugging Face: {last_err}")

    if hasattr(ds_dict, "keys"):
        all_splits = [ds_dict[k] for k in ds_dict.keys()]
        full_ds = concatenate_datasets(all_splits) if len(all_splits) > 1 else all_splits[0]
    else:
        full_ds = ds_dict

    records: list[dict] = []
    for idx, row in enumerate(tqdm(full_ds, desc="Saving HAM10000 images")):
        image_id = str(row.get("image_id") or f"ISIC_{idx:07d}")
        lesion_id = str(row.get("lesion_id") or f"HAM_{idx:07d}")
        dx_raw = str(row.get("dx") or row.get("label") or "").lower().strip()
        dx_map = {
            "actinic_keratoses": "akiec",
            "basal_cell_carcinoma": "bcc",
            "benign_keratosis-like_lesions": "bkl",
            "dermatofibroma": "df",
            "melanoma": "mel",
            "melanocytic_nevi": "nv",
            "vascular_lesions": "vasc",
        }
        dx = dx_map.get(dx_raw, dx_raw)
        age = row.get("age", None)
        sex = str(row.get("sex") or "unknown").lower().strip()
        localization = str(row.get("localization") or "unknown").lower().strip()
        dx_type = str(row.get("dx_type") or "unknown").lower().strip()

        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        out_path = images_dir / f"{image_id}.jpg"
        if not out_path.exists():
            img.save(out_path, format="JPEG", quality=95)

        records.append(
            {
                "lesion_id": lesion_id,
                "image_id": image_id,
                "dx": dx,
                "dx_type": dx_type,
                "age": age,
                "sex": sex,
                "localization": localization,
                "image_path": str(out_path.resolve()),
            }
        )

    df = pd.DataFrame(records)
    meta_out = raw_dir / "HAM10000_metadata.csv"
    df.drop(columns=["image_path"]).to_csv(meta_out, index=False)
    print(f"Saved metadata to {meta_out} ({len(df)} rows)")
    return df


def create_lesion_grouped_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create deterministic 70/15/15 train/val/test splits grouped strictly by lesion_id."""
    df = df.copy().reset_index(drop=True)
    if "lesion_id" not in df.columns or "dx" not in df.columns:
        raise ValueError("Metadata DataFrame must contain 'lesion_id' and 'dx' columns.")

    # Step 1: 70% train vs 30% temp (using 10 folds -> 7 folds train, 3 folds temp)
    sgkf_outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(sgkf_outer.split(df, df["dx"], groups=df["lesion_id"]))
    train_idx_parts = [folds[i][1] for i in range(7)]
    temp_idx_parts = [folds[i][1] for i in range(7, 10)]

    train_idx = pd.Index(sorted([i for part in train_idx_parts for i in part]))
    temp_idx = pd.Index(sorted([i for part in temp_idx_parts for i in part]))

    # Step 2: Split 30% temp into 15% val and 15% test (2 folds grouped by lesion_id)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    val_rel_idx, test_rel_idx = next(sgkf_inner.split(temp_df, temp_df["dx"], groups=temp_df["lesion_id"]))

    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    df["split"] = ""
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    # Explicit zero-leakage assertions
    train_lesions = set(df.loc[df["split"] == "train", "lesion_id"])
    val_lesions = set(df.loc[df["split"] == "val", "lesion_id"])
    test_lesions = set(df.loc[df["split"] == "test", "lesion_id"])

    assert train_lesions.isdisjoint(val_lesions), "Lesion leakage detected between train and val!"
    assert train_lesions.isdisjoint(test_lesions), "Lesion leakage detected between train and test!"
    assert val_lesions.isdisjoint(test_lesions), "Lesion leakage detected between val and test!"
    assert (df["split"] != "").all(), "Unassigned rows remain in split column."

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HAM10000 dataset and leakage-free splits.")
    parser.add_argument(
        "--source",
        choices=["auto", "local", "hf"],
        default="auto",
        help="Data source: 'local' Kaggle files, 'hf' Hugging Face, or 'auto' (local if present else hf).",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    if source == "auto":
        source = "local" if (args.raw_dir / "HAM10000_metadata.csv").exists() else "hf"

    df = prepare_local(args.raw_dir) if source == "local" else prepare_hf(args.raw_dir)
    splits_df = create_lesion_grouped_splits(df, seed=args.seed)

    out_csv = args.splits_dir / "splits.csv"
    splits_df.to_csv(out_csv, index=False)

    print(f"\nSaved leakage-free splits to {out_csv}")
    print("\nSplit sizes:")
    print(splits_df["split"].value_counts())
    print("\nClass distribution per split:")
    print(pd.crosstab(splits_df["dx"], splits_df["split"]))


if __name__ == "__main__":
    main()
