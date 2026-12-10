"""HAM10000 dataset, metadata encoding, and Albumentations transforms."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from ml.utils import CLASS_TO_IDX, normalize_dx

LOCALIZATIONS: list[str] = [
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "upper extremity",
    "unknown",
]

SEX_VALUES: list[str] = ["male", "female", "unknown"]

# 2 (age_scaled + missing_age_flag) + len(SEX_VALUES) + len(LOCALIZATIONS) = 20
META_DIM: int = 2 + len(SEX_VALUES) + len(LOCALIZATIONS)

AGE_MEAN: float = 51.8
AGE_STD: float = 17.0


def encode_metadata(
    age: float | int | str | None = None,
    sex: str | None = None,
    localization: str | None = None,
) -> np.ndarray:
    """Encode clinical metadata into a fixed-length float32 vector.

    Handles None/NaN gracefully so inference works even when metadata is omitted.
    """
    vec = np.zeros(META_DIM, dtype=np.float32)

    # Age (standardized) + missing indicator
    age_val: float | None = None
    if age is not None and not (isinstance(age, float) and math.isnan(age)):
        try:
            parsed = float(age)
            if not math.isnan(parsed):
                age_val = parsed
        except (TypeError, ValueError):
            age_val = None

    if age_val is None:
        vec[0] = 0.0
        vec[1] = 1.0  # missing_age = True
    else:
        vec[0] = np.float32((age_val - AGE_MEAN) / AGE_STD)
        vec[1] = 0.0

    # Sex one-hot
    sex_clean = str(sex).strip().lower() if sex is not None else "unknown"
    if sex_clean not in SEX_VALUES:
        sex_clean = "unknown"
    sex_offset = 2
    vec[sex_offset + SEX_VALUES.index(sex_clean)] = 1.0

    # Anatomical localization one-hot
    loc_clean = str(localization).strip().lower() if localization is not None else "unknown"
    if loc_clean not in LOCALIZATIONS:
        loc_clean = "unknown"
    loc_offset = 2 + len(SEX_VALUES)
    vec[loc_offset + LOCALIZATIONS.index(loc_clean)] = 1.0

    return vec


def get_transforms(image_size: int = 224, is_train: bool = True) -> A.Compose:
    """Return Albumentations image preprocessing & augmentation pipeline."""
    if is_train:
        return A.Compose(
            [
                A.RandomResizedCrop(size=(image_size, image_size), scale=(0.8, 1.0), p=1.0),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.95, 1.05),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-20, 20),
                    p=0.5,
                ),
                A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


class HAM10000Dataset(Dataset):
    """PyTorch Dataset for HAM10000 dermatoscopic images and clinical metadata."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: A.Compose | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = Path(row["image_path"])
        image = np.array(Image.open(img_path).convert("RGB"))

        if self.transform is not None:
            augmented = self.transform(image=image)
            image_tensor = augmented["image"]
        else:
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        meta_vec = encode_metadata(
            age=row.get("age", None),
            sex=row.get("sex", None),
            localization=row.get("localization", None),
        )
        label = CLASS_TO_IDX[normalize_dx(str(row["dx"]))]

        return {
            "image": image_tensor,
            "meta": torch.from_numpy(meta_vec),
            "label": torch.tensor(label, dtype=torch.long),
            "image_id": str(row["image_id"]),
            "lesion_id": str(row["lesion_id"]),
        }
