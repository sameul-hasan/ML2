"""Shared utilities, constants, reproducibility, and device helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

CLASSES: list[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DX_ALIASES: dict[str, str] = {
    "akiec": "akiec",
    "actinic_keratoses": "akiec",
    "bcc": "bcc",
    "basal_cell_carcinoma": "bcc",
    "bkl": "bkl",
    "benign_keratosis-like_lesions": "bkl",
    "df": "df",
    "dermatofibroma": "df",
    "mel": "mel",
    "melanoma": "mel",
    "nv": "nv",
    "melanocytic_nevi": "nv",
    "vasc": "vasc",
    "vascular_lesions": "vasc",
}
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(CLASSES)}


def normalize_dx(dx: str) -> str:
    key = str(dx).strip().lower()
    return DX_ALIASES.get(key, key)

CLASS_INFO: dict[str, dict[str, str]] = {
    "akiec": {
        "name": "Actinic keratoses and intraepithelial carcinoma",
        "risk": "high_risk",
        "note": "Pre-malignant or early in-situ squamous cell carcinoma; requires dermatological evaluation.",
    },
    "bcc": {
        "name": "Basal cell carcinoma",
        "risk": "high_risk",
        "note": "Common malignant skin neoplasm; early excision prevents local tissue destruction.",
    },
    "bkl": {
        "name": "Benign keratosis-like lesions",
        "risk": "low_risk",
        "note": "Benign seborrheic keratosis, solar lentigo, or lichen-planus-like keratosis.",
    },
    "df": {
        "name": "Dermatofibroma",
        "risk": "low_risk",
        "note": "Benign fibrous skin nodule; typically stable without intervention.",
    },
    "mel": {
        "name": "Melanoma",
        "risk": "high_risk",
        "note": "Aggressive malignant melanocytic tumor; urgent specialist referral recommended.",
    },
    "nv": {
        "name": "Melanocytic nevi",
        "risk": "low_risk",
        "note": "Benign mole; routine monitoring for ABCDE changes.",
    },
    "vasc": {
        "name": "Vascular lesions",
        "risk": "low_risk",
        "note": "Benign angiomas, angiokeratomas, or pyogenic granulomas.",
    },
}

HIGH_RISK_CLASSES: set[str] = {k for k, v in CLASS_INFO.items() if v["risk"] == "high_risk"}


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_mps: bool = True) -> torch.device:
    """Select Apple Silicon MPS, CUDA, or CPU."""
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML configuration dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
