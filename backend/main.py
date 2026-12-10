"""FastAPI inference server for DermTriage clinical skin lesion triage."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import ClassProbability, ModelStatus, TriageResponse
from ml.dataset import encode_metadata, get_transforms
from ml.explainability import GradCAMPlusPlus, overlay_heatmap
from ml.models import build_model
from ml.uncertainty import mc_dropout_predict, triage_decision
from ml.utils import CLASSES, CLASS_INFO, get_device, load_config

CFG_PATH = Path("configs/default.yaml")
CKPT_DIR = Path("artifacts/checkpoints")
EVAL_DIR = Path("artifacts/eval")

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "derm_triage_net": {
        "display_name": "DermTriageNet (Proposed)",
        "architecture": "ConvNeXt-Tiny + Metadata Gated Fusion",
    },
    "swin_tiny": {
        "display_name": "Swin-Tiny",
        "architecture": "Hierarchical Vision Transformer",
    },
    "densenet121": {
        "display_name": "DenseNet-121",
        "architecture": "Transfer-Learned Dense CNN",
    },
    "custom_cnn": {
        "display_name": "Custom Residual CNN",
        "architecture": "5-Block Residual CNN (From Scratch)",
    },
}

app = FastAPI(
    title="DermTriage API",
    description="Uncertainty-Aware & Explainable Skin Lesion Triage on HAM10000",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_MODEL_CACHE: dict[str, tuple[torch.nn.Module, float, bool]] = {}
_CFG = load_config(CFG_PATH) if CFG_PATH.exists() else {}
_DEVICE = get_device(prefer_mps=True)
_TRANSFORM = get_transforms(image_size=int(_CFG.get("image_size", 224)), is_train=False)


def _find_checkpoint(model_name: str) -> Path | None:
    for suffix in ("_cb_focal_best.pt", "_best.pt"):
        candidate = CKPT_DIR / f"{model_name}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _get_model(model_name: str) -> tuple[torch.nn.Module, float, bool]:
    if model_name not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model_name={model_name!r}. Valid options: {list(MODEL_REGISTRY.keys())}",
        )

    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    ckpt_path = _find_checkpoint(model_name)
    dropout = float(_CFG.get("dropout", 0.3))
    model = build_model(model_name=model_name, num_classes=len(CLASSES), pretrained=False, dropout=dropout)

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        temperature = float(ckpt.get("temperature", 1.0))
        is_demo_weights = False
    else:
        temperature = 1.0
        is_demo_weights = True

    model.to(_DEVICE)
    model.eval()
    _MODEL_CACHE[model_name] = (model, temperature, is_demo_weights)
    return _MODEL_CACHE[model_name]


def _pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@app.get("/health")
def health() -> dict[str, Any]:
    checkpoints_found = sum(1 for name in MODEL_REGISTRY if _find_checkpoint(name) is not None)
    return {
        "status": "ok",
        "device": str(_DEVICE),
        "checkpoints_found": checkpoints_found,
    }


@app.get("/models", response_model=list[ModelStatus])
def list_models() -> list[ModelStatus]:
    statuses: list[ModelStatus] = []
    for name, info in MODEL_REGISTRY.items():
        ckpt = _find_checkpoint(name)
        statuses.append(
            ModelStatus(
                name=name,
                display_name=info["display_name"],
                architecture=info["architecture"],
                has_checkpoint=ckpt is not None,
                checkpoint_path=str(ckpt) if ckpt is not None else None,
            )
        )
    return statuses


@app.get("/metrics")
def get_metrics() -> list[dict[str, Any]]:
    if not EVAL_DIR.exists():
        return []
    results: list[dict[str, Any]] = []
    for metrics_file in sorted(EVAL_DIR.glob("*/metrics.json")):
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                results.append(json.load(f))
        except Exception:  # noqa: BLE001
            continue
    return results


@app.post("/predict", response_model=TriageResponse)
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("derm_triage_net"),
    age: float | None = Form(None),
    sex: str | None = Form(None),
    localization: str | None = Form(None),
    mc_samples: int = Form(10),
) -> TriageResponse:
    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc

    n_samples = max(3, min(int(mc_samples), 30))
    model, temperature, is_demo_weights = _get_model(model_name)

    t0 = time.perf_counter()
    img_np = np.array(pil_img)
    tensor_img = _TRANSFORM(image=img_np)["image"].unsqueeze(0).to(_DEVICE, dtype=torch.float32)

    meta_vec = encode_metadata(age=age, sex=sex, localization=localization)
    tensor_meta = torch.from_numpy(meta_vec).unsqueeze(0).to(_DEVICE, dtype=torch.float32)

    mc_out = mc_dropout_predict(
        model=model,
        images=tensor_img,
        meta=tensor_meta,
        n_samples=n_samples,
        temperature=temperature,
    )
    probs_np = mc_out["probs"][0].cpu().numpy()
    entropy = float(mc_out["entropy"][0].item())
    epistemic_mi = float(mc_out["mutual_info"][0].item())

    decision = triage_decision(
        probs=probs_np,
        entropy=entropy,
        confidence_threshold=float(_CFG.get("triage_confidence_threshold", 0.70)),
        entropy_threshold=float(_CFG.get("triage_entropy_threshold", 0.75)),
    )

    pred_code = str(decision["predicted_class"])
    pred_idx = CLASSES.index(pred_code)

    # Grad-CAM++ localization overlay
    cam_engine = GradCAMPlusPlus(model, model.get_gradcam_target_layer())
    try:
        cam_2d, _ = cam_engine.generate(tensor_img, tensor_meta, target_class=pred_idx)
    finally:
        cam_engine.remove_hooks()

    resized_orig = pil_img.resize((224, 224))
    overlay_img = overlay_heatmap(resized_orig, cam_2d, alpha=0.45)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prob_items = sorted(
        [
            ClassProbability(
                code=c,
                name=CLASS_INFO[c]["name"],
                risk=CLASS_INFO[c]["risk"],
                note=CLASS_INFO[c]["note"],
                probability=float(probs_np[i]),
            )
            for i, c in enumerate(CLASSES)
        ],
        key=lambda item: item.probability,
        reverse=True,
    )

    return TriageResponse(
        model_used=model_name,
        is_demo_weights=is_demo_weights,
        temperature=temperature,
        predicted_class=pred_code,
        predicted_name=CLASS_INFO[pred_code]["name"],
        risk_tier=CLASS_INFO[pred_code]["risk"],
        confidence=float(decision["confidence"]),
        entropy=entropy,
        epistemic_uncertainty=epistemic_mi,
        triage_action=str(decision["triage_action"]),
        triage_reason=str(decision["reason"]),
        probabilities=prob_items,
        gradcam_overlay_base64=_pil_to_data_uri(overlay_img),
        original_image_base64=_pil_to_data_uri(resized_orig),
        inference_ms=round(elapsed_ms, 2),
        disclaimer=(
            "Research decision-support prototype only. Not FDA/CE cleared for standalone clinical diagnosis. "
            "All suspicious or uncertain lesions must be evaluated by a board-certified dermatologist."
        ),
    )
