"""Pydantic v2 response schemas for DermTriage API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    code: str
    name: str
    risk: str
    note: str
    probability: float = Field(ge=0.0, le=1.0)


class ModelStatus(BaseModel):
    name: str
    display_name: str
    architecture: str
    has_checkpoint: bool
    checkpoint_path: str | None = None


class TriageResponse(BaseModel):
    model_used: str
    is_demo_weights: bool
    temperature: float
    predicted_class: str
    predicted_name: str
    risk_tier: str
    confidence: float = Field(ge=0.0, le=1.0)
    entropy: float = Field(ge=0.0)
    epistemic_uncertainty: float = Field(ge=0.0)
    triage_action: str
    triage_reason: str
    probabilities: list[ClassProbability]
    gradcam_overlay_base64: str
    original_image_base64: str
    inference_ms: float
    disclaimer: str
