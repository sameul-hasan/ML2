"""FastAPI backend API tests using TestClient."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app

client = TestClient(app)


def _make_dummy_png_bytes() -> bytes:
    img = Image.new("RGB", (224, 224), color=(180, 120, 110))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_models_and_metrics() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/models")
    assert r_models.status_code == 200
    names = {m["name"] for m in r_models.json()}
    assert {"derm_triage_net", "swin_tiny", "densenet121", "custom_cnn"} <= names

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert isinstance(r_metrics.json(), list)


def test_predict_with_and_without_metadata() -> None:
    png_bytes = _make_dummy_png_bytes()

    # With clinical metadata
    r1 = client.post(
        "/predict",
        files={"file": ("lesion.png", png_bytes, "image/png")},
        data={
            "model_name": "custom_cnn",
            "age": "54",
            "sex": "female",
            "localization": "back",
            "mc_samples": "4",
        },
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert len(body1["probabilities"]) == 7
    assert abs(sum(p["probability"] for p in body1["probabilities"]) - 1.0) < 1e-3
    assert body1["gradcam_overlay_base64"].startswith("data:image/png;base64,")
    assert body1["original_image_base64"].startswith("data:image/png;base64,")
    assert body1["triage_action"] in {"REFER_TO_SPECIALIST", "HIGH_RISK_PRIORITY", "AUTO_TRIAGE_LOW_RISK"}

    # Without metadata (image-only fallback)
    r2 = client.post(
        "/predict",
        files={"file": ("lesion.png", png_bytes, "image/png")},
        data={"model_name": "derm_triage_net", "mc_samples": "3"},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["model_used"] == "derm_triage_net"
    assert len(body2["probabilities"]) == 7
