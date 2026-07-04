"""Route exposing model metadata (used for health checks / debugging)."""
from __future__ import annotations

from fastapi import APIRouter

from services.feature_config import MODEL_REGISTRY
from services.model_loader import model_store

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok" if model_store.is_ready() else "models_not_loaded",
        "models_loaded": model_store.is_ready(),
        "model_count": len(MODEL_REGISTRY),
    }


@router.get("/models")
def list_models() -> list[dict]:
    """Expose model labels/keys so the frontend doesn't hardcode them."""
    return [
        {"key": m["key"], "label": m["label"], "feature_set": m["feature_set"]}
        for m in MODEL_REGISTRY
    ]
