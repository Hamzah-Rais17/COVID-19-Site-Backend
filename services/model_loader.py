"""
Loads all six trained scikit-learn pipelines into memory once, at
application startup, and exposes them via a simple in-memory registry so
routes never touch the filesystem during a request.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib

from services.feature_config import MODEL_REGISTRY

logger = logging.getLogger("model_loader")

ML_MODELS_DIR = Path(__file__).resolve().parent.parent / "ml_models"


class ModelStore:
    """Singleton-style holder for all loaded model pipelines."""

    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    def load_all(self) -> None:
        """Load every model declared in MODEL_REGISTRY. Raises on failure
        for any model so misconfiguration is caught at startup, not at
        request time."""
        for entry in MODEL_REGISTRY:
            path = ML_MODELS_DIR / entry["file_name"]
            if not path.exists():
                raise FileNotFoundError(f"Model file not found: {path}")
            logger.info("Loading model '%s' from %s", entry["key"], path.name)
            self._models[entry["key"]] = joblib.load(path)
        logger.info("Loaded %d models successfully", len(self._models))

    def get(self, key: str) -> Optional[object]:
        return self._models.get(key)

    def is_ready(self) -> bool:
        return len(self._models) == len(MODEL_REGISTRY)


# Single shared instance imported by routes and main.py
model_store = ModelStore()
