"""
Core prediction logic: runs the patient's data through every loaded model
and assembles a uniform list of SinglePrediction results.
"""
from __future__ import annotations

import logging

from schemas import PatientInput, SinglePrediction
from services.feature_config import MODEL_REGISTRY
from services.model_loader import model_store
from services.preprocessing import patient_to_training_frame, select_model_features

logger = logging.getLogger("prediction_service")


def _predict_one(entry: dict, full_frame) -> SinglePrediction:
    """Run a single model entry against the prepared feature frame."""
    pipeline = model_store.get(entry["key"])
    if pipeline is None:
        raise RuntimeError(f"Model '{entry['key']}' is not loaded")

    x = select_model_features(full_frame, pipeline)

    pred = int(pipeline.predict(x)[0])

    probability = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(x)[0]
        # Probability associated with the predicted class (positive class
        # index assumed to be 1, matching classes_ == [0, 1] for all models).
        positive_index = list(pipeline.classes_).index(1)
        probability = round(float(proba[positive_index]), 4)

    label = entry["positive_label"] if pred == 1 else entry["negative_label"]

    return SinglePrediction(
        model_key=entry["key"],
        model_label=entry["label"],
        prediction=pred,
        prediction_label=label,
        probability=probability,
        feature_set=entry["feature_set"],
    )


def run_all_predictions(patient: PatientInput) -> list[SinglePrediction]:
    """Build the full feature frame once, then run every registered model."""
    full_frame = patient_to_training_frame(patient)

    results: list[SinglePrediction] = []
    for entry in MODEL_REGISTRY:
        try:
            results.append(_predict_one(entry, full_frame))
        except Exception:
            logger.exception("Prediction failed for model '%s'", entry["key"])
            raise
    return results
