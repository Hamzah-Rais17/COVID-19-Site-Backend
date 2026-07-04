"""
Preprocessing logic: converts a validated PatientInput into the exact,
correctly-ordered feature vector each individual model expects.
"""
from __future__ import annotations

import pandas as pd

from schemas import PatientInput
from services.feature_config import FIELD_TO_TRAINING_COLUMN


def patient_to_training_frame(patient: PatientInput) -> pd.DataFrame:
    """Convert the API payload (snake_case) into a single-row DataFrame
    whose columns use the original training column names (e.g. 'Pa_FiO2_Ratio').
    This full-feature frame is then sliced down per-model.
    """
    data = patient.model_dump(exclude={"patient_name", "patient_id"})
    renamed = {FIELD_TO_TRAINING_COLUMN[k]: v for k, v in data.items()}
    return pd.DataFrame([renamed])


def select_model_features(full_frame: pd.DataFrame, pipeline) -> pd.DataFrame:
    """Slice and reorder columns to exactly match what `pipeline` was
    fitted on (pipeline.feature_names_in_), raising a clear error if any
    required column is missing from the union feature set.
    """
    required_columns = list(pipeline.feature_names_in_)
    missing = [c for c in required_columns if c not in full_frame.columns]
    if missing:
        raise ValueError(
            f"Patient data is missing required model features: {missing}"
        )
    return full_frame[required_columns]
