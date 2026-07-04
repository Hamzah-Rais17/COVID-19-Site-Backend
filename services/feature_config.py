"""
Central configuration describing:
  1. How PatientInput field names map onto the column names the models were
     trained with (the joblib pipelines carry `feature_names_in_`).
  2. Human-readable metadata for each of the six models.

Adding a 7th model later only requires dropping the .joblib file into
ml_models/ and adding one entry to MODEL_REGISTRY.
"""
from __future__ import annotations

# Maps PatientInput (snake_case) field -> training column name used by the
# scikit-learn pipelines.
FIELD_TO_TRAINING_COLUMN: dict[str, str] = {
    "age": "Age",
    "pa_fio2_ratio": "Pa_FiO2_Ratio",
    "gender": "Gender",
    "htn": "HTN",
    "dm": "DM",
    "asthma": "Asthma",
    "copd": "COPD",
    "tb": "TB",
    "hep": "HEP",
    "ckd": "CKD",
    "on_dialysis": "On_Dialysis",
    "cld": "CLD",
    "malignancy": "Malignancy",
    "ihd": "IHD",
    "fever": "Fever",
    "sob": "SOB",
    "cough": "Cough",
    "drowsy": "Drowsy",
    "diarrhea": "Diarrhea",
    "sore_throat_or_flu": "Sore_throat_or_flu",
    "chest_pain": "Chest_pain",
    "loss_of_taste": "Loss_of_taste",
    "loss_of_smell": "Loss_of_smell",
    "fatigue": "Fatigue",
}

# Registry of all deployed models. `file_name` lives under backend/ml_models/.
# `positive_label` / `negative_label` control how the binary prediction (0/1)
# is rendered to the user.
MODEL_REGISTRY: list[dict] = [
    {
        "key": "composite_all",
        "label": "Composite Outcome (All Features)",
        "file_name": "final_model_composite_all_feature.joblib",
        "feature_set": "all_feature",
        "positive_label": "Positive",
        "negative_label": "Negative",
    },
    {
        "key": "composite_reduced",
        "label": "Composite Outcome (Reduced Features)",
        "file_name": "final_model_composite_reduced_feature.joblib",
        "feature_set": "reduced_feature",
        "positive_label": "Positive",
        "negative_label": "Negative",
    },
    {
        "key": "expired_all",
        "label": "Mortality / Expired (All Features)",
        "file_name": "final_model_expired_all_feature.joblib",
        "feature_set": "all_feature",
        "positive_label": "Expired",
        "negative_label": "Survived",
    },
    {
        "key": "expired_reduced",
        "label": "Mortality / Expired (Reduced Features)",
        "file_name": "final_model_expired_reduced_feature.joblib",
        "feature_set": "reduced_feature",
        "positive_label": "Expired",
        "negative_label": "Survived",
    },
    {
        "key": "mod_all",
        "label": "Moderate-to-Severe Disease (All Features)",
        "file_name": "final_model_mod_all_feature.joblib",
        "feature_set": "all_feature",
        "positive_label": "Positive",
        "negative_label": "Negative",
    },
    {
        "key": "mod_reduced",
        "label": "Moderate-to-Severe Disease (Reduced Features)",
        "file_name": "final_model_mod_reduced_feature.joblib",
        "feature_set": "reduced_feature",
        "positive_label": "Positive",
        "negative_label": "Negative",
    },
]
