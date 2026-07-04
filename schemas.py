"""
Pydantic schemas used for request validation and response serialization.

PatientInput contains the UNION of every feature required by any of the six
models. The backend automatically slices/orders this into the exact vector
each individual model expects (see services/feature_config.py).
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class PatientInput(BaseModel):
    """All fields collected on the 'Add Patient' form.

    Binary clinical fields are accepted as 0/1 integers (checkboxes on the
    frontend serialize to 0/1). Gender is encoded as 0 = Female, 1 = Male,
    matching how the training data was encoded.
    """

    # ---- Identification (not used by the models, stored for display only) ----
    patient_id: Optional[str] = Field(
        default=None, description="Set on re-submit to update the existing record"
    )
    patient_name: Optional[str] = Field(
        default=None, max_length=120, description="Optional patient name/identifier"
    )

    # ---- Demographics ----
    age: float = Field(..., ge=0, le=120, description="Patient age in years")
    gender: Literal[0, 1] = Field(
        ..., description="Gender: 0 = Female, 1 = Male"
    )

    # ---- Laboratory Values ----
    pa_fio2_ratio: float = Field(
        ...,
        ge=0,
        le=700,
        description="PaO2/FiO2 ratio (mmHg) - oxygenation index",
    )

    # ---- Medical History / Comorbidities (binary) ----
    htn: Literal[0, 1] = Field(..., description="Hypertension")
    dm: Literal[0, 1] = Field(..., description="Diabetes Mellitus")
    asthma: Literal[0, 1] = Field(..., description="Asthma")
    copd: Literal[0, 1] = Field(..., description="Chronic Obstructive Pulmonary Disease")
    tb: Literal[0, 1] = Field(..., description="History of Tuberculosis")
    hep: Literal[0, 1] = Field(..., description="Hepatitis")
    ckd: Literal[0, 1] = Field(..., description="Chronic Kidney Disease")
    on_dialysis: Literal[0, 1] = Field(..., description="Currently on Dialysis")
    cld: Literal[0, 1] = Field(..., description="Chronic Liver Disease")
    malignancy: Literal[0, 1] = Field(..., description="Active or past Malignancy")
    ihd: Literal[0, 1] = Field(..., description="Ischemic Heart Disease")

    # ---- Symptoms (binary) ----
    fever: Literal[0, 1] = Field(..., description="Fever")
    sob: Literal[0, 1] = Field(..., description="Shortness of Breath")
    cough: Literal[0, 1] = Field(..., description="Cough")
    drowsy: Literal[0, 1] = Field(..., description="Drowsiness / altered consciousness")
    diarrhea: Literal[0, 1] = Field(..., description="Diarrhea")
    sore_throat_or_flu: Literal[0, 1] = Field(..., description="Sore throat or flu-like symptoms")
    chest_pain: Literal[0, 1] = Field(..., description="Chest pain")
    loss_of_taste: Literal[0, 1] = Field(..., description="Loss of taste")
    loss_of_smell: Literal[0, 1] = Field(..., description="Loss of smell")
    fatigue: Literal[0, 1] = Field(..., description="Fatigue")

    @field_validator("age")
    @classmethod
    def round_age(cls, v: float) -> float:
        return round(v, 1)

    class Config:
        json_schema_extra = {
            "example": {
                "patient_name": "John Doe",
                "age": 55,
                "gender": 1,
                "pa_fio2_ratio": 280,
                "htn": 1,
                "dm": 0,
                "asthma": 0,
                "copd": 0,
                "tb": 0,
                "hep": 0,
                "ckd": 0,
                "on_dialysis": 0,
                "cld": 0,
                "malignancy": 0,
                "ihd": 0,
                "fever": 1,
                "sob": 1,
                "cough": 1,
                "drowsy": 0,
                "diarrhea": 0,
                "sore_throat_or_flu": 0,
                "chest_pain": 0,
                "loss_of_taste": 0,
                "loss_of_smell": 0,
                "fatigue": 1,
            }
        }


class SinglePrediction(BaseModel):
    model_key: str
    model_label: str
    prediction: int
    prediction_label: str
    probability: Optional[float] = None
    feature_set: str


class PredictionResponse(BaseModel):
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    predictions: list[SinglePrediction]
