"""
Very small in-memory store for previously submitted patients, used to power
the optional "previous patients" table on the Home page. Not persisted -
resets when the server restarts. Swap for a real database later without
touching the routes (same interface).
"""
from __future__ import annotations

from typing import Optional

from schemas import PatientInput, PredictionResponse
from utils import generate_patient_id

_PATIENTS: dict[str, dict] = {}


def _build_record(patient_id: str, patient: PatientInput, predictions: PredictionResponse) -> dict:
    return {
        "id": patient_id,
        "patient_name": patient.patient_name or "Unnamed Patient",
        "age": patient.age,
        "gender": "Male" if patient.gender == 1 else "Female",
        "predictions": predictions.predictions,
        "form_data": patient.model_dump(exclude={"patient_id", "patient_name"}),
    }


def add_patient(patient: PatientInput, predictions: PredictionResponse) -> str:
    patient_id = generate_patient_id()
    _PATIENTS[patient_id] = _build_record(patient_id, patient, predictions)
    return patient_id


def update_patient(patient_id: str, patient: PatientInput, predictions: PredictionResponse) -> None:
    if patient_id in _PATIENTS:
        _PATIENTS[patient_id] = _build_record(patient_id, patient, predictions)


def upsert_patient(patient: PatientInput, predictions: PredictionResponse) -> str:
    if patient.patient_id and patient.patient_id in _PATIENTS:
        update_patient(patient.patient_id, patient, predictions)
        return patient.patient_id
    return add_patient(patient, predictions)


def list_patients() -> list[dict]:
    return list(reversed(_PATIENTS.values()))


def get_patient(patient_id: str) -> Optional[dict]:
    return _PATIENTS.get(patient_id)
