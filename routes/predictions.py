"""API routes for running predictions and managing patients."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from schemas import PatientInput, PredictionResponse
from services.patient_store import upsert_patient, list_patients, get_patient
from services.prediction_service import run_all_predictions

router = APIRouter(prefix="/api", tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput) -> PredictionResponse:
    """Run the patient's data through all six models and return predictions."""
    try:
        results = run_all_predictions(patient)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    response = PredictionResponse(patient_name=patient.patient_name, predictions=results)
    response.patient_id = upsert_patient(patient, response)
    return response


@router.get("/patients")
def get_patients() -> list[dict]:
    """Return previously submitted patients (in-memory, most recent first)."""
    return list_patients()


@router.get("/patients/{patient_id}")
def get_single_patient(patient_id: str) -> dict:
    """Return a single patient record by ID."""
    patient = get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return patient
