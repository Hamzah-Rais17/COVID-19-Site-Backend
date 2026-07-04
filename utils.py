"""Small shared utility helpers."""
from __future__ import annotations

import uuid


def generate_patient_id() -> str:
    """Generate a short unique id for in-memory patient storage."""
    return uuid.uuid4().hex[:10]
