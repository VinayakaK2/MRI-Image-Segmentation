"""Held-out test patients and ED slices route for GET /api/v1/patients."""

from typing import Optional
from fastapi import APIRouter, Query, Request

from api.schemas.patient import PatientsResponse

router = APIRouter(tags=["patients"])


@router.get("/patients", response_model=PatientsResponse)
def get_patients(
    request: Request,
    patient_id: Optional[str] = Query(
        default=None,
        description="Optional test-cohort patient identifier (e.g. 'patient001').",
    ),
    slice_index: Optional[int] = Query(
        default=None,
        ge=0,
        description="Optional ED slice index (requires patient_id) to include the original MRI preview.",
    ),
) -> PatientsResponse:
    """Returns the 15-patient held-out test cohort, slices, and optional source slice preview."""
    return request.app.state.patient_service.list_test_patients(
        patient_id=patient_id,
        slice_index=slice_index,
    )
