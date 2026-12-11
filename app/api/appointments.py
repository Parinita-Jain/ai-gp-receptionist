import logging

from fastapi import APIRouter, HTTPException

from app.schemas.appointments import (
    AppointmentRequest,
    AppointmentResponse,
)
from app.services.appointment_service import AppointmentService


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/appointments",
    tags=["Appointments"],
)

appointment_service = AppointmentService()


@router.post(
    "",
    response_model=AppointmentResponse,
    status_code=201,
)
def create_appointment(
    request: AppointmentRequest,
) -> AppointmentResponse:
    """Record an appointment request."""

    try:
        return appointment_service.create_request(request)

    except Exception as error:
        logger.exception("Appointment request creation failed")

        raise HTTPException(
            status_code=503,
            detail=(
                "Unable to record your appointment request "
                "at the moment. Please try again later."
            ),
        ) from error