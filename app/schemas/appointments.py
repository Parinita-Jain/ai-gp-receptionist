from datetime import datetime

from pydantic import BaseModel, Field


class AppointmentRequest(BaseModel):
    """Details collected for an appointment request."""

    patient_name: str = Field(
        min_length=2,
        max_length=150,
    )

    phone_number: str = Field(
        min_length=7,
        max_length=30,
    )

    appointment_time: datetime

    reason: str = Field(
        min_length=3,
        max_length=1000,
    )


class AppointmentResponse(BaseModel):
    """Response after an appointment request is recorded."""

    appointment_id: int

    patient_name: str

    appointment_time: datetime

    status: str

    message: str