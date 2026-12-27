
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.services.patient_identity import (
    clean_patient_name,
    normalize_indian_phone,
)


class AppointmentRequest(BaseModel):
    """Details collected for an appointment request."""

    patient_name: str = Field(
        min_length=2,
        max_length=150,
    )

    phone_number: str = Field(
        min_length=10,
        max_length=10,
    )

    appointment_time: datetime

    reason: str = Field(
        min_length=3,
        max_length=1000,
    )

    @field_validator("patient_name", mode="before")
    @classmethod
    def validate_patient_name(cls, value):
        """Clean and validate the patient's name."""
        return clean_patient_name(value)

    @field_validator("phone_number", mode="before")
    @classmethod
    def validate_indian_mobile_number(cls, value):
        """Validate and normalise an Indian mobile number."""
        return normalize_indian_phone(value)


class AppointmentResponse(BaseModel):
    """Response after an appointment request is recorded."""

    appointment_id: int
    patient_id: str
    patient_name: str
    appointment_time: datetime
    status: str
    message: str
