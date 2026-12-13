
import re
from datetime import datetime

from pydantic import BaseModel, Field, field_validator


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

    @field_validator("phone_number", mode="before")
    @classmethod
    def validate_indian_mobile_number(cls, value):
        """Validate and normalise an Indian mobile number."""

        if not isinstance(value, str):
            raise ValueError("Phone number must be provided as text.")

        value = re.sub(r"[\s-]", "", value)

        if not re.fullmatch(r"[6-9]\d{9}", value):
            raise ValueError(
                "Enter a valid 10-digit Indian mobile number."
            )

        return value



class AppointmentResponse(BaseModel):
    """Response after an appointment request is recorded."""

    appointment_id: int
    patient_id: str
    patient_name: str
    appointment_time: datetime
    status: str
    message: str

