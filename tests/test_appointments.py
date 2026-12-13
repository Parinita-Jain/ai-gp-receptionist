from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas.appointments import (
    AppointmentRequest,
    AppointmentResponse,
)


def test_valid_appointment_request():
    request = AppointmentRequest(
        patient_name="Alex Morgan",
        phone_number="9876543210",
        appointment_time=datetime(
            2027, 1, 15, 10, 30,
            tzinfo=timezone.utc,
        ),
        reason="Routine consultation",
    )

    assert request.patient_name == "Alex Morgan"
    assert request.phone_number == "9876543210"
    assert request.reason == "Routine consultation"


def test_empty_patient_name_rejected():
    with pytest.raises(ValidationError):
        AppointmentRequest(
            patient_name="",
            phone_number="9876543210",
            appointment_time=datetime.now(timezone.utc),
            reason="Routine consultation",
        )


def test_short_phone_number_rejected():
    with pytest.raises(ValidationError):
        AppointmentRequest(
            patient_name="Alex Morgan",
            phone_number="123",
            appointment_time=datetime.now(timezone.utc),
            reason="Routine consultation",
        )


def test_empty_reason_rejected():
    with pytest.raises(ValidationError):
        AppointmentRequest(
            patient_name="Alex Morgan",
            phone_number="9876543210",
            appointment_time=datetime.now(timezone.utc),
            reason="",
        )


def test_valid_appointment_response():
    response = AppointmentResponse(
        appointment_id=1,
        patient_id="DRGP-000001",
        patient_name="Alex Morgan",
        appointment_time=datetime(
            2027, 1, 15, 10, 30,
            tzinfo=timezone.utc,
        ),
        status="pending",
        message="Your appointment request has been recorded.",
    )

    assert response.appointment_id == 1
    assert response.patient_id == "DRGP-000001"
    assert response.status == "pending"