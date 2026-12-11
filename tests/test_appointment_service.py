from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.schemas.appointments import AppointmentRequest
from app.services.appointment_service import AppointmentService


@pytest.fixture
def appointment_request():
    return AppointmentRequest(
        patient_name="Alex Morgan",
        phone_number="9876543210",
        appointment_time=datetime(
            2027, 1, 15, 10, 30,
            tzinfo=timezone.utc,
        ),
        reason="Routine consultation",
    )


def test_create_appointment_request(appointment_request):
    service = AppointmentService()

    mock_db = MagicMock()
    mock_db.flush.side_effect = (
        lambda: setattr(mock_db.add.call_args.args[0], "id", 42)
    )

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.create_request(appointment_request)

    saved_appointment = mock_db.add.call_args.args[0]

    assert saved_appointment.patient_name == "Alex Morgan"
    assert saved_appointment.phone_number == "9876543210"
    assert saved_appointment.reason == "Routine consultation"
    assert saved_appointment.status == "pending"

    assert result.appointment_id == 42
    assert result.status == "pending"


def test_appointment_request_returns_pending_message(
    appointment_request,
):
    service = AppointmentService()

    mock_db = MagicMock()
    mock_db.flush.side_effect = (
        lambda: setattr(mock_db.add.call_args.args[0], "id", 43)
    )

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.create_request(appointment_request)

    assert "pending confirmation" in result.message.lower()


def test_database_failure_is_propagated(appointment_request):
    service = AppointmentService()

    mock_db = MagicMock()
    mock_db.flush.side_effect = RuntimeError(
        "Simulated database failure"
    )

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db
    mock_transaction.__exit__.return_value = False

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        with pytest.raises(RuntimeError):
            service.create_request(appointment_request)