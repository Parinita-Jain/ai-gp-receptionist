from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.database.models import Appointment, Patient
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


def configure_new_patient_database(mock_db):
    """Simulate inserting a patient followed by an appointment."""

    mock_db.scalar.return_value = None
    flush_count = 0

    def assign_ids():
        nonlocal flush_count
        flush_count += 1

        added_object = mock_db.add.call_args.args[0]

        if isinstance(added_object, Patient):
            added_object.id = 1
        elif isinstance(added_object, Appointment):
            added_object.id = 42

    mock_db.flush.side_effect = assign_ids


def test_create_appointment_request(appointment_request):
    service = AppointmentService()

    mock_db = MagicMock()
    configure_new_patient_database(mock_db)

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.create_request(appointment_request)

    saved_objects = [
        call.args[0] for call in mock_db.add.call_args_list
    ]

    saved_patient = next(
        obj for obj in saved_objects if isinstance(obj, Patient)
    )
    saved_appointment = next(
        obj for obj in saved_objects if isinstance(obj, Appointment)
    )

    assert saved_patient.full_name == "Alex Morgan"
    assert saved_patient.phone_number == "9876543210"
    assert saved_patient.normalized_name == "alex morgan"

    assert saved_appointment.patient_id == 1
    assert saved_appointment.patient_name == "Alex Morgan"
    assert saved_appointment.phone_number == "9876543210"
    assert saved_appointment.reason == "Routine consultation"
    assert saved_appointment.status == "pending"

    assert result.appointment_id == 42
    assert result.patient_id == "DRGP001"
    assert result.status == "pending"


def test_appointment_request_returns_pending_message(
    appointment_request,
):
    service = AppointmentService()

    mock_db = MagicMock()
    configure_new_patient_database(mock_db)

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.create_request(appointment_request)

    assert "pending confirmation" in result.message.lower()
    assert "DRGP001" in result.message


def test_database_failure_is_propagated(appointment_request):
    service = AppointmentService()

    mock_db = MagicMock()
    mock_db.scalar.return_value = None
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


def test_find_patient_by_id():
    service = AppointmentService()

    patient = Patient(
        id=1,
        full_name="Rajesh Sharma",
        phone_number="9876543210",
    )

    with patch(
        "app.services.appointment_service.SessionLocal"
    ) as mock_session:
        mock_db = mock_session.return_value.__enter__.return_value
        mock_db.get.return_value = patient

        result = service.find_patient_by_id("DRGP001")
    assert result is not None
    assert result["patient_id"] == "DRGP001"
    assert result["patient_name"] == "Rajesh Sharma"
    assert result["phone_number"] == "9876543210"

@pytest.mark.parametrize(
    "patient_id",
    [
        "drgp001",
        "DrGp001",
    ],
)
def test_find_patient_by_id_case_insensitive(patient_id):
    service = AppointmentService()

    patient = Patient(
        id=1,
        full_name="Rajesh Sharma",
        phone_number="9876543210",
    )

    with patch(
        "app.services.appointment_service.SessionLocal"
    ) as mock_session:
        mock_db = mock_session.return_value.__enter__.return_value
        mock_db.get.return_value = patient

        result = service.find_patient_by_id(patient_id)
        
    assert result is not None
    assert result["patient_id"] == "DRGP001"
    assert result["patient_name"] == "Rajesh Sharma"


def test_find_patients_by_phone():
    service = AppointmentService()

    patients = [
        Patient(
            id=1,
            full_name="Rajesh Sharma",
            phone_number="9876543210",
        ),
        Patient(
            id=2,
            full_name="Aarav Sharma",
            phone_number="9876543210",
        ),
        Patient(
            id=3,
            full_name="Ananya Sharma",
            phone_number="9876543210",
        ),
    ]

    with patch(
        "app.services.appointment_service.SessionLocal"
    ) as mock_session:
        mock_db = mock_session.return_value.__enter__.return_value
        mock_db.scalars.return_value.all.return_value = patients

        result = service.find_patients_by_phone("9876543210")

    assert len(result) == 3
    assert [p["patient_name"] for p in result] == [
        "Rajesh Sharma",
        "Aarav Sharma",
        "Ananya Sharma",
    ]
    assert [p["patient_id"] for p in result] == [
        "DRGP001",
        "DRGP002",
        "DRGP003",
    ]


def test_same_patient_is_reused(appointment_request):
    """Same name and mobile should reuse the existing patient."""

    service = AppointmentService()

    existing_patient = Patient(
        id=7,
        full_name="Alex Morgan",
        normalized_name="alex morgan",
        phone_number="9876543210",
    )

    mock_db = MagicMock()
    mock_db.scalar.return_value = existing_patient

    mock_db.flush.side_effect = lambda: setattr(
        mock_db.add.call_args.args[0],
        "id",
        42,
    )

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.create_request(appointment_request)

    added_objects = [
        call.args[0] for call in mock_db.add.call_args_list
    ]

    # Only an appointment should be inserted.
    assert len(added_objects) == 1
    assert isinstance(added_objects[0], Appointment)

    assert added_objects[0].patient_id == 7
    assert result.patient_id == "DRGP007"


@pytest.mark.parametrize(
    "input_name",
    [
        "alex morgan",
        "ALEX MORGAN",
        " Alex   Morgan ",
    ],
)
def test_case_and_whitespace_variations_reuse_patient(input_name):
    """Equivalent patient names should resolve to one identity."""

    service = AppointmentService()

    request = AppointmentRequest(
        patient_name=input_name,
        phone_number="9876543210",
        appointment_time=datetime(
            2027, 1, 15, 10, 30,
            tzinfo=timezone.utc,
        ),
        reason="Routine consultation",
    )

    existing_patient = Patient(
        id=7,
        full_name="Alex Morgan",
        normalized_name="alex morgan",
        phone_number="9876543210",
    )

    mock_db = MagicMock()
    mock_db.scalar.return_value = existing_patient

    mock_db.flush.side_effect = lambda: setattr(
        mock_db.add.call_args.args[0],
        "id",
        42,
    )

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.create_request(request)

    added_objects = [
        call.args[0] for call in mock_db.add.call_args_list
    ]

    assert len(added_objects) == 1
    assert isinstance(added_objects[0], Appointment)
    assert result.patient_id == "DRGP007"


def test_different_family_member_can_share_mobile_number(
    appointment_request,
):
    """A different person sharing the mobile gets a separate record."""

    service = AppointmentService()

    family_request = appointment_request.model_copy(
        update={
            "patient_name": "Ananya Morgan",
        }
    )

    mock_db = MagicMock()
    configure_new_patient_database(mock_db)

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.create_request(family_request)

    added_objects = [
        call.args[0] for call in mock_db.add.call_args_list
    ]

    saved_patient = next(
        obj for obj in added_objects
        if isinstance(obj, Patient)
    )

    assert saved_patient.full_name == "Ananya Morgan"
    assert saved_patient.normalized_name == "ananya morgan"
    assert saved_patient.phone_number == "9876543210"

    assert result.patient_id == "DRGP001"

def test_find_patient_appointments_returns_only_patient_records():
    service = AppointmentService()

    appointments = [
        Appointment(
            id=10,
            patient_id=1,
            patient_name="Alex Morgan",
            phone_number="9876543210",
            appointment_time=datetime(
                2027, 1, 15, 10, 30,
                tzinfo=timezone.utc,
            ),
            reason="Routine consultation",
            status="pending",
        )
    ]

    with patch(
        "app.services.appointment_service.SessionLocal"
    ) as mock_session:
        mock_db = mock_session.return_value.__enter__.return_value
        mock_db.scalars.return_value.all.return_value = appointments

        result = service.find_patient_appointments(1)

    assert len(result) == 1
    assert result[0]["appointment_id"] == 10
    assert result[0]["patient_id"] == 1
    assert result[0]["patient_name"] == "Alex Morgan"


def test_cancel_appointment_success():
    service = AppointmentService()

    appointment = Appointment(
        id=10,
        patient_id=1,
        patient_name="Alex Morgan",
        phone_number="9876543210",
        appointment_time=datetime(
            2027, 1, 15, 10, 30,
            tzinfo=timezone.utc,
        ),
        reason="Routine consultation",
        status="pending",
    )

    mock_db = MagicMock()
    mock_db.scalar.return_value = appointment

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.cancel_appointment(
            appointment_id=10,
            patient_id=1,
        )

    assert result is True
    assert appointment.status == "cancelled"
    mock_db.flush.assert_called_once()


def test_cannot_cancel_another_patients_appointment():
    service = AppointmentService()

    mock_db = MagicMock()

    # No appointment matches both the appointment ID
    # and the verified patient's ID.
    mock_db.scalar.return_value = None

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.cancel_appointment(
            appointment_id=10,
            patient_id=2,
        )

    assert result is False
    mock_db.flush.assert_not_called()


@pytest.mark.parametrize("status", ["pending", "confirmed"])
def test_cancel_appointment_allows_eligible_statuses(status):
    service = AppointmentService()

    appointment = Appointment(
        id=10,
        patient_id=1,
        patient_name="Alex Morgan",
        phone_number="9876543210",
        appointment_time=datetime(
            2027, 1, 15, 10, 30, tzinfo=timezone.utc
        ),
        reason="Routine consultation",
        status=status,
    )

    mock_db = MagicMock()
    mock_db.scalar.return_value = appointment

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.cancel_appointment(
            appointment_id=10,
            patient_id=1,
        )

    assert result is True
    assert appointment.status == "cancelled"
    mock_db.flush.assert_called_once()


@pytest.mark.parametrize("status", ["cancelled", "completed"])
def test_cannot_cancel_ineligible_appointment_statuses(status):
    service = AppointmentService()

    appointment = Appointment(
        id=10,
        patient_id=1,
        patient_name="Alex Morgan",
        phone_number="9876543210",
        appointment_time=datetime(
            2027, 1, 15, 10, 30, tzinfo=timezone.utc
        ),
        reason="Routine consultation",
        status=status,
    )

    mock_db = MagicMock()
    mock_db.scalar.return_value = appointment

    mock_transaction = MagicMock()
    mock_transaction.__enter__.return_value = mock_db

    with patch(
        "app.services.appointment_service.SessionLocal.begin",
        return_value=mock_transaction,
    ):
        result = service.cancel_appointment(
            appointment_id=10,
            patient_id=1,
        )

    assert result is False
    assert appointment.status == status
    mock_db.flush.assert_not_called()