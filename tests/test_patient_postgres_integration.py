
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import func, select

from app.database.connection import SessionLocal
from app.database.models import Appointment, KnowledgeChunk, Patient
from app.schemas.appointments import AppointmentRequest
from app.services.appointment_service import AppointmentService


pytestmark = pytest.mark.integration


@pytest.fixture
def integration_context():
    """
    Create isolated test records using a unique mobile number.
    Clean up only records belonging to this test execution.
    """
    service = AppointmentService()

    # Generate a unique, valid 10-digit Indian mobile number.
    test_phone = f"9{uuid.uuid4().int % 1_000_000_000:09d}"

    with SessionLocal() as db:
        knowledge_count_before = db.scalar(
            select(func.count()).select_from(KnowledgeChunk)
        )

    try:
        yield service, test_phone

    finally:
        with SessionLocal.begin() as db:
            test_patients = db.scalars(
                select(Patient).where(
                    Patient.phone_number == test_phone
                )
            ).all()

            patient_ids = [patient.id for patient in test_patients]

            if patient_ids:
                db.query(Appointment).filter(
                    Appointment.patient_id.in_(patient_ids)
                ).delete(synchronize_session=False)

                db.query(Patient).filter(
                    Patient.id.in_(patient_ids)
                ).delete(synchronize_session=False)

        with SessionLocal() as db:
            knowledge_count_after = db.scalar(
                select(func.count()).select_from(KnowledgeChunk)
            )

        assert knowledge_count_after == knowledge_count_before


def make_request(name: str, phone: str):
    return AppointmentRequest(
        patient_name=name,
        phone_number=phone,
        appointment_time=datetime.now(timezone.utc) + timedelta(days=2),
        reason="Routine GP consultation",
    )


def test_new_patient_registration(integration_context):
    service, phone = integration_context

    response = service.create_request(
        make_request("Integration Test Patient", phone)
    )

    assert response.patient_name == "Integration Test Patient"
    assert response.patient_id.startswith("DRGP")
    assert response.status == "pending"

    patient = service.find_patient_by_id(response.patient_id)

    assert patient is not None
    assert patient["patient_name"] == "Integration Test Patient"


def test_same_patient_is_reused(integration_context):
    service, phone = integration_context

    first = service.create_request(
        make_request("Integration Test Patient", phone)
    )

    second = service.create_request(
        make_request("  integration   test patient  ", phone)
    )

    assert first.patient_id == second.patient_id

    with SessionLocal() as db:
        patients = db.scalars(
            select(Patient).where(
                Patient.phone_number == phone
            )
        ).all()

        assert len(patients) == 1

        appointments = db.scalars(
            select(Appointment).where(
                Appointment.patient_id == patients[0].id
            )
        ).all()

        assert len(appointments) == 2


def test_family_members_can_share_mobile(integration_context):
    service, phone = integration_context

    first = service.create_request(
        make_request("Integration Test Patient", phone)
    )

    second = service.create_request(
        make_request("Integration Test Family Member", phone)
    )

    assert first.patient_id != second.patient_id

    family = service.find_patients_by_phone(phone)

    assert len(family) == 2


def test_patient_id_lookup_is_case_insensitive(integration_context):
    service, phone = integration_context

    response = service.create_request(
        make_request("Integration Test Patient", phone)
    )

    lower_case_id = response.patient_id.lower()

    patient = service.find_patient_by_id(lower_case_id)

    assert patient is not None
    assert patient["patient_id"] == response.patient_id


def test_existing_patient_id_must_match_details(integration_context):
    service, phone = integration_context

    response = service.create_request(
        make_request("Integration Test Patient", phone)
    )

    database_id = int(response.patient_id[4:])

    with pytest.raises(ValueError):
        service.create_request(
            make_request("Different Person", phone),
            patient_id=database_id,
        )


def test_invalid_patient_id_is_rejected(integration_context):
    service, _ = integration_context

    assert service.find_patient_by_id("DRGP-001") is None
    assert service.find_patient_by_id("INVALID") is None
