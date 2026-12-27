
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest
from sqlalchemy import func, select

from app.database.connection import SessionLocal
from app.database.models import Appointment, KnowledgeChunk, Patient
from app.schemas.appointments import AppointmentRequest
from app.services.appointment_service import AppointmentService


pytestmark = pytest.mark.integration

TEST_NAME = "Concurrent Integration Patient"


def create_appointment(barrier: Barrier, test_phone: str):
    """Simulate an independent request arriving concurrently."""

    service = AppointmentService()

    request = AppointmentRequest(
        patient_name=TEST_NAME,
        phone_number=test_phone,
        appointment_time=datetime.now(timezone.utc) + timedelta(days=2),
        reason="Concurrent registration test",
    )

    # Make both workers start their service calls together.
    barrier.wait(timeout=10)

    return service.create_request(request)


def test_concurrent_registration_creates_one_patient():
    barrier = Barrier(2)

    # Generate a unique, valid Indian mobile number for this run.
    test_phone = f"9{uuid.uuid4().int % 1_000_000_000:09d}"

    with SessionLocal() as db:
        knowledge_before = db.scalar(
            select(func.count()).select_from(KnowledgeChunk)
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(create_appointment, barrier, test_phone)
                for _ in range(2)
            ]

            responses = [
                future.result(timeout=30)
                for future in futures
            ]

        # Both requests should identify the same patient.
        assert responses[0].patient_id == responses[1].patient_id

        with SessionLocal() as db:
            patients = db.scalars(
                select(Patient).where(
                    Patient.normalized_name == TEST_NAME.casefold(),
                    Patient.phone_number == test_phone,
                )
            ).all()

            assert len(patients) == 1

            appointments = db.scalars(
                select(Appointment).where(
                    Appointment.patient_id == patients[0].id
                )
            ).all()

            knowledge_after = db.scalar(
                select(func.count()).select_from(KnowledgeChunk)
            )

            assert len(appointments) == 2
            assert knowledge_after == knowledge_before

    finally:
        # Remove only records belonging to this test execution.
        with SessionLocal.begin() as db:
            patient_ids = db.scalars(
                select(Patient.id).where(
                    Patient.normalized_name == TEST_NAME.casefold(),
                    Patient.phone_number == test_phone,
                )
            ).all()

            if patient_ids:
                db.query(Appointment).filter(
                    Appointment.patient_id.in_(patient_ids)
                ).delete(synchronize_session=False)

                db.query(Patient).filter(
                    Patient.id.in_(patient_ids)
                ).delete(synchronize_session=False)
