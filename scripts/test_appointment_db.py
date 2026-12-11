from datetime import datetime, timezone

from app.database.connection import SessionLocal
from app.database.models import Appointment
from app.schemas.appointments import AppointmentRequest
from app.services.appointment_service import AppointmentService


def test_appointment_database():
    request = AppointmentRequest(
        patient_name="Synthetic DB Test",
        phone_number="0000000000",
        appointment_time=datetime(
            2027, 1, 15, 10, 30, tzinfo=timezone.utc
        ),
        reason="Automated integration test - synthetic data",
    )

    # Create the appointment through our service.
    service = AppointmentService()
    response = service.create_request(request)

    appointment_id = response.appointment_id

    try:
        # Fetch the record independently from PostgreSQL.
        with SessionLocal() as db:
            saved = db.get(Appointment, appointment_id)

            assert saved is not None
            assert saved.patient_name == "Synthetic DB Test"
            assert saved.status == "pending"

            print("\nAppointment successfully saved in Neon.")
            print(f"Appointment ID: {saved.id}")
            print(f"Patient: {saved.patient_name}")
            print(f"Status: {saved.status}")

    finally:
        # Remove the synthetic test record.
        with SessionLocal.begin() as db:
            test_record = db.get(Appointment, appointment_id)
            if test_record is not None:
                db.delete(test_record)

        print("Synthetic test record cleaned up.")


if __name__ == "__main__":
    test_appointment_database()