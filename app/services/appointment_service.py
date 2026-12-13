
import re

from sqlalchemy import select

from app.database.connection import SessionLocal
from app.database.models import Appointment, Patient
from app.schemas.appointments import (
    AppointmentRequest,
    AppointmentResponse,
)


class AppointmentService:
    """Create and manage patient records and appointment requests."""

    @staticmethod
    def _format_patient(patient: Patient) -> dict:
        """Return a safe, simple representation of a patient."""

        return {
            "patient_id": f"DRGP-{patient.id:06d}",
            "patient_name": patient.full_name,
            "phone_number": patient.phone_number,
        }

    def find_patient_by_id(self, patient_id: str) -> dict | None:
        """Find an individual patient using their generated Patient ID."""

        match = re.fullmatch(r"DRGP-(\d{6})", patient_id.strip(), re.I)

        if not match:
            return None

        database_id = int(match.group(1))

        with SessionLocal() as db:
            patient = db.get(Patient, database_id)

            if patient is None:
                return None

            return self._format_patient(patient)

    def find_patients_by_phone(self, phone_number: str) -> list[dict]:
        """Find all patients registered with the supplied mobile number."""

        with SessionLocal() as db:
            patients = db.scalars(
                select(Patient)
                .where(Patient.phone_number == phone_number)
                .order_by(Patient.id)
            ).all()

            return [
                self._format_patient(patient)
                for patient in patients
            ]

    def create_request(
        self,
        request: AppointmentRequest,
        patient_id: int | None = None,
    ) -> AppointmentResponse:
        """Save an appointment against the correct patient record."""

        with SessionLocal.begin() as db:
            if patient_id is not None:
                patient = db.get(Patient, patient_id)

                if patient is None:
                    raise ValueError("Patient record not found.")

                if (
                    patient.full_name.strip().casefold()
                    != request.patient_name.strip().casefold()
                    or patient.phone_number != request.phone_number
                ):
                    raise ValueError(
                        "Patient details do not match the registered record."
                    )

            else:
                patient = Patient(
                    full_name=request.patient_name.strip(),
                    phone_number=request.phone_number,
                )
                db.add(patient)
                db.flush()

            appointment = Appointment(
                patient_id=patient.id,
                patient_name=patient.full_name,
                phone_number=patient.phone_number,
                appointment_time=request.appointment_time,
                reason=request.reason,
                status="pending",
            )

            db.add(appointment)
            db.flush()

            appointment_id = appointment.id
            database_patient_id = patient.id
            patient_name = patient.full_name
            formatted_patient_id = (
                f"DRGP-{database_patient_id:06d}"
            )

        return AppointmentResponse(
            appointment_id=appointment_id,
            patient_id=formatted_patient_id,
            patient_name=patient_name,
            appointment_time=request.appointment_time,
            status="pending",
            message=(
                "Your appointment request has been recorded. "
                f"Your Patient ID is {formatted_patient_id}. "
                "The request is pending confirmation by the practice."
            ),
        )
