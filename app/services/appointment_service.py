
import re

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.database.connection import SessionLocal
from app.database.models import Appointment, Patient
from app.schemas.appointments import (
    AppointmentRequest,
    AppointmentResponse,
)
from app.services.patient_identity import (
    normalize_patient_name,
)


class AppointmentService:
    """Create and manage patient records and appointment requests."""

    @staticmethod
    def _format_patient(patient: Patient) -> dict:
        """Return a safe, simple representation of a patient."""

        return {
            "patient_id": f"DRGP{patient.id:03d}",
            "patient_name": patient.full_name,
            "phone_number": patient.phone_number,
        }

    def find_patient_by_id(self, patient_id: str) -> dict | None:
        """Find an individual patient using their generated Patient ID."""

        match = re.fullmatch(r"DRGP(\d{3,})", patient_id.strip(), re.I)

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

    def find_patient_appointments(
        self,
        patient_id: int,
     ) -> list[dict]:
        """Find appointments belonging to one verified patient."""

        with SessionLocal() as db:
            appointments = db.scalars(
                select(Appointment)
                .where(Appointment.patient_id == patient_id)
                .order_by(Appointment.appointment_time)
            ).all()

            return [
                {
                    "appointment_id": appointment.id,
                    "patient_id": appointment.patient_id,
                    "patient_name": appointment.patient_name,
                    "appointment_time": appointment.appointment_time,
                    "reason": appointment.reason,
                    "status": appointment.status,
                }
                for appointment in appointments
            ]

    def cancel_appointment(
                self,
                appointment_id: int,
                patient_id: int,
            ) -> bool:
                """Cancel an eligible appointment belonging to the verified patient."""

                with SessionLocal.begin() as db:
                    appointment = db.scalar(
                        select(Appointment)
                        .where(
                            Appointment.id == appointment_id,
                            Appointment.patient_id == patient_id,
                        )
                        .with_for_update()
                    )

                    if appointment is None:
                        return False

                    if appointment.status not in {"pending", "confirmed"}:
                        return False

                    appointment.status = "cancelled"
                    db.flush()

                    return appointment.status == "cancelled"
    def create_request(
        self,
        request: AppointmentRequest,
        patient_id: int | None = None,
    ) -> AppointmentResponse:
        """Save an appointment against the correct patient record."""

        normalized_name = normalize_patient_name(request.patient_name)

        with SessionLocal.begin() as db:

            if patient_id is not None:
                # Existing patient: verify identity before creating appointment.
                patient = db.get(Patient, patient_id)

                if patient is None:
                    raise ValueError("Patient record not found.")

                if (
                    normalize_patient_name(patient.full_name)
                    != normalized_name
                    or patient.phone_number != request.phone_number
                ):
                    raise ValueError(
                        "Patient details do not match the registered record."
                    )

            else:
                # First, look for an existing patient with the same identity.
                patient = db.scalar(
                    select(Patient).where(
                        Patient.normalized_name == normalized_name,
                        Patient.phone_number == request.phone_number,
                    )
                )

                if patient is None:
                    # Attempt insertion inside a savepoint.
                    # The database unique constraint protects against
                    # simultaneous duplicate registrations.
                    try:
                        with db.begin_nested():
                            patient = Patient(
                                full_name=request.patient_name,
                                normalized_name=normalized_name,
                                phone_number=request.phone_number,
                            )

                            db.add(patient)
                            db.flush()

                    except IntegrityError:
                        # Another request may have registered the same
                        # patient before this transaction completed.
                        patient = db.scalar(
                            select(Patient).where(
                                Patient.normalized_name == normalized_name,
                                Patient.phone_number == request.phone_number,
                            )
                        )

                        if patient is None:
                            raise

            # Create the appointment against the resolved patient.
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

            formatted_patient_id = f"DRGP{database_patient_id:03d}"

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