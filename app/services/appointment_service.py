from app.database.connection import SessionLocal
from app.database.models import Appointment
from app.schemas.appointments import (
    AppointmentRequest,
    AppointmentResponse,
)


class AppointmentService:
    """Create and manage appointment requests."""

    def create_request(
        self,
        request: AppointmentRequest,
    ) -> AppointmentResponse:
        """Save an appointment request with pending status."""

        appointment = Appointment(
            patient_name=request.patient_name,
            phone_number=request.phone_number,
            appointment_time=request.appointment_time,
            reason=request.reason,
            status="pending",
        )

        with SessionLocal.begin() as db:
            db.add(appointment)
            db.flush()

            appointment_id = appointment.id

        return AppointmentResponse(
            appointment_id=appointment_id,
            patient_name=request.patient_name,
            appointment_time=request.appointment_time,
            status="pending",
            message=(
                "Your appointment request has been recorded. "
                "It is pending confirmation by the practice."
            ),
        )