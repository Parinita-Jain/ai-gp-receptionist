
from app.schemas.appointments import AppointmentRequest
from pydantic import ValidationError

base = {
    "patient_name": "Alex Morgan",
    "appointment_time": "2026-12-14T10:30:00",
    "reason": "Routine consultation",
}

numbers = [
    "9876543210",
    "9000001",
    "1234567890",
    "98765432101",
]

for number in numbers:
    try:
        AppointmentRequest(**{
            **base,
            "phone_number": number,
        })
        print(number, "VALID")
    except ValidationError:
        print(number, "INVALID")
