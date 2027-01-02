import pytest

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.services.datetime_parser import DateTimeParseResult

from app.services.appointment_conversation_service import (
    AppointmentConversationService,
)

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


def create_test_service():
    appointment_service = MagicMock()

    appointment_service.find_patients_by_phone.return_value = []
    appointment_service.find_patient_by_id.return_value = None

    appointment_service.create_request.return_value = SimpleNamespace(
        appointment_id=101,
        message=(
            "Your appointment request has been recorded. "
            "It is pending confirmation by the practice."
        ),
    )

    service = AppointmentConversationService(
        appointment_service=appointment_service
    )

    # Mock the parser so tests never make real Groq API calls.
    service.datetime_parser = MagicMock()

    return service, appointment_service


@pytest.mark.parametrize(
    "message",
    [
        "How do I book an appointment?",
        "What is your appointment process?",
        "Do I need an appointment?",
        "Can you explain how appointments work?",
    ],
)
def test_information_questions_do_not_start_booking(message):
    service, appointment_service = create_test_service()

    result = service.process_message("intent-test", message)

    assert result is None
    assert "intent-test" not in service.sessions
    appointment_service.create_request.assert_not_called()


@pytest.mark.parametrize(
    "message",
    [
        "I want to book an appointment",
        "I'd like to schedule an appointment",
        "Please book an appointment",
        "I need an appointment",
        "Can you book me an appointment?",
        "I want to book an aapointemnt",
        "Please schedule an appointmant",
    ],
)
def test_explicit_booking_requests_start_workflow(message):
    service, _ = create_test_service()

    result = service.process_message("booking-test", message)

    assert result is not None
    assert "new or existing" in result["answer"].lower()
    assert result["expected_input"] == "patient_type"
    assert service.sessions["booking-test"]["step"] == "collect_patient_type"


def test_booking_skips_name_collection_when_name_is_known():
    service, _ = create_test_service()

    result = service.process_message(
        "known-name-session",
        "I want to book an appointment",
        known_patient_name="Alex Morgan",
    )

    assert service.sessions["known-name-session"]["patient_name"] == "Alex Morgan"
    assert service.sessions["known-name-session"]["step"] == "collect_phone"

    assert result is not None
    assert result["expected_input"] == "phone"
    assert "Alex Morgan" in result["answer"]
    assert "mobile number" in result["answer"].lower()


def test_booking_asks_for_name_when_name_is_not_known():
    service, _ = create_test_service()

    result = service.process_message(
        "unknown-name-session",
        "I want to book an appointment",
    )

    assert service.sessions["unknown-name-session"]["patient_name"] is None
    assert service.sessions["unknown-name-session"]["step"] == "collect_patient_type"

    assert result is not None
    assert result["expected_input"] == "patient_type"
    assert "new or existing" in result["answer"].lower()


def start_booking(service):
    """Start a booking and select the new-patient path."""
    service.process_message(
        "test-session",
        "I want to book an appointment",
    )

    service.process_message(
        "test-session",
        "new",
    )


@pytest.mark.parametrize(
    ("message", "expected_name"),
    [
        ("Alex Morgan", "Alex Morgan"),
        ("My name is Alex Morgan", "Alex Morgan"),
        ("I am Alex Morgan", "Alex Morgan"),
        ("I'm Alex Morgan", "Alex Morgan"),
        ("This is Alex Morgan", "Alex Morgan"),
        ("Appointment is for my uncle. His full name is Mr. Arkya", "Mr. Arkya"),
    ],
)
def test_patient_name_extraction(message, expected_name):
    service, _ = create_test_service()

    start_booking(service)

    result = service.process_message("test-session", message)

    assert service.sessions["test-session"]["patient_name"] == expected_name

    assert result is not None
    assert expected_name in result["answer"]
    assert result["expected_input"] == "phone"



@pytest.mark.parametrize(
    "format_style",
    [
        "long_at",
        "long",
        "short_at",
        "long_dotted_am",
        "sentence",
        "numeric",
        "iso",
    ],
)
def test_datetime_parser_accepts_supported_formats(format_style):
    service, _ = create_test_service()

    # Use tomorrow so the appointment is always in the future.
    future_date = (
        datetime.now(ZoneInfo("Asia/Kolkata")).date()
        + timedelta(days=1)
    )

    appointment = datetime.combine(
        future_date,
        datetime.strptime("10:30", "%H:%M").time(),
    )

    date_long = appointment.strftime("%d %B %Y")
    date_short = appointment.strftime("%d %b %Y")
    time_12h = appointment.strftime("%I:%M %p")
    time_24h = appointment.strftime("%H:%M")

    messages = {
        "long_at": f"{date_long} at {time_12h}",
        "long": f"{date_long} {time_12h}",
        "short_at": f"{date_short} at {time_12h}",
        "long_dotted_am": f"{date_long} at {time_12h.replace('AM', 'a.m.')}",
        "sentence": f"I would like {date_long} {time_12h}",
        "numeric": f"{appointment.strftime('%d/%m/%Y')} {time_24h}",
        "iso": appointment.strftime("%Y-%m-%d %H:%M"),
    }

    result = service._parse_datetime(messages[format_style])

    assert result is not None
    assert result.date() == future_date
    assert result.hour == 10
    assert result.minute == 30


def test_datetime_parser_accepts_pm_format():
    service, _ = create_test_service()

    result = service._parse_datetime(
        "I would like 15 December 2027 11:00 p.m."
    )

    assert result is not None
    assert result.hour == 23
    assert result.minute == 0


def test_datetime_parser_rejects_date_without_time():
    service, _ = create_test_service()

    result = service._parse_datetime("15 December 2026")

    assert result is None


def test_datetime_parser_rejects_past_date():
    service, _ = create_test_service()

    result = service._parse_datetime("15 December 2020 at 10:30 AM")

    assert result is None


@pytest.mark.parametrize(
    ("message", "appointment_date", "appointment_time", "expected_reason"),
    [
        (
            "15 December 2026 at 11:00 PM",
            "2026-12-15",
            "23:00",
            "outside_hours",
        ),
        (
            "19 December 2026 at 10:00 AM",
            "2026-12-19",
            "10:00",
            "closed_day",
        ),
        (
            "20 December 2026 at 10:00 AM",
            "2026-12-20",
            "10:00",
            "closed_day",
        ),
    ],
)
def test_workflow_rejects_outside_practice_hours(
    message,
    appointment_date,
    appointment_time,
    expected_reason,
):
    service, appointment_service = create_test_service()

    service.datetime_parser.parse.return_value = DateTimeParseResult(
        status="parsed",
        appointment_date=appointment_date,
        appointment_time=appointment_time,
        clarification_question=None,
    )

    start_booking(service)
    service.process_message("test-session", "Alex Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    result = service.process_message("test-session", message)

    assert result is not None
    assert result["expected_input"] == "date_time"
    assert service.sessions["test-session"]["step"] == "collect_datetime"
    assert appointment_service.create_request.assert_not_called() is None


def test_complete_appointment_booking_workflow():
    service, appointment_service = create_test_service()

    # Select the next working day to avoid hardcoded dates.
    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    date_string = appointment_date.strftime("%Y-%m-%d")

    service.datetime_parser.parse.return_value = DateTimeParseResult(
        status="parsed",
        appointment_date=date_string,
        appointment_time="10:30",
        clarification_question=None,
    )

    start_booking(service)

    service.process_message("test-session", "Alex Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    # Caller provides date and time.
    result = service.process_message(
        "test-session",
        "Tomorrow at 10:30 AM",
    )

    assert result is not None
    assert service.sessions["test-session"]["step"] == "confirm_datetime"
    assert "Is that correct?" in result["answer"]

    # Caller confirms the date and time.
    result = service.process_message("test-session", "yes")

    assert result is not None
    assert service.sessions["test-session"]["step"] == "collect_reason"
    assert result["expected_input"] == "reason"

    # Caller provides the appointment reason.
    result = service.process_message(
        "test-session",
        "I have been experiencing a persistent cough.",
    )

    assert result is not None
    assert service.sessions["test-session"]["step"] == "confirm_submission"
    assert result["expected_input"] == "confirmation"

    # Caller confirms submission.
    result = service.process_message("test-session", "yes please")

    appointment_service.create_request.assert_called_once()
    assert result is not None
    assert "pending confirmation" in result["answer"].lower()


def test_new_family_member_sharing_existing_mobile_can_book_appointment():
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000001",
            "patient_name": "Alex Morgan",
            "phone_number": "9000000000",
        }
    ]

    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    date_string = appointment_date.strftime("%Y-%m-%d")

    service.datetime_parser.parse.return_value = DateTimeParseResult(
        status="parsed",
        appointment_date=date_string,
        appointment_time="10:30",
        clarification_question=None,
    )

    # Start booking and identify the new patient.
    start_booking(service)
    service.process_message("test-session", "Ananya Morgan")
    service.process_message("test-session", "9000000000")

    # Confirm the shared mobile number.
    result = service.process_message("test-session", "yes")

    assert "Alex Morgan" in result["answer"]
    assert "family member" in result["answer"].lower()
    assert service.sessions["test-session"]["step"] == (
        "confirm_family_member"
    )

    # Confirm that Ananya is a family member.
    result = service.process_message("test-session", "yes")

    assert result is not None
    assert service.sessions["test-session"]["patient_id"] is None
    assert service.sessions["test-session"]["patient_name"] == (
        "Ananya Morgan"
    )
    assert service.sessions["test-session"]["phone_number"] == (
        "9000000000"
    )
    assert service.sessions["test-session"]["step"] == "collect_datetime"

    # Provide appointment date and time.
    result = service.process_message(
        "test-session",
        "Tomorrow at 10:30 AM",
    )

    assert result is not None
    assert service.sessions["test-session"]["step"] == "confirm_datetime"

    # Confirm date and time.
    service.process_message("test-session", "yes")

    # Provide appointment reason.
    result = service.process_message(
        "test-session",
        "Routine consultation",
    )

    assert result is not None
    assert service.sessions["test-session"]["step"] == "confirm_submission"

    # Confirm appointment submission.
    result = service.process_message("test-session", "yes")

    appointment_service.create_request.assert_called_once()

    call_args = appointment_service.create_request.call_args

    assert call_args.kwargs["patient_id"] is None
    assert call_args.args[0].patient_name == "Ananya Morgan"
    assert call_args.args[0].phone_number == "9000000000"

    assert result is not None
    assert "pending confirmation" in result["answer"].lower()

@pytest.mark.parametrize(
    "patient_name",
    [
        "ANANYA MORGAN",
        "Ananya   Morgan",
        "  Ananya Morgan  ",
    ],
)
def test_existing_patient_name_matching_uses_normalization(patient_name):
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000002",
            "patient_name": "Ananya Morgan",
            "phone_number": "9000000000",
        }
    ]

    start_booking(service)

    service.process_message("test-session", patient_name)

    result = service.process_message("test-session", "9000000000")

    assert result is not None
    assert service.sessions["test-session"]["step"] == "confirm_phone"

    # Confirm that the mobile number is correct.
    result = service.process_message("test-session", "yes")

    assert result is not None
    assert service.sessions["test-session"]["step"] == (
        "confirm_existing_patient"
    )
    assert service.sessions["test-session"]["patient_id"] == 2
    assert "Ananya Morgan" in result["answer"]

    # It should not ask whether this is a new family member.
    assert "family member" not in result["answer"].lower()


def test_family_member_is_not_registered_when_submission_is_declined():
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000001",
            "patient_name": "Alex Morgan",
            "phone_number": "9000000000",
        }
    ]

    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    date_string = appointment_date.strftime("%Y-%m-%d")

    service.datetime_parser.parse.return_value = DateTimeParseResult(
        status="parsed",
        appointment_date=date_string,
        appointment_time="10:30",
        clarification_question=None,
    )

    # Start booking for a new family member.
    start_booking(service)
    service.process_message("test-session", "Ananya Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    # Confirm family relationship.
    service.process_message("test-session", "yes")

    assert service.sessions["test-session"]["step"] == "collect_datetime"

    # Provide and confirm appointment date/time.
    service.process_message("test-session", "Tomorrow at 10:30 AM")
    service.process_message("test-session", "yes")

    # Provide appointment reason.
    result = service.process_message(
        "test-session",
        "Routine consultation",
    )

    assert result is not None
    assert service.sessions["test-session"]["step"] == "confirm_submission"

    # Decline final submission.
    result = service.process_message("test-session", "no")

    assert result is not None
    assert "not been submitted" in result["answer"].lower()

    # No patient or appointment creation should occur.
    appointment_service.create_request.assert_not_called()

    # Conversation session should be removed.
    assert "test-session" not in service.sessions


def test_rejected_family_member_requests_correct_patient_name():
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000001",
            "patient_name": "Alex Morgan",
            "phone_number": "9000000000",
        }
    ]

    start_booking(service)
    service.process_message("test-session", "Ananya Morgan")
    service.process_message("test-session", "9000000000")

    # Confirm the mobile number and trigger family-member question.
    service.process_message("test-session", "yes")

    assert service.sessions["test-session"]["step"] == (
        "confirm_family_member"
    )

    # Reject the family-member relationship.
    result = service.process_message("test-session", "no")

    assert result is not None
    assert service.sessions["test-session"]["step"] == "collect_name"
    assert service.sessions["test-session"]["patient_name"] is None
    assert service.sessions["test-session"]["phone_number"] is None
    assert service.sessions["test-session"]["patient_id"] is None
    assert result["expected_input"] == "name"

    # No appointment or patient creation should be triggered.
    appointment_service.create_request.assert_not_called()


def test_family_member_name_correction_reuses_existing_patient():
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000001",
            "patient_name": "Ananya Test",
            "phone_number": "9000000000",
        }
    ]

    start_booking(service)
    service.process_message("test-session", "Patient Name Test")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    assert service.sessions["test-session"]["step"] == (
        "confirm_family_member"
    )

    result = service.process_message(
        "test-session",
        "I am Ananya Test only",
    )

    state = service.sessions["test-session"]

    assert result is not None
    assert state["step"] == "confirm_existing_patient"
    assert state["patient_id"] == 1
    assert state["patient_name"] == "Ananya Test"
    assert state["patient_type"] == "existing"
    assert "Ananya Test" in result["answer"]

    # Verify the existing patient before continuing.
    result = service.process_message("test-session", "yes")

    assert state["step"] == "collect_datetime"
    assert state["patient_id"] == 1
    appointment_service.create_request.assert_not_called()


def test_unmatched_family_member_name_correction_requires_clarification():
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000001",
            "patient_name": "Ananya Test",
            "phone_number": "9000000000",
        }
    ]

    start_booking(service)
    service.process_message("test-session", "Patient Name Test")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    result = service.process_message(
        "test-session",
        "Actually, the patient's name is Priya Sharma",
    )

    state = service.sessions["test-session"]

    assert result is not None
    assert state["step"] == "confirm_family_member"
    assert state["patient_id"] is None
    assert state["patient_name"] == "Priya Sharma"
    assert "couldn't find" in result["answer"].lower()

    appointment_service.create_request.assert_not_called()

    # Caller rejects the proposed family-member interpretation.
    result = service.process_message("test-session", "no")

    assert result is not None
    assert state["step"] == "collect_name"
    assert state["patient_name"] is None
    assert state["phone_number"] is None

    appointment_service.create_request.assert_not_called()


def test_datetime_clarification_preserves_previous_date():
    service, _ = create_test_service()

    # Find the next working day.
    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    date_string = appointment_date.strftime("%Y-%m-%d")

    # First response: date understood, but AM/PM is ambiguous.
    # Second response: caller clarifies AM.
    service.datetime_parser.parse.side_effect = [
        DateTimeParseResult(
            status="needs_clarification",
            appointment_date=date_string,
            appointment_time=None,
            clarification_question="Do you mean 10 AM or 10 PM?",
        ),
        DateTimeParseResult(
            status="parsed",
            appointment_date=date_string,
            appointment_time="10:00",
            clarification_question=None,
        ),
    ]

    start_booking(service)
    service.process_message("test-session", "Alex Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    # Caller initially gives an ambiguous time.
    result = service.process_message(
        "test-session",
        "Tomorrow at 10",
    )

    assert result is not None
    assert "10 AM or 10 PM" in result["answer"]
    assert service.sessions["test-session"]["appointment_date"] == date_string
    assert service.sessions["test-session"]["step"] == "collect_datetime"

    # Caller clarifies the missing AM/PM information.
    result = service.process_message("test-session", "AM")

    assert service.sessions["test-session"]["step"] == "confirm_datetime"
    assert service.sessions["test-session"]["appointment_date"] == date_string
    assert service.sessions["test-session"]["appointment_clock"] == "10:00"

    # Verify that the parser received the original date context.
    second_call = service.datetime_parser.parse.call_args_list[1]

    assert second_call.kwargs["message"] == "AM"
    assert second_call.kwargs["previous_date"] == date_string
    assert second_call.kwargs["previous_expression"] == "Tomorrow at 10"

def test_datetime_correction_preserves_previous_date():
    service, _ = create_test_service()

    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    date_string = appointment_date.strftime("%Y-%m-%d")

    service.datetime_parser.parse.side_effect = [
        DateTimeParseResult(
            status="parsed",
            appointment_date=date_string,
            appointment_time="10:30",
            clarification_question=None,
        ),
        DateTimeParseResult(
            status="parsed",
            appointment_date=date_string,
            appointment_time="15:00",
            clarification_question=None,
        ),
    ]

    start_booking(service)
    service.process_message("test-session", "Alex Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    # Initial date and time.
    service.process_message(
        "test-session",
        "Tomorrow at 10:30 AM",
    )

    assert service.sessions["test-session"]["step"] == "confirm_datetime"

    # Caller corrects the time directly.
    result = service.process_message(
        "test-session",
        "Actually, make that 3 PM instead.",
    )

    assert service.sessions["test-session"]["step"] == "confirm_datetime"
    assert service.sessions["test-session"]["appointment_date"] == date_string
    assert service.sessions["test-session"]["appointment_clock"] == "15:00"
    assert result is not None
    assert "03:00 PM" in result["answer"]

    # Verify that the previous date and time were supplied to the parser.
    second_call = service.datetime_parser.parse.call_args_list[1]

    assert second_call.kwargs["previous_date"] == date_string
    assert second_call.kwargs["previous_time"] == "10:30"


def test_multiple_datetime_clarifications_preserve_context():
    service, _ = create_test_service()

    # Find the next working day.
    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    date_string = appointment_date.strftime("%Y-%m-%d")

    # Three parser responses:
    # 1. Date understood, exact time missing.
    # 2. Time understood, but caller needs to confirm interpretation.
    # 3. Caller confirms the interpretation.
    service.datetime_parser.parse.side_effect = [
        DateTimeParseResult(
            status="needs_clarification",
            appointment_date=date_string,
            appointment_time=None,
            clarification_question=(
                "What time in the afternoon would you prefer?"
            ),
        ),
        DateTimeParseResult(
            status="needs_clarification",
            appointment_date=date_string,
            appointment_time="15:00",
            clarification_question="Do you mean 3 PM?",
        ),
        DateTimeParseResult(
            status="parsed",
            appointment_date=date_string,
            appointment_time="15:00",
            clarification_question=None,
        ),
    ]

    start_booking(service)
    service.process_message("test-session", "Alex Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    # First turn: caller provides an incomplete time.
    result = service.process_message(
        "test-session",
        "Tomorrow afternoon",
    )
    assert result is not None
    assert "What time" in result["answer"]
    assert service.sessions["test-session"]["step"] == "collect_datetime"

    # Second turn: caller gives an approximate time.
    result = service.process_message(
        "test-session",
        "Around 3",
    )
    assert result is not None
    assert "Do you mean 3 PM?" in result["answer"]
    assert service.sessions["test-session"]["appointment_clock"] == "15:00"
    assert (
        service.sessions["test-session"]["datetime_clarification_question"]
        == "Do you mean 3 PM?"
    )

    # Third turn: caller confirms the interpretation.
    result = service.process_message(
        "test-session",
        "Yes",
    )

    assert result is not None
    assert service.sessions["test-session"]["step"] == "confirm_datetime"
    assert service.sessions["test-session"]["appointment_date"] == date_string
    assert service.sessions["test-session"]["appointment_clock"] == "15:00"
    assert "03:00 PM" in result["answer"]

    # Verify that the third parser call received the previous context.
    third_call = service.datetime_parser.parse.call_args_list[2]

    assert third_call.kwargs["message"] == "Yes"
    assert third_call.kwargs["previous_date"] == date_string
    assert third_call.kwargs["previous_time"] == "15:00"
    assert third_call.kwargs["previous_clarification_question"] == (
        "Do you mean 3 PM?"
    )
    assert "Tomorrow afternoon" in third_call.kwargs["previous_expression"]
    assert "Around 3" in third_call.kwargs["previous_expression"]

    # The clarification question should be cleared after successful parsing.
    assert (
        service.sessions["test-session"]["datetime_clarification_question"]
        is None
    )


@pytest.mark.parametrize(
    "message",
    [
        "yes",
        "yes please",
        "it's correct, yes",
        "agree, it's correct",
        "yes, that's correct",
        "I agree",
        "that is right",
        "that's right",
        "correct",
    ],
)
def test_natural_affirmative_datetime_confirmations(message):
    service, _ = create_test_service()

    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    service.datetime_parser.parse.return_value = DateTimeParseResult(
        status="parsed",
        appointment_date=appointment_date.strftime("%Y-%m-%d"),
        appointment_time="10:30",
    )

    start_booking(service)
    service.process_message("test-session", "Alex Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    service.process_message(
        "test-session",
        "Tomorrow at 10:30 AM",
    )

    result = service.process_message("test-session", message)

    assert service.sessions["test-session"]["step"] == "collect_reason"
    assert result is not None
    assert result["expected_input"] == "reason"


@pytest.mark.parametrize(
    "message",
    [
        "no",
        "no thanks",
        "that's incorrect",
        "that is wrong",
        "no, that's not correct",
    ],
)
def test_natural_negative_datetime_confirmations(message):
    service, _ = create_test_service()

    appointment_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date() + timedelta(days=1)

    while appointment_date.weekday() >= 5:
        appointment_date += timedelta(days=1)

    service.datetime_parser.parse.return_value = DateTimeParseResult(
        status="parsed",
        appointment_date=appointment_date.strftime("%Y-%m-%d"),
        appointment_time="10:30",
    )

    start_booking(service)
    service.process_message("test-session", "Alex Morgan")
    service.process_message("test-session", "9000000000")
    service.process_message("test-session", "yes")

    service.process_message(
        "test-session",
        "Tomorrow at 10:30 AM",
    )

    result = service.process_message("test-session", message)

    assert result is not None
    assert service.sessions["test-session"]["step"] == "collect_datetime"
    assert result["expected_input"] == "date_time"


@pytest.mark.parametrize(
    "patient_id",
    [
        "DRGP000001",
        "drgp000001",
        "DrGp000001",
    ],
)
def test_existing_patient_lookup_by_patient_id(patient_id):
    service, appointment_service = create_test_service()

    appointment_service.find_patient_by_id.return_value = {
        "patient_id": "DRGP000001",
        "patient_name": "Alex Morgan",
        "phone_number": "9000000000",
    }

    service.process_message(
        "test-session",
        "I want to book an appointment",
    )
    service.process_message("test-session", "existing")

    result = service.process_message(
        "test-session",
        patient_id,  # Changed from "DRGP000001"
    )

    assert result is not None
    assert "Alex Morgan" in result["answer"]
    assert service.sessions["test-session"]["step"] == (
        "confirm_existing_patient"
    )

    result = service.process_message("test-session", "yes")

    assert service.sessions["test-session"]["patient_id"] == 1
    assert service.sessions["test-session"]["patient_name"] == "Alex Morgan"
    assert service.sessions["test-session"]["phone_number"] == "9000000000"
    assert service.sessions["test-session"]["step"] == "collect_datetime"

def test_existing_patient_can_switch_to_new_registration():
    service, appointment_service = create_test_service()

    appointment_service.find_patient_by_id.return_value = {
        "patient_id": "DRGP000001",
        "patient_name": "Alex Morgan",
        "phone_number": "9000000000",
    }

    service.process_message(
        "test-session",
        "I want to book an appointment",
    )
    service.process_message("test-session", "existing")

    service.process_message("test-session", "DRGP000001")

    result = service.process_message("test-session", "no")

    assert result is not None
    assert service.sessions["test-session"]["step"] == (
        "collect_existing_lookup"
    )

    result = service.process_message(
        "test-session",
        "Register this person as a new patient",
    )

    assert result is not None
    assert "new patient" in result["answer"].lower()
    assert service.sessions["test-session"]["step"] == "collect_name"
    assert service.sessions["test-session"]["patient_type"] == "new"
    assert service.sessions["test-session"]["patient_id"] is None
    assert result["expected_input"] == "name"

def test_existing_patient_lookup_with_shared_family_mobile():
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000001",
            "patient_name": "Alex Morgan",
            "phone_number": "9000000000",
        },
        {
            "patient_id": "DRGP000002",
            "patient_name": "Jamie Morgan",
            "phone_number": "9000000000",
        },
    ]

    service.process_message(
        "test-session",
        "I want to book an appointment",
    )
    service.process_message("test-session", "existing")

    result = service.process_message(
        "test-session",
        "9000000000",
    )

    assert result is not None
    assert "Alex Morgan" in result["answer"]
    assert "Jamie Morgan" in result["answer"]
    assert service.sessions["test-session"]["step"] == (
        "collect_existing_patient_selection"
    )

    result = service.process_message("test-session", "Jamie Morgan.")

    assert result is not None
    assert "Jamie Morgan" in result["answer"]
    assert service.sessions["test-session"]["step"] == (
        "confirm_existing_patient"
    )

    service.process_message("test-session", "yes")

    assert service.sessions["test-session"]["patient_id"] == 2
    assert service.sessions["test-session"]["patient_name"] == "Jamie Morgan"
    assert service.sessions["test-session"]["phone_number"] == "9000000000"
    assert service.sessions["test-session"]["step"] == "collect_datetime"


def test_existing_patient_can_switch_to_family_member_sharing_mobile():
    service, appointment_service = create_test_service()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP000001",
            "patient_name": "Alex Morgan",
            "phone_number": "9000000000",
        }
    ]

    # Start booking and identify the existing patient by mobile.
    service.process_message(
        "test-session",
        "I want to book an appointment",
    )
    service.process_message("test-session", "existing")

    result = service.process_message(
        "test-session",
        "9000000000",
    )

    assert result is not None
    assert service.sessions["test-session"]["step"] == (
        "confirm_existing_patient"
    )

    # Caller clarifies that the appointment is for another family member.
    result = service.process_message(
        "test-session",
        "No, the appointment is for a family member "
        "who shares this mobile number.",
    )

    assert result is not None
    assert "full name" in result["answer"].lower()
    assert "mobile number" not in result["answer"].lower()

    state = service.sessions["test-session"]

    assert state["step"] == "collect_name"
    assert state["patient_type"] == "new"
    assert state["patient_id"] is None
    assert state["patient_name"] is None
    assert state["phone_number"] is None

    # No patient record should be created at this stage.
    appointment_service.create_request.assert_not_called()


def test_existing_patient_id_is_passed_when_submitting_appointment():
    service, appointment_service = create_test_service()

    appointment_time = datetime(
        2026, 12, 15, 10, 30,
        tzinfo=ZoneInfo("Asia/Kolkata"),
    )

    service.sessions["test-session"] = {
        "step": "confirm_submission",
        "patient_id": 2,
        "patient_name": "Jamie Morgan",
        "phone_number": "9000000000",
        "appointment_time": appointment_time,
        "reason": "Routine consultation",
    }

    service.process_message("test-session", "yes")

    appointment_service.create_request.assert_called_once()

    call_args = appointment_service.create_request.call_args

    assert call_args.kwargs["patient_id"] == 2
    assert call_args.args[0].patient_name == "Jamie Morgan"


def test_failed_submission_does_not_retry_automatically():
    service, appointment_service = create_test_service()

    appointment_service.create_request.side_effect = RuntimeError(
        "Database connection failed"
    )

    appointment_time = datetime(
        2027, 1, 5, 10, 30,
        tzinfo=ZoneInfo("Asia/Kolkata"),
    )

    service.sessions["failure-test"] = {
        "step": "confirm_submission",
        "patient_id": 2,
        "patient_name": "Jamie Morgan",
        "phone_number": "9000000000",
        "appointment_time": appointment_time,
        "reason": "Routine consultation",
    }

    # First submission attempt fails.
    result = service.process_message("failure-test", "yes")

    assert result["status"] == "error"
    assert result["answered"] is False
    assert service.sessions["failure-test"]["step"] == "submission_error"

    # A subsequent confirmation must not trigger another DB attempt.
    second_result = service.process_message("failure-test", "yes")

    assert second_result["status"] == "error"
    appointment_service.create_request.assert_called_once()


@pytest.mark.parametrize(
    "phone",
    [
        "9890890890",
        "9890 890 890",
        "+91 9890890890",
        "My mobile number is 9890890890",
    ],
)
def test_appointment_accepts_valid_indian_mobile_numbers(phone):
    service, _ = create_test_service()

    start_booking(service)

    service.process_message("test-session", "Alex Morgan")
    result = service.process_message("test-session", phone)

    assert service.sessions["test-session"]["step"] == "confirm_phone"
    assert service.sessions["test-session"]["phone_number"] == "9890890890"
    assert result is not None
    assert result["expected_input"] == "confirmation"


@pytest.mark.parametrize(
    "phone",
    [
        "981645",
        "123456",
        "1234567890",
        "123456789",
    ],
)
def test_appointment_rejects_invalid_indian_mobile_numbers(phone):
    service, _ = create_test_service()

    start_booking(service)

    service.process_message("test-session", "Alex Morgan")
    result = service.process_message("test-session", phone)

    assert service.sessions["test-session"]["step"] == "collect_phone"
    assert service.sessions["test-session"].get("phone_number") is None
    assert result is not None
    assert result["expected_input"] == "phone"
    assert "valid" in result["answer"].lower()
