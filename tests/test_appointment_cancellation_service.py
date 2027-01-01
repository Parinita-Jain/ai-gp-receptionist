
import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from app.services.appointment_cancellation_service import (
    AppointmentCancellationService,
)
from app.services.patient_identity import normalize_indian_phone

@pytest.fixture
def appointment_service():
    mock_service = MagicMock()
    return AppointmentCancellationService(
        appointment_service=mock_service
    )


# ---------------------------------------------------------
# Cancellation intent and conversation start
# ---------------------------------------------------------

def test_detects_appointment_cancellation_intent():
    service = AppointmentCancellationService()

    assert service._is_cancellation_intent(
        "I want to cancel my appointment"
    )

    assert service._is_cancellation_intent(
        "Please cancel my booking"
    )

    assert service._is_cancellation_intent(
        "I need to call off my appointment"
    )


def test_ignores_unrelated_cancellation_intent():
    service = AppointmentCancellationService()

    assert not service._is_cancellation_intent(
        "Cancel my repeat prescription"
    )

    assert not service._is_cancellation_intent(
        "I want to cancel my subscription"
    )


def test_starts_cancellation_conversation(appointment_service):
    result = appointment_service.process_message(
        session_id="test-session",
        message="I want to cancel my appointment",
    )

    assert result["expected_input"] == "full_name"
    assert result["status"] == "collecting_cancellation"

    assert (
        appointment_service.sessions["test-session"]["step"]
        == "collect_name"
    )


def test_does_not_start_for_unrelated_message(appointment_service):
    result = appointment_service.process_message(
        session_id="test-session",
        message="What are your opening hours?",
    )

    assert result is None
    assert "test-session" not in appointment_service.sessions


def test_rejects_invalid_full_name(appointment_service):
    appointment_service.process_message(
        session_id="test-session",
        message="I want to cancel my appointment",
    )

    result = appointment_service.process_message(
        session_id="test-session",
        message="Alex",
    )

    assert result["expected_input"] == "full_name"
    assert (
        appointment_service.sessions["test-session"]["step"]
        == "collect_name"
    )


def test_accepts_valid_full_name(appointment_service):
    appointment_service.process_message(
        session_id="test-session",
        message="I want to cancel my appointment",
    )

    result = appointment_service.process_message(
        session_id="test-session",
        message="Alex Morgan",
    )

    assert result["expected_input"] == "mobile_number"

    state = appointment_service.sessions["test-session"]

    assert state["patient_name"] == "Alex Morgan"
    assert state["step"] == "collect_mobile"


def test_rejects_invalid_session_id():
    service = AppointmentCancellationService()

    with pytest.raises(ValueError):
        service.process_message("", "Cancel my appointment")


def test_rejects_empty_message():
    service = AppointmentCancellationService()

    with pytest.raises(ValueError):
        service.process_message("test-session", "")


# ---------------------------------------------------------
# Patient identity verification
# ---------------------------------------------------------

def test_verifies_patient_using_name_and_mobile(appointment_service):
    appointment_service.appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP003",
            "patient_name": "Alex Morgan",
            "phone_number": "9876543210",
        }
    ]

    state = {"patient_name": "alex morgan"}

    result = appointment_service._verify_patient(
        state,
        "98765 43210",
    )

    assert state["patient_id"] == 3
    assert state["phone_number"] == "9876543210"
    assert result["expected_input"] == "appointment_selection"


@pytest.mark.parametrize(
    "phone_input",
    [
        "9890890890",
        "9890 890890",
        "My mobile number is 9890 890890",
        "+91 9890 890890",
        "91-9890890890",
        "09890890890",
    ],
)
def test_extracts_phone_number_from_natural_language(
    appointment_service,
    phone_input,
):
    extracted = appointment_service._extract_phone_number(phone_input)

    assert normalize_indian_phone(extracted) == "9890890890"


@pytest.mark.parametrize(
    "phone_input",
    [
        "My number is 1234567890",
        "My numbers are 9890890890 and 9876543210",
        "I don't know my number",
    ],
)
def test_rejects_invalid_or_ambiguous_phone_input(
    appointment_service,
    phone_input,
):
    with pytest.raises(ValueError):
        appointment_service._extract_phone_number(phone_input)


def test_verifies_patient_with_phone_number_in_natural_sentence(
    appointment_service,
):
    appointment_service.appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP003",
            "patient_name": "Alex Morgan",
            "phone_number": "9890890890",
        }
    ]

    state = {
        "patient_name": "Alex Morgan",
        "patient_id": None,
    }

    result = appointment_service._verify_patient(
        state,
        "My mobile number is 9890 890890",
    )

    assert state["patient_id"] == 3
    assert state["phone_number"] == "9890890890"
    assert result["expected_input"] == "appointment_selection"


def test_rejects_wrong_name_for_registered_mobile(appointment_service):
    appointment_service.appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP003",
            "patient_name": "Alex Morgan",
            "phone_number": "9876543210",
        }
    ]

    state = {"patient_name": "John Smith"}

    result = appointment_service._verify_patient(
        state,
        "9876543210",
    )

    assert state.get("patient_id") is None
    assert "couldn't verify" in result["answer"].lower()


def test_shared_mobile_verifies_only_matching_family_member(
    appointment_service,
):
    appointment_service.appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP003",
            "patient_name": "Alex Morgan",
            "phone_number": "9876543210",
        },
        {
            "patient_id": "DRGP004",
            "patient_name": "Sarah Morgan",
            "phone_number": "9876543210",
        },
    ]

    state = {
        "patient_name": "Sarah Morgan",
        "patient_id": None,
    }

    result = appointment_service._verify_patient(
        state,
        "9876543210",
    )

    assert state["patient_id"] == 4
    assert state["patient_name"] == "Sarah Morgan"
    assert result["expected_input"] == "appointment_selection"


# ---------------------------------------------------------
# Retrieving eligible appointments
# ---------------------------------------------------------

def test_retrieves_only_verified_patients_appointments(
    appointment_service,
):
    appointment_service.appointment_service.find_patient_appointments.return_value = [
        {
            "appointment_id": 4,
            "patient_id": 3,
            "patient_name": "Alex Morgan",
            "appointment_time": datetime(
                2027, 1, 7, 5, 0, tzinfo=timezone.utc
            ),
            "reason": "Consultation",
            "status": "pending",
        },
        {
            "appointment_id": 5,
            "patient_id": 3,
            "patient_name": "Alex Morgan",
            "appointment_time": datetime(
                2027, 1, 8, 6, 0, tzinfo=timezone.utc
            ),
            "reason": "Follow-up",
            "status": "confirmed",
        },
    ]

    state = {
        "patient_id": 3,
        "patient_name": "Alex Morgan",
        "appointments": [],
    }

    result = appointment_service._load_patient_appointments(state)

    appointment_service.appointment_service.find_patient_appointments.assert_called_once_with(
        3
    )

    assert len(state["appointments"]) == 2
    assert state["step"] == "appointment_selection"
    assert result["expected_input"] == "appointment_selection"
    assert "7 January 2027" in result["answer"]
    assert "8 January 2027" in result["answer"]
    assert "pending request" in result["answer"].lower()
    assert "awaiting practice confirmation" in result["answer"].lower()
    assert "confirmed appointment" in result["answer"].lower()
    assert "withdraw or cancel" in result["answer"].lower()


def test_excludes_completed_and_cancelled_appointments(
    appointment_service,
):
    appointment_service.appointment_service.find_patient_appointments.return_value = [
        {
            "appointment_id": 4,
            "patient_id": 3,
            "patient_name": "Alex Morgan",
            "appointment_time": datetime(
                2027, 1, 7, 5, 0, tzinfo=timezone.utc
            ),
            "reason": "Consultation",
            "status": "completed",
        },
        {
            "appointment_id": 5,
            "patient_id": 3,
            "patient_name": "Alex Morgan",
            "appointment_time": datetime(
                2027, 1, 8, 6, 0, tzinfo=timezone.utc
            ),
            "reason": "Follow-up",
            "status": "cancelled",
        },
    ]

    state = {
        "patient_id": 3,
        "patient_name": "Alex Morgan",
        "appointments": [],
    }

    result = appointment_service._load_patient_appointments(state)

    assert state["appointments"] == []
    assert result["status"] == "completed"
    assert "couldn't find any upcoming" in result["answer"].lower()


# ---------------------------------------------------------
# Appointment selection by option number
# ---------------------------------------------------------

def test_selects_appointment_by_option_number(appointment_service):
    state = {
        "appointments": [
            {
                "appointment_id": 4,
                "status": "pending",
                "appointment_time_ist": datetime(
                    2027, 1, 7, 10, 30,
                    tzinfo=timezone.utc,
                ),
            },
            {
                "appointment_id": 5,
                "status": "pending",
                "appointment_time_ist": datetime(
                    2027, 1, 8, 11, 30,
                    tzinfo=timezone.utc,
                ),
            },
        ]
    }

    result = appointment_service._select_appointment(
        state,
        "2",
    )

    assert state["selected_appointment"]["appointment_id"] == 5
    assert state["step"] == "cancellation_confirmation"
    assert result["expected_input"] == "cancellation_confirmation"
    assert "appointment request" in result["answer"].lower()
    assert "withdraw this request" in result["answer"].lower()
    assert "awaiting confirmation" in result["answer"].lower()


@pytest.mark.parametrize(
    "selection",
    [
        "one",
        "One",
        "option one",
        "Option 1",
        "number one",
        "the first one",
        "I would like to cancel option one",
        "Please select option 1",
        "I want the first one",
        "Please select the first appointment",
    ],
)
def test_selects_appointment_by_spoken_option_number(
    appointment_service,
    selection,
):
    state = {
        "appointments": [
            {
                "appointment_id": 55,
                "status": "pending",
                "appointment_time_ist": datetime(
                    2027, 1, 5, 10, 30,
                    tzinfo=timezone.utc,
                ),
            }
        ]
    }

    result = appointment_service._select_appointment(
        state,
        selection,
    )

    assert state["selected_appointment"]["appointment_id"] == 55
    assert result["expected_input"] == "cancellation_confirmation"
    assert "withdraw this request" in result["answer"].lower()


# ---------------------------------------------------------
# Appointment selection by date and time
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "selection",
    [
        "Tuesday, 05 January 2027 at 10:30 AM",
        "Tuesday 5th January 2027 at 10:30 a.m.",
        "5th January 2027 at 10:30 AM",
        "5 January 2027 at 10:30 AM",
        "05/01/2027 10:30 AM",
        "05-01-2027 10:30",
        "2027-01-05 10:30",
        "I would like to cancel 5th January 2027 at 10:30 AM",
        "Cancel 5th January 2027 at 10:30 AM",
        "Please cancel my appointment on 5th January 2027 at 10:30 AM",
        "5th January 10:30 a.m.",
        "Tuesday 5th January 10:30 a.m.",
    ],
)
def test_selects_appointment_by_date_and_time_variations(
    appointment_service,
    selection,
):
    state = {
        "appointments": [
            {
                "appointment_id": 55,
                "status": "pending",
                # 05:00 UTC = 10:30 AM IST
                "appointment_time_ist": datetime(
                    2027, 1, 5, 5, 0,
                    tzinfo=timezone.utc,
                ),
            }
        ]
    }

    result = appointment_service._select_appointment(
        state,
        selection,
    )

    assert state["selected_appointment"]["appointment_id"] == 55
    assert result["expected_input"] == "cancellation_confirmation"
    assert "withdraw this request" in result["answer"].lower()


# ---------------------------------------------------------
# Date-only selection: ask caller to specify time
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "selection",
    [
        "5th January",
        "5 January",
        "5 January 2027",
        "Tuesday 5th January",
    ],
)
def test_date_only_selection_asks_for_appointment_time(
    appointment_service,
    selection,
):
    state = {
        "appointments": [
            {
                "appointment_id": 55,
                "status": "pending",
                "appointment_time_ist": datetime(
                    2027, 1, 5, 5, 0,
                    tzinfo=timezone.utc,
                ),
            }
        ]
    }

    result = appointment_service._select_appointment(
        state,
        selection,
    )

    assert state.get("selected_appointment") is None
    assert result["expected_input"] == "appointment_selection"
    assert "specify the appointment time" in result["answer"].lower()


def test_date_only_selection_lists_multiple_appointment_times(
    appointment_service,
):
    state = {
        "appointments": [
            {
                "appointment_id": 55,
                "status": "pending",
                "appointment_time_ist": datetime(
                    2027, 1, 5, 5, 0,
                    tzinfo=timezone.utc,
                ),
            },
            {
                "appointment_id": 56,
                "status": "confirmed",
                "appointment_time_ist": datetime(
                    2027, 1, 5, 9, 30,
                    tzinfo=timezone.utc,
                ),
            },
        ]
    }

    result = appointment_service._select_appointment(
        state,
        "5th January",
    )

    assert state.get("selected_appointment") is None
    assert result["expected_input"] == "appointment_selection"
    assert "10:30 AM" in result["answer"]
    assert "03:00 PM" in result["answer"]
    assert "specify the appointment time" in result["answer"].lower()

def test_date_only_then_time_selects_correct_appointment(
    appointment_service,
):
    state = {
        "appointments": [
            {
                "appointment_id": 55,
                "status": "pending",
                "appointment_time_ist": datetime(
                    2027, 1, 5, 5, 0,
                    tzinfo=timezone.utc,
                ),
            }
        ],
        "pending_appointment_date": None,
        "selected_appointment": None,
    }

    # First turn: caller supplies only the date.
    result = appointment_service._select_appointment(
        state,
        "5th January",
    )

    assert state["selected_appointment"] is None
    assert state["pending_appointment_date"] == "5 january 2027"
    assert result["expected_input"] == "appointment_selection"

    # Second turn: caller supplies the missing time.
    result = appointment_service._select_appointment(
        state,
        "10:30 a.m.",
    )

    assert state["selected_appointment"]["appointment_id"] == 55
    assert result["expected_input"] == "cancellation_confirmation"
    assert "withdraw this request" in result["answer"].lower()

def test_date_only_selection_rejects_multiple_years(
    appointment_service,
):
    state = {
        "appointments": [
            {
                "appointment_id": 55,
                "status": "pending",
                "appointment_time_ist": datetime(
                    2027, 1, 5, 5, 0,
                    tzinfo=timezone.utc,
                ),
            },
            {
                "appointment_id": 75,
                "status": "confirmed",
                "appointment_time_ist": datetime(
                    2028, 1, 5, 5, 0,
                    tzinfo=timezone.utc,
                ),
            },
        ],
        "pending_appointment_date": None,
        "selected_appointment": None,
    }

    result = appointment_service._select_appointment(
        state,
        "5th January",
    )

    assert state["selected_appointment"] is None
    assert state["pending_appointment_date"] is None
    assert result["expected_input"] == "appointment_selection"
    assert "multiple years" in result["answer"].lower()
    assert "complete date" in result["answer"].lower()

# ---------------------------------------------------------
# Reference number and invalid selection
# ---------------------------------------------------------

def test_selects_appointment_by_reference_number(appointment_service):
    state = {
        "appointments": [
            {
                "appointment_id": 4,
                "status": "confirmed",
                "appointment_time_ist": datetime(
                    2027, 1, 7, 10, 30,
                    tzinfo=timezone.utc,
                ),
            },
            {
                "appointment_id": 5,
                "status": "confirmed",
                "appointment_time_ist": datetime(
                    2027, 1, 8, 11, 30,
                    tzinfo=timezone.utc,
                ),
            },
        ]
    }

    result = appointment_service._select_appointment(
        state,
        "5",
    )

    # "5" is also the second option number.
    assert state["selected_appointment"]["appointment_id"] == 5
    assert result["expected_input"] == "cancellation_confirmation"
    assert "confirmed appointment" in result["answer"].lower()
    assert "cancel this appointment" in result["answer"].lower()


def test_rejects_invalid_appointment_selection(appointment_service):
    state = {
        "appointments": [
            {
                "appointment_id": 4,
                "appointment_time_ist": datetime(
                    2027, 1, 7, 10, 30,
                    tzinfo=timezone.utc,
                ),
            }
        ]
    }

    result = appointment_service._select_appointment(
        state,
        "99",
    )

    assert state.get("selected_appointment") is None
    assert result["expected_input"] == "appointment_selection"


# ---------------------------------------------------------
# Cancellation confirmation and database operations
# ---------------------------------------------------------

def test_declining_cancellation_does_not_call_database(
    appointment_service,
):
    session_id = "test-session"

    selected = {
        "appointment_id": 4,
        "appointment_time_ist": datetime(
            2027, 1, 7, 10, 30,
            tzinfo=timezone.utc,
        ),
    }

    state = {
        "patient_id": 3,
        "selected_appointment": selected,
    }

    appointment_service.sessions[session_id] = state

    result = appointment_service._confirm_cancellation(
        session_id,
        state,
        "No",
    )

    appointment_service.appointment_service.cancel_appointment.assert_not_called()

    assert session_id not in appointment_service.sessions
    assert "not been cancelled" in result["answer"].lower()
    assert result["status"] == "completed"


def test_confirmed_cancellation_calls_database(
    appointment_service,
):
    session_id = "test-session"

    selected = {
        "appointment_id": 4,
        "status": "confirmed",
        "appointment_time_ist": datetime(
            2027, 1, 7, 10, 30,
            tzinfo=timezone.utc,
        ),
    }

    state = {
        "patient_id": 3,
        "selected_appointment": selected,
    }

    appointment_service.sessions[session_id] = state
    appointment_service.appointment_service.cancel_appointment.return_value = True

    result = appointment_service._confirm_cancellation(
        session_id,
        state,
        "Yes",
    )

    appointment_service.appointment_service.cancel_appointment.assert_called_once_with(
        appointment_id=4,
        patient_id=3,
    )

    assert session_id not in appointment_service.sessions
    assert result["status"] == "completed"
    assert "successfully cancelled" in result["answer"].lower()


def test_pending_request_is_withdrawn_with_correct_message(
    appointment_service,
):
    session_id = "pending-withdrawal-test"

    selected = {
        "appointment_id": 10,
        "status": "pending",
        "appointment_time_ist": datetime(
            2027, 1, 7, 10, 30,
            tzinfo=timezone.utc,
        ),
    }

    state = {
        "patient_id": 3,
        "selected_appointment": selected,
    }

    appointment_service.sessions[session_id] = state
    appointment_service.appointment_service.cancel_appointment.return_value = True

    result = appointment_service._confirm_cancellation(
        session_id,
        state,
        "Yes",
    )

    appointment_service.appointment_service.cancel_appointment.assert_called_once_with(
        appointment_id=10,
        patient_id=3,
    )

    assert result["status"] == "completed"
    assert "successfully withdrawn" in result["answer"].lower()
    assert "not a confirmed appointment" in result["answer"].lower()
    assert "successfully cancelled" not in result["answer"].lower()
    assert session_id not in appointment_service.sessions


def test_database_failure_does_not_claim_success(
    appointment_service,
):
    session_id = "test-session"

    selected = {
        "appointment_id": 4,
        "appointment_time_ist": datetime(
            2027, 1, 7, 10, 30,
            tzinfo=timezone.utc,
        ),
    }

    state = {
        "patient_id": 3,
        "selected_appointment": selected,
    }

    appointment_service.sessions[session_id] = state
    appointment_service.appointment_service.cancel_appointment.return_value = False

    result = appointment_service._confirm_cancellation(
        session_id,
        state,
        "Yes",
    )

    assert result["status"] == "failed"
    assert "successfully cancelled" not in result["answer"].lower()
