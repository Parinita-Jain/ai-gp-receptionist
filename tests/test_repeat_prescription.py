
from unittest.mock import MagicMock

import pytest

from app.services.conversation_service import ConversationService


@pytest.fixture
def service():
    appointment_service = MagicMock()

    appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP045",
            "patient_name": "Voice Test Patient",
            "phone_number": "9890890890",
        }
    ]

    return ConversationService(
        retrieval_service=MagicMock(),
        llm_service=MagicMock(),
        appointment_service=appointment_service,
    )


def start_and_verify(service, session_id="test-001"):
    service._process_repeat_prescription(
        session_id, "I need a repeat prescription"
    )
    service._process_repeat_prescription(
        session_id, "Voice Test Patient"
    )
    return service._process_repeat_prescription(
        session_id, "9890 890 890"
    )


def test_repeat_prescription_verifies_registered_patient(service):
    result = start_and_verify(service)

    assert "verified" in result["answer"].lower()
    assert result["status"] == "collecting_repeat_prescription"

    service.appointment_service.find_patients_by_phone.assert_called_once_with(
        "9890890890"
    )


def test_repeat_prescription_rejects_unknown_patient(service):
    service.appointment_service.find_patients_by_phone.return_value = []

    result = start_and_verify(service)

    assert result["status"] == "verification_failed"
    assert "couldn't uniquely verify" in result["answer"].lower()
    assert "test-001" not in service.repeat_prescription_sessions


def test_repeat_prescription_rejects_wrong_name(service):
    service._process_repeat_prescription(
        "test-002", "I need a repeat prescription"
    )
    service._process_repeat_prescription(
        "test-002", "Different Person"
    )

    result = service._process_repeat_prescription(
        "test-002", "9890890890"
    )

    assert result["status"] == "verification_failed"


def test_repeat_prescription_handles_shared_mobile_by_name(service):
    service.appointment_service.find_patients_by_phone.return_value = [
        {
            "patient_id": "DRGP045",
            "patient_name": "Voice Test Patient",
            "phone_number": "9890890890",
        },
        {
            "patient_id": "DRGP046",
            "patient_name": "Ananya Test",
            "phone_number": "9890890890",
        },
    ]

    service._process_repeat_prescription(
        "test-003", "I need a repeat prescription"
    )
    service._process_repeat_prescription(
        "test-003", "Ananya Test"
    )

    result = service._process_repeat_prescription(
        "test-003", "9890890890"
    )

    assert result["status"] == "collecting_repeat_prescription"
    assert "verified" in result["answer"].lower()
    assert (
        service.repeat_prescription_sessions["test-003"]["patient_id"]
        == "DRGP046"
    )


def test_repeat_prescription_rejects_invalid_mobile(service):
    service._process_repeat_prescription(
        "test-004", "I need a repeat prescription"
    )
    service._process_repeat_prescription(
        "test-004", "Voice Test Patient"
    )

    result = service._process_repeat_prescription(
        "test-004", "12345"
    )

    assert "doesn't appear valid" in result["answer"].lower()
    assert result["status"] == "collecting_repeat_prescription"
    service.appointment_service.find_patients_by_phone.assert_not_called()


def test_repeat_prescription_accepts_natural_confirmation(service):
    result = start_and_verify(service, "test-005")

    assert result["status"] == "collecting_repeat_prescription"

    service._process_repeat_prescription(
        "test-005", "Amlodipine 5 mg"
    )

    result = service._process_repeat_prescription(
        "test-005", "Yes, that's correct."
    )

    assert result["status"] == "completed"
    assert "not been sent" in result["answer"].lower()


def test_repeat_prescription_accepts_medication_correction(service):
    start_and_verify(service, "test-006")

    service._process_repeat_prescription(
        "test-006", "Dipine 5 mg"
    )

    result = service._process_repeat_prescription(
        "test-006", "No, it's Amlodipine 5 mg"
    )

    assert result["status"] == "collecting_repeat_prescription"
    assert "Amlodipine 5 mg" in result["answer"]

    result = service._process_repeat_prescription(
        "test-006", "Yes, correct"
    )

    assert result["status"] == "completed"
    assert "Amlodipine 5 mg" in result["answer"]


def test_repeat_prescription_can_be_cancelled(service):
    service._process_repeat_prescription(
        "test-007", "I need a repeat prescription"
    )

    result = service._process_repeat_prescription(
        "test-007", "Cancel it"
    )

    assert result["status"] == "completed"
    assert "test-007" not in service.repeat_prescription_sessions


def test_repeat_prescription_does_not_create_patient(service):
    start_and_verify(service, "test-008")

    service._process_repeat_prescription(
        "test-008", "Amlodipine 5 mg"
    )

    service._process_repeat_prescription(
        "test-008", "Yes"
    )

    service.appointment_service.create_request.assert_not_called()

def test_repeat_prescription_accepts_name_with_trailing_punctuation(service):
    service._process_repeat_prescription(
        "test-009", "I need a repeat prescription"
    )

    service._process_repeat_prescription(
        "test-009", "Voice Test Patient."
    )

    result = service._process_repeat_prescription(
        "test-009", "9890890890"
    )

    assert result["status"] == "collecting_repeat_prescription"
    assert "verified" in result["answer"].lower()


@pytest.mark.parametrize(
    "phone_input",
    [
        "My mobile number is 9890 890 890.",
        "my mobile number is 9890890890.",
        "My registered number is 9890890890",
    ],
)
def test_repeat_prescription_extracts_phone_from_sentence(
    service, phone_input
):
    service._process_repeat_prescription(
        "test-010", "I need a repeat prescription"
    )

    service._process_repeat_prescription(
        "test-010", "Voice Test Patient"
    )

    result = service._process_repeat_prescription(
        "test-010", phone_input
    )

    assert result["status"] == "collecting_repeat_prescription"
    assert "verified" in result["answer"].lower()

    service.appointment_service.find_patients_by_phone.assert_called_once_with(
        "9890890890"
    )