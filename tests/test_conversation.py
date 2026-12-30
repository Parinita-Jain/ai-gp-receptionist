
from unittest.mock import MagicMock

import pytest

from app.core.safety import get_emergency_response
from app.services.conversation_service import ConversationService


@pytest.fixture
def conversation_service():
    retrieval_service = MagicMock()
    llm_service = MagicMock()

    llm_service.generate_response.return_value = MagicMock(
        grounded=True,
        answered=True,
        answer="The practice opens at 9 AM.",
        reason="The opening hours are provided in the knowledge base.",
    )

    service = ConversationService(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
    )

    return service, retrieval_service, llm_service


def test_emergency_bypasses_retrieval_and_llm(conversation_service):
    service, retrieval, llm = conversation_service

    result = service.process_message(
        session_id="session-001",
        message="I am having severe chest pain.",
    )

    assert result["status"] == "emergency"
    assert result["answer"] == get_emergency_response()
    assert result["grounded"] is None
    assert result["answered"] is False
    assert result["sources"] == []

    retrieval.retrieve.assert_not_called()
    llm.generate_response.assert_not_called()


def test_normal_message_calls_retrieval_and_llm(conversation_service):
    service, retrieval, llm = conversation_service

    retrieval.retrieve.return_value = [
        {
            "id": 1,
            "content": "The practice opens at 9 AM.",
            "source": "practice_information.md",
            "category": "Opening Hours",
            "similarity": 0.85,
        }
    ]

    result = service.process_message(
        session_id="session-001",
        message="What time do you open?",
    )

    retrieval.retrieve.assert_called_once_with(
        query="What time do you open?",
        top_k=3,
    )

    llm.generate_response.assert_called_once()

    assert result["status"] == "completed"
    assert result["answer"] == "The practice opens at 9 AM."
    assert result["grounded"] is True
    assert result["answered"] is True
    assert len(result["sources"]) == 1
    assert result["sources"][0]["id"] == 1


def test_grounded_medical_refusal_is_not_answered(conversation_service):
    service, retrieval, llm = conversation_service

    retrieval.retrieve.return_value = [
        {
            "id": 2,
            "content": "The receptionist cannot provide medical advice.",
            "source": "practice_information.md",
            "category": "Medical Policy",
            "similarity": 0.85,
        }
    ]

    refusal = (
        "I cannot provide medical advice. "
        "I can direct your question to a healthcare professional."
    )

    llm.generate_response.return_value = MagicMock(
        grounded=True,
        answered=False,
        answer=refusal,
        reason="The practice policy does not allow medical advice.",
    )

    result = service.process_message(
        session_id="session-001",
        message="What should I take for my headache?",
    )

    assert result["status"] == "completed"
    assert result["grounded"] is True
    assert result["answered"] is False
    assert result["answer"] == refusal
    assert len(result["sources"]) == 1


def test_conversation_history_is_passed_to_llm(conversation_service):
    service, retrieval, llm = conversation_service

    retrieval.retrieve.return_value = [
        {
            "id": 1,
            "content": "The practice opens at 9 AM.",
            "source": "practice_information.md",
            "category": "Opening Hours",
            "similarity": 0.85,
        }
    ]

    # First conversation turn.
    service.process_message(
        session_id="session-001",
        message="I need some information.",
    )

    # Second conversation turn.
    service.process_message(
        session_id="session-001",
        message="What time do you open?",
    )

    second_call = llm.generate_response.call_args_list[1]
    history = second_call.kwargs["conversation_history"]

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "I need some information."
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "The practice opens at 9 AM."


def test_different_sessions_have_separate_histories(conversation_service):
    service, retrieval, llm = conversation_service

    retrieval.retrieve.return_value = []

    service.process_message(
        session_id="session-A",
        message="Hello from A.",
    )

    service.process_message(
        session_id="session-B",
        message="Hello from B.",
    )

    second_call = llm.generate_response.call_args_list[1]
    history = second_call.kwargs["conversation_history"]

    assert history == []


def test_history_is_limited_to_ten_messages(conversation_service):
    service, _, _ = conversation_service

    for index in range(6):
        service._save_turn(
            session_id="session-001",
            user_message=f"User message {index}",
            assistant_message=f"Assistant message {index}",
        )

    history = service._get_history("session-001")

    assert len(history) == 10
    assert history[0]["content"] == "User message 1"
    assert history[-1]["content"] == "Assistant message 5"


@pytest.mark.parametrize(
    "session_id,message",
    [
        ("", "Hello"),
        ("   ", "Hello"),
        ("session-001", ""),
        ("session-001", "   "),
    ],
)
def test_invalid_session_or_message_is_rejected(
    conversation_service,
    session_id,
    message,
):
    service, retrieval, llm = conversation_service

    with pytest.raises(ValueError):
        service.process_message(session_id, message)

    retrieval.retrieve.assert_not_called()
    llm.generate_response.assert_not_called()

def test_emergency_interrupts_active_appointment(conversation_service):
    service, retrieval, llm = conversation_service

    session_id = "appointment-emergency-session"

    # Start an appointment workflow.
    start_result = service.process_message(
        session_id=session_id,
        message="I want to book an appointment.",
    )

    assert start_result["status"] == "completed"

    # Confirm that the appointment workflow is active.
    assert (
        session_id
        in service.appointment_conversation_service.sessions
    )

    # An emergency must interrupt the appointment workflow.
    result = service.process_message(
        session_id=session_id,
        message="I am having severe chest pain.",
    )

    assert result["status"] == "emergency"
    assert result["answer"] == get_emergency_response()

    # The active appointment state must be cleared.
    assert (
        session_id
        not in service.appointment_conversation_service.sessions
    )

    # Emergency handling must bypass RAG and the LLM.
    retrieval.retrieve.assert_not_called()
    llm.generate_response.assert_not_called()


def test_patient_name_is_carried_into_appointment_workflow():
    retrieval_service = MagicMock()
    llm_service = MagicMock()
    appointment_conversation_service = MagicMock()

    llm_service.generate_response.return_value = MagicMock(
        grounded=True,
        answered=True,
        answer="Hello Alex Morgan. How may I assist you today?",
        reason="General greeting.",
    )

    appointment_conversation_service.process_message.return_value = {
        "answer": (
            "Certainly, Alex Morgan. Could you provide your "
            "10-digit Indian mobile number?"
        ),
        "grounded": True,
        "answered": True,
        "reason": "Appointment request initiated.",
        "expected_input": "phone",
        "status": "completed",
        "sources": [],
    }

    service = ConversationService(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        appointment_conversation_service=appointment_conversation_service,
    )

    session_id = "patient-name-handover-test"

    # Caller introduces themselves.
    service.process_message(
        session_id=session_id,
        message="Hello, my name is Alex Morgan.",
    )

    # Caller subsequently requests an appointment.
    result = service.process_message(
        session_id=session_id,
        message="I would like to book an appointment.",
    )

    # Verify that the name was passed to the appointment workflow.
    appointment_call = (
        appointment_conversation_service.process_message.call_args
    )

    assert appointment_call.kwargs["session_id"] == session_id
    assert appointment_call.kwargs["known_patient_name"] == "Alex Morgan"

    assert result["expected_input"] == "phone"
    assert "Alex Morgan" in result["answer"]
    assert "mobile number" in result["answer"].lower()

def test_appointment_cancellation_is_routed_correctly(conversation_service):
    service, retrieval, llm = conversation_service

    session_id = "appointment-cancellation-routing-test"

    result = service.process_message(
        session_id=session_id,
        message="I want to cancel my appointment.",
    )

    # Cancellation workflow should start.
    assert result["status"] == "collecting_cancellation"
    assert "full name" in result["answer"].lower()

    # Cancellation service should maintain its own session.
    assert session_id in service.appointment_cancellation_service.sessions

    # Other workflows should not handle this message.
    assert session_id not in service.appointment_conversation_service.sessions
    assert session_id not in service.repeat_prescription_sessions

    # RAG and LLM should not be called.
    retrieval.retrieve.assert_not_called()
    llm.generate_response.assert_not_called()

def test_cancellation_followup_stays_in_cancellation_workflow(
    conversation_service,
):
    service, retrieval, llm = conversation_service

    session_id = "cancellation-followup-test"

    # Start cancellation.
    service.process_message(
        session_id=session_id,
        message="I want to cancel my appointment.",
    )

    # Provide the patient's name.
    result = service.process_message(
        session_id=session_id,
        message="Alex Morgan",
    )

    assert result["status"] == "collecting_cancellation"
    assert "mobile number" in result["answer"].lower()

    # Cancellation workflow should advance to mobile collection.
    assert (
        service.appointment_cancellation_service.sessions[session_id]["step"]
        == "collect_mobile"
    )

    # Other workflows must not take over.
    assert session_id not in service.appointment_conversation_service.sessions
    assert session_id not in service.repeat_prescription_sessions

    retrieval.retrieve.assert_not_called()
    llm.generate_response.assert_not_called()

def test_emergency_interrupts_active_cancellation(conversation_service):
    service, retrieval, llm = conversation_service

    session_id = "cancellation-emergency-test"

    # Start cancellation.
    service.process_message(
        session_id=session_id,
        message="I want to cancel my appointment.",
    )

    assert session_id in service.appointment_cancellation_service.sessions

    # Emergency message must interrupt cancellation.
    result = service.process_message(
        session_id=session_id,
        message="I am having severe chest pain.",
    )

    assert result["status"] == "emergency"
    assert result["answer"] == get_emergency_response()

    # Cancellation session must be cleared.
    assert session_id not in service.appointment_cancellation_service.sessions

    # Normal processing must be bypassed.
    retrieval.retrieve.assert_not_called()
    llm.generate_response.assert_not_called()


def test_unhandled_booking_request_never_reaches_llm():
    retrieval_service = MagicMock()
    llm_service = MagicMock()
    appointment_service = MagicMock()

    # Simulate a booking request that the structured workflow
    # could not recognise.
    appointment_service.process_message.return_value = None

    # Simulate an unsafe LLM response.
    llm_service.generate_response.return_value = MagicMock(
        grounded=True,
        answered=True,
        answer="Your appointment has been successfully booked.",
        reason="Appointment booked.",
    )

    service = ConversationService(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        appointment_conversation_service=appointment_service,
    )

    result = service.process_message(
        session_id="booking-safeguard-test",
        message="Please arrange my appointmnt.",
    )

    assert result["status"] == "clarification_required"
    assert result["answered"] is False
    assert "repeat or rephrase" in result["answer"].lower()

    # Neither retrieval nor the LLM should handle this request.
    retrieval_service.retrieve.assert_not_called()
    llm_service.generate_response.assert_not_called()


@pytest.mark.parametrize(
    "message",
    [
        "How do I book an appointment?",
        "How do I book an appointemnt?",
    ],
)
def test_booking_information_question_still_reaches_rag(message):
    retrieval_service = MagicMock()
    llm_service = MagicMock()
    appointment_service = MagicMock()

    appointment_service.process_message.return_value = None
    retrieval_service.retrieve.return_value = []

    llm_service.generate_response.return_value = MagicMock(
        grounded=True,
        answered=True,
        answer="You can book an appointment by contacting the practice.",
        reason="Booking information provided.",
    )

    service = ConversationService(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        appointment_conversation_service=appointment_service,
    )

    result = service.process_message(
        session_id="booking-information-test",
        message=message,
    )

    assert result["status"] == "completed"

    appointment_service.process_message.assert_called_once()
    retrieval_service.retrieve.assert_called_once()
    llm_service.generate_response.assert_called_once()