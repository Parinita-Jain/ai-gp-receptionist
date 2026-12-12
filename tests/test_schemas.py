
import pytest
from pydantic import ValidationError

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    SourceReference,
)


def test_valid_chat_request():
    request = ChatRequest(
        session_id="session-001",
        message="What are your opening hours?",
    )

    assert request.session_id == "session-001"
    assert request.message == "What are your opening hours?"


def test_empty_session_id_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(
            session_id="",
            message="Hello",
        )


def test_empty_message_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(
            session_id="session-001",
            message="",
        )


def test_message_over_maximum_length_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(
            session_id="session-001",
            message="A" * 2001,
        )


def test_valid_source_reference():
    source = SourceReference(
        id=1,
        source="practice_information.md",
        category="opening_hours",
        similarity=0.92,
    )

    assert source.id == 1
    assert source.similarity == 0.92


def test_valid_completed_response():
    response = ChatResponse(
        session_id="session-001",
        answer="We are open Monday to Friday, 9 AM to 5 PM.",
        grounded=True,
        answered=True,
        reason="The opening hours are specified in the knowledge base.",
        status="completed",
        sources=[
            SourceReference(
                id=1,
                source="practice_information.md",
                category="opening_hours",
                similarity=0.92,
            )
        ],
    )

    assert response.status == "completed"
    assert response.grounded is True
    assert response.answered is True
    assert len(response.sources) == 1


def test_valid_grounded_medical_refusal():
    response = ChatResponse(
        session_id="session-001",
        answer="I cannot provide medical advice.",
        grounded=True,
        answered=False,
        reason="The practice policy does not allow medical advice.",
        status="completed",
        sources=[],
    )

    assert response.grounded is True
    assert response.answered is False


def test_valid_emergency_response():
    response = ChatResponse(
        session_id="session-001",
        answer="Please contact your local emergency services immediately.",
        grounded=None,
        answered=False,
        reason="Emergency phrase detected.",
        status="emergency",
        sources=[],
    )

    assert response.status == "emergency"
    assert response.grounded is None
    assert response.answered is False


def test_invalid_response_status_rejected():
    with pytest.raises(ValidationError):
        ChatResponse.model_validate(
            {
                "session_id": "session-001",
                "answer": "Hello",
                "grounded": True,
                "answered": True,
                "reason": "Test",
                "status": "pending",
                "sources": [],
            }
        )
