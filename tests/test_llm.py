
import json
from unittest.mock import MagicMock, patch

import pytest

from app.services.llm_service import (
    FALLBACK_RESPONSE,
    LLMService,
)


@pytest.fixture
def llm_service():
    with patch("app.services.llm_service.Groq"):
        return LLMService()


def mock_groq_response(data):
    response = MagicMock()
    response.choices[0].message.content = json.dumps(data)
    return response


def test_generate_supported_response(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "supported": True,
                "answer": "The practice opens at 9 AM.",
                "reason": "Opening hours are explicitly provided.",
            }
        )
    )

    chunks = [
        {
            "id": 1,
            "source": "practice_information.md",
            "category": "practice_information",
            "content": "The practice opens at 9 AM.",
        }
    ]

    result = llm_service.generate_response(
        message="What time do you open?",
        retrieved_chunks=chunks,
    )

    assert result.supported is True
    assert result.answer == "The practice opens at 9 AM."


def test_unsupported_response_uses_fixed_fallback(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "supported": False,
                "answer": "I don't know.",
                "reason": "The context does not contain this information.",
            }
        )
    )

    chunks = [
        {
            "id": 1,
            "source": "practice_information.md",
            "category": "practice_information",
            "content": "The practice opens at 9 AM.",
        }
    ]

    result = llm_service.generate_response(
        message="Who is the lead GP?",
        retrieved_chunks=chunks,
    )

    assert result.supported is False
    assert result.answer == FALLBACK_RESPONSE


def test_empty_retrieval_skips_groq(llm_service):
    result = llm_service.generate_response(
        message="What time do you open?",
        retrieved_chunks=[],
    )

    assert result.supported is False
    assert result.answer == FALLBACK_RESPONSE

    llm_service.client.chat.completions.create.assert_not_called()


def test_conversation_history_is_passed_to_groq(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "supported": True,
                "answer": "We open at 9 AM.",
                "reason": "Opening hours are provided.",
            }
        )
    )

    history = [
        {"role": "user", "content": "I need an appointment."},
        {"role": "assistant", "content": "What date do you prefer?"},
    ]

    chunks = [
        {
            "id": 1,
            "source": "practice_information.md",
            "category": "practice_information",
            "content": "The practice opens at 9 AM.",
        }
    ]

    llm_service.generate_response(
        message="What time do you open?",
        retrieved_chunks=chunks,
        conversation_history=history,
    )

    call_messages = (
        llm_service.client.chat.completions.create.call_args.kwargs[
            "messages"
        ]
    )

    assert history[0] in call_messages
    assert history[1] in call_messages


def test_empty_user_message_is_rejected(llm_service):
    with pytest.raises(ValueError):
        llm_service.generate_response(
            message="   ",
            retrieved_chunks=[],
        )


def test_invalid_groq_json_is_rejected(llm_service):
    response = MagicMock()
    response.choices[0].message.content = "This is not JSON"

    llm_service.client.chat.completions.create.return_value = response

    chunks = [
        {
            "id": 1,
            "source": "practice_information.md",
            "category": "practice_information",
            "content": "The practice opens at 9 AM.",
        }
    ]

    with pytest.raises(RuntimeError, match="invalid structured response"):
        llm_service.generate_response(
            message="What time do you open?",
            retrieved_chunks=chunks,
        )
