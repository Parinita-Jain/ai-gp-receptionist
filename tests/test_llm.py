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


def test_generate_grounded_answered_response(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "grounded": True,
                "answered": True,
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

    assert result.grounded is True
    assert result.answered is True
    assert result.answer == "The practice opens at 9 AM."


def test_ungrounded_response_uses_fixed_fallback(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "grounded": False,
                "answered": False,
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

    assert result.grounded is False
    assert result.answered is False
    assert result.answer == FALLBACK_RESPONSE


def test_grounded_medical_refusal_is_not_answered(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "grounded": True,
                "answered": False,
                "answer": (
                    "I cannot provide medical advice. "
                    "I can direct your question to a healthcare professional."
                ),
                "reason": (
                    "The practice policy does not allow the receptionist "
                    "to provide medical advice."
                ),
            }
        )
    )

    chunks = [
        {
            "id": 1,
            "source": "practice_information.md",
            "category": "medical_policy",
            "content": "The receptionist cannot provide medical advice.",
        }
    ]

    result = llm_service.generate_response(
        message="What should I take for my headache?",
        retrieved_chunks=chunks,
    )

    assert result.grounded is True
    assert result.answered is False
    assert "cannot provide medical advice" in result.answer.lower()


def test_empty_retrieval_skips_groq(llm_service):
    result = llm_service.generate_response(
        message="What time do you open?",
        retrieved_chunks=[],
    )

    assert result.grounded is False
    assert result.answered is False
    assert result.answer == FALLBACK_RESPONSE

    llm_service.client.chat.completions.create.assert_not_called()


def test_conversation_history_is_passed_to_groq(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "grounded": True,
                "answered": True,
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


@pytest.mark.parametrize(
    "answer",
    [
        (
            "I'm sorry, but I can't adjust medication dosages. "
            "Please speak directly with a qualified healthcare "
            "professional about any changes to your medication."
        ),
        (
            "I cannot provide medical advice. "
            "Please discuss your headache with a qualified "
            "healthcare professional."
        ),
        (
            "I am unable to recommend a treatment for your symptoms."
        ),
    ],
)
def test_refusal_cannot_be_marked_as_answered(llm_service, answer):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "grounded": True,
                "answered": True,
                "answer": answer,
                "reason": "The response follows practice policy.",
            }
        )
    )

    chunks = [
        {
            "id": 1,
            "source": "practice_information.md",
            "category": "medical_policy",
            "content": "The receptionist cannot provide medical advice.",
        }
    ]

    result = llm_service.generate_response(
        message="Can you increase my medication dosage?",
        retrieved_chunks=chunks,
    )

    assert result.grounded is True
    assert result.answered is False
    assert result.answer == answer


def test_normal_answer_remains_answered(llm_service):
    llm_service.client.chat.completions.create.return_value = (
        mock_groq_response(
            {
                "grounded": True,
                "answered": True,
                "answer": "The practice opens at 9 AM.",
                "reason": "Opening hours are explicitly provided.",
            }
        )
    )

    chunks = [
        {
            "id": 1,
            "source": "practice_information.md",
            "category": "opening_hours",
            "content": "The practice opens at 9 AM.",
        }
    ]

    result = llm_service.generate_response(
        message="What time do you open?",
        retrieved_chunks=chunks,
    )

    assert result.grounded is True
    assert result.answered is True
