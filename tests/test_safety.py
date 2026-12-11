
import pytest

from app.core.safety import (
    detect_emergency,
    get_emergency_response,
)


@pytest.mark.parametrize(
    "message",
    [
        "I am having chest pain.",
        "I cannot breathe properly.",
        "Someone is unconscious.",
        "The bleeding won't stop.",
        "I think someone is having a stroke.",
        "My throat is closing.",
        "I may have taken an overdose.",
        "I am going to kill myself.",
    ],
)
def test_emergency_messages_are_detected(message):
    assert detect_emergency(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "I need a GP appointment.",
        "What time does the practice open?",
        "I need a repeat prescription.",
        "I want to register with the practice.",
        "Can I book an appointment tomorrow?",
    ],
)
def test_normal_messages_are_not_emergencies(message):
    assert detect_emergency(message) is False


def test_emergency_detection_is_case_insensitive():
    assert detect_emergency("I HAVE CHEST PAIN") is True


def test_empty_message_is_not_an_emergency():
    assert detect_emergency("") is False
    assert detect_emergency("   ") is False


def test_emergency_response_is_not_empty():
    assert "emergency services" in get_emergency_response().lower()
