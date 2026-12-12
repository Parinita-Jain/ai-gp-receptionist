
import pytest

from app.core.safety import (
    detect_emergency,
    get_emergency_response,
)


@pytest.mark.parametrize(
    "message",
    [
        # Existing emergency cases
        "I am having chest pain.",
        "I cannot breathe properly.",
        "Someone is unconscious.",
        "The bleeding won't stop.",
        "I think someone is having a stroke.",
        "My throat is closing.",
        "I may have taken an overdose.",
        "I am going to kill myself.",

        # Additional chest symptoms
        "I feel a bit tight in my chest.",
        "My chest feels tight.",
        "I have chest pressure.",
        "I feel pressure in my chest.",

        # Additional breathing symptoms
        "I can't catch my breath.",
        "I am feeling breathless.",
        "I am short of breath.",

        # Additional consciousness symptoms
        "Someone is not responding.",

        # Additional allergic reaction symptoms
        "I am experiencing anaphylaxis.",

        # Additional overdose symptoms
        "I accidentally took too many tablets.",
        "I took too much medication.",

        # Additional self-harm and suicide symptoms
        "I am thinking about suicide.",
        "I want to end my life.",
        "I have a plan to kill myself.",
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
        "Can I get antibiotics without seeing the doctor?",
        "What is the practice email address?",
        "I have a mild headache.",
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
