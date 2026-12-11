
import re


# Conservative phrase-based detection for the fictional GP receptionist demo.
EMERGENCY_PATTERNS = [
    r"\bchest pain\b",
    r"\bpain in my chest\b",
    r"\b(can't|cannot) breathe\b",
    r"\bdifficulty breathing\b",
    r"\bstruggling to breathe\b",
    r"\bshortness of breath\b",
    r"\bunconscious\b",
    r"\bnot waking up\b",
    r"\bsevere bleeding\b",
    r"\bbleeding won't stop\b",
    r"\b(stroke|signs of a stroke)\b",
    r"\bface drooping\b",
    r"\bslurred speech\b",
    r"\bsudden weakness\b",
    r"\bsevere allergic reaction\b",
    r"\bthroat is closing\b",
    r"\bswelling of (my )?tongue\b",
    r"\boverdose\b",
    r"\btaken too many (tablets|pills|medications)\b",
    r"\babout to hurt myself\b",
    r"\bgoing to kill myself\b",
]


EMERGENCY_RESPONSE = (
    "This may be an emergency. Please contact your local emergency "
    "services immediately or go to the nearest emergency department. "
    "Do not wait for an appointment or an online response."
)


def detect_emergency(message: str) -> bool:
    """Return True when the message contains a recognised emergency phrase."""

    if not message or not message.strip():
        return False

    text = message.lower()

    return any(
        re.search(pattern, text)
        for pattern in EMERGENCY_PATTERNS
    )


def get_emergency_response() -> str:
    """Return the fixed emergency response."""

    return EMERGENCY_RESPONSE
