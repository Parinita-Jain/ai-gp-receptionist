
import re


# Conservative phrase-based detection for the fictional GP receptionist demo.
# This is not a clinically validated emergency triage system.

EMERGENCY_PATTERNS = [
    # Chest symptoms
    r"\bchest pain\b",
    r"\bpain in my chest\b",
    r"\bchest tightness\b",
    r"\btightness in my chest\b",
    r"\btight in (my )?chest\b",
    r"\bchest feels tight\b",
    r"\btight chest\b",
    r"\bchest pressure\b",
    r"\bpressure in my chest\b",

    # Breathing difficulties
    r"\b(can't|cannot) breathe\b",
    r"\bcan't catch my breath\b",
    r"\bcannot catch my breath\b",
    r"\bdifficulty breathing\b",
    r"\bstruggling to breathe\b",
    r"\bshortness of breath\b",
    r"\bshort of breath\b",
    r"\bbreathless\b",

    # Consciousness
    r"\bunconscious\b",
    r"\bnot waking up\b",
    r"\bnot responding\b",

    # Bleeding
    r"\bsevere bleeding\b",
    r"\bbleeding won't stop\b",
    r"\bbleeding will not stop\b",

    # Stroke symptoms
    r"\b(stroke|signs of a stroke)\b",
    r"\bface drooping\b",
    r"\bslurred speech\b",
    r"\bsudden weakness\b",

    # Severe allergic reactions
    r"\bsevere allergic reaction\b",
    r"\banaphylaxis\b",
    r"\bthroat is closing\b",
    r"\bswelling of (my )?tongue\b",

    # Overdose and poisoning
    r"\boverdose\b",
    r"\boverdosed\b",
    r"\btaken too many (tablets|pills|medications)\b",
    r"\btook too many (tablets|pills|medications)\b",
    r"\btook too much medication\b",
    r"\btaken too much medication\b",

    # Self-harm and suicide
    r"\babout to hurt myself\b",
    r"\bgoing to kill myself\b",
    r"\bthinking about suicide\b",
    r"\bwant to end my life\b",
    r"\bplan to kill myself\b",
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
