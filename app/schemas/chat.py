from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request body for a receptionist conversation."""

    session_id: str = Field(
        min_length=1,
        max_length=100,
    )

    message: str = Field(
        min_length=1,
        max_length=2000,
    )


class SourceReference(BaseModel):
    """Knowledge-base source used to generate a response."""

    id: int
    source: str
    category: str
    similarity: float


class ChatResponse(BaseModel):
    """Response returned by the receptionist API."""

    session_id: str
    answer: str
    grounded: bool | None
    answered: bool | None
    reason: str

    status: Literal[
        "completed",
        "emergency",
        "collecting_repeat_prescription",
        "collecting_cancellation",
        "verification_required",
        "verification_failed",
        "failed",
    ]

    sources: list[SourceReference] = Field(default_factory=list)

    expected_input: Literal[
        "none",
        "name",
        "phone",
        "date_time",
        "reason",
        "confirmation",
        "patient_type",
        "patient_id_or_mobile",
        "patient_selection",
        "full_name",
        "mobile_number",
        "appointment_selection",
        "cancellation_confirmation",
    ] = "none"