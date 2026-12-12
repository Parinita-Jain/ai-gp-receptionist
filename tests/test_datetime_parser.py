
import json
from types import SimpleNamespace

import pytest

from app.services.datetime_parser import DateTimeParserService


class MockGroq:
    """Mock Groq client so tests never call the real API."""

    def __init__(self, api_key):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=self.create
            )
        )
        self.response_content = None

    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=self.response_content
                    )
                )
            ]
        )


def test_parser_returns_valid_date_and_time(monkeypatch):
    mock_client = MockGroq(api_key="test-key")
    mock_client.response_content = json.dumps({
        "status": "parsed",
        "appointment_date": "2026-12-15",
        "appointment_time": "11:30",
        "clarification_question": None,
    })

    monkeypatch.setattr(
        "app.services.datetime_parser.Groq",
        lambda api_key: mock_client,
    )

    parser = DateTimeParserService()
    result = parser.parse("15th December at half past eleven")

    assert result.status == "parsed"
    assert result.appointment_date == "2026-12-15"
    assert result.appointment_time == "11:30"


def test_parser_returns_clarification_for_ambiguous_input(monkeypatch):
    mock_client = MockGroq(api_key="test-key")
    mock_client.response_content = json.dumps({
        "status": "needs_clarification",
        "appointment_date": None,
        "appointment_time": None,
        "clarification_question": "Did you mean 10 AM or 10 PM?",
    })

    monkeypatch.setattr(
        "app.services.datetime_parser.Groq",
        lambda api_key: mock_client,
    )

    parser = DateTimeParserService()
    result = parser.parse("Tomorrow at 10")

    assert result.status == "needs_clarification"
    assert result.appointment_date is None
    assert result.appointment_time is None
    assert result.clarification_question is not None


def test_parser_handles_invalid_json(monkeypatch):
    mock_client = MockGroq(api_key="test-key")
    mock_client.response_content = "This is not valid JSON"

    monkeypatch.setattr(
        "app.services.datetime_parser.Groq",
        lambda api_key: mock_client,
    )

    parser = DateTimeParserService()
    result = parser.parse("Tomorrow at 10 AM")

    assert result.status == "needs_clarification"
    assert result.clarification_question is not None
