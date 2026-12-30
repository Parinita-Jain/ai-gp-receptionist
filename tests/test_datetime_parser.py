import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from app.services.datetime_parser import DateTimeParserService


class MockGroq:
    """Mock Groq client so tests never call the real API."""

    def __init__(self, api_key):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.response_content = None
        self.call_count = 0
        self.last_request = None

    def create(self, **kwargs):
        self.call_count += 1
        self.last_request = kwargs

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
    result = parser.parse("15th December at half past eleven")

    assert result.status == "needs_clarification"
    assert result.clarification_question is not None


def test_explicit_date_and_time_should_not_call_groq(monkeypatch):
    mock_client = MockGroq(api_key="test-key")

    monkeypatch.setattr(
        "app.services.datetime_parser.Groq",
        lambda api_key: mock_client,
    )

    parser = DateTimeParserService()
    result = parser.parse("15th December 2027 at 11 AM")

    assert result.status == "parsed"
    assert result.appointment_date == "2027-12-15"
    assert result.appointment_time == "11:00"
    assert mock_client.call_count == 0


@pytest.mark.parametrize(
    "message",
    [
        "32nd December 2027 at 11 AM",
        "30th February 2027 at 11 AM",
        "15th December 2027 at 13 PM",
        "15th December 2027 at 11:75 AM",
        "15th December 2027 at 11",
    ],
)
def test_deterministic_parser_rejects_invalid_or_ambiguous_input(
    monkeypatch,
    message,
):
    mock_client = MockGroq(api_key="test-key")

    monkeypatch.setattr(
        "app.services.datetime_parser.Groq",
        lambda api_key: mock_client,
    )

    parser = DateTimeParserService()
    result = parser._try_deterministic_parse(message)

    assert result is None
    assert mock_client.call_count == 0


@pytest.mark.parametrize(
    "message, expected_date, expected_time",
    [
        ("15 Dec 2027 at 11 AM", "2027-12-15", "11:00"),
        ("15 December 2027 at 11:30 AM", "2027-12-15", "11:30"),
        ("15/12/2027 at 11 AM", "2027-12-15", "11:00"),
        ("15-12-2027 at 3 PM", "2027-12-15", "15:00"),
    ],
)
def test_deterministic_parser_supports_common_date_formats(
    monkeypatch,
    message,
    expected_date,
    expected_time,
):
    mock_client = MockGroq(api_key="test-key")

    monkeypatch.setattr(
        "app.services.datetime_parser.Groq",
        lambda api_key: mock_client,
    )

    parser = DateTimeParserService()
    result = parser.parse(message)

    assert result.status == "parsed"
    assert result.appointment_date == expected_date
    assert result.appointment_time == expected_time
    assert mock_client.call_count == 0


def test_parser_uses_groq_when_previous_context_exists():
    mock_client = MockGroq(api_key="test-key")

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    mock_client.response_content = json.dumps({
        "status": "parsed",
        "appointment_date": "2027-12-15",
        "appointment_time": "15:00",
        "clarification_question": None,
    })

    result = parser.parse(
        message="Actually, make that 3 PM",
        previous_date="2027-12-15",
        previous_time="10:00",
        previous_expression="15th December 2027 at 10 AM",
    )

    assert result.status == "parsed"
    assert result.appointment_date == "2027-12-15"
    assert result.appointment_time == "15:00"
    assert mock_client.call_count == 1


def test_parser_handles_tomorrow_without_groq():
    mock_client = MockGroq(api_key="test-key")

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    result = parser.parse("tomorrow at 10 AM")

    expected_date = (
        datetime.now(ZoneInfo("Asia/Kolkata")).date()
        + timedelta(days=1)
    )

    assert result.status == "parsed"
    assert result.appointment_date == expected_date.strftime("%Y-%m-%d")
    assert result.appointment_time == "10:00"
    assert mock_client.call_count == 0


def test_parser_handles_day_after_tomorrow_without_groq():
    mock_client = MockGroq(api_key="test-key")

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    result = parser.parse("day after tomorrow at 3:30 PM")

    expected_date = (
        datetime.now(ZoneInfo("Asia/Kolkata")).date()
        + timedelta(days=2)
    )

    assert result.status == "parsed"
    assert result.appointment_date == expected_date.strftime("%Y-%m-%d")
    assert result.appointment_time == "15:30"
    assert mock_client.call_count == 0


@pytest.mark.parametrize(
    "expression, expected_days",
    [
        ("this Friday at 10 AM", "this"),
        ("coming Wednesday at 11:30 AM", "coming"),
        ("next Monday at 2 PM", "next"),
    ],
)
def test_parser_handles_weekday_expressions(
    expression,
    expected_days,
):
    mock_client = MockGroq(api_key="test-key")

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    result = parser.parse(expression)

    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    weekday_name = expression.split()[1]
    target_weekday = {
        "Monday": 0,
        "Wednesday": 2,
        "Friday": 4,
    }[weekday_name.capitalize()]

    days_ahead = (target_weekday - today.weekday()) % 7

    if expected_days in ("next", "coming") and days_ahead == 0:
        days_ahead = 7

    expected_date = today + timedelta(days=days_ahead)

    expected_time = {
        "this Friday at 10 AM": "10:00",
        "coming Wednesday at 11:30 AM": "11:30",
        "next Monday at 2 PM": "14:00",
    }[expression]

    assert result.status == "parsed"
    assert result.appointment_date == expected_date.strftime("%Y-%m-%d")
    assert result.appointment_time == expected_time
    assert mock_client.call_count == 0


@pytest.mark.parametrize(
    "expression, weekday_name",
    [
        ("Next Friday around 3 PM", "Friday"),
        ("Next Friday between 10 and 11", "Friday"),
        ("Coming Wednesday around 2 PM", "Wednesday"),
        ("Next Friday", "Friday"),
    ],
)
def test_parser_resolves_weekday_with_ambiguous_or_missing_time(
    expression,
    weekday_name,
):
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(expression)

    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    weekday_numbers = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
    }

    target_weekday = weekday_numbers[weekday_name]

    days_ahead = (target_weekday - today.weekday()) % 7

    if expression.lower().startswith("next") and days_ahead == 0:
        days_ahead = 7

    expected_date = today + timedelta(days=days_ahead)

    assert result is not None
    assert result.status == "needs_clarification"
    assert result.appointment_date == expected_date.strftime("%Y-%m-%d")
    assert result.appointment_time is None
    assert result.clarification_question is not None


@pytest.mark.parametrize(
    "expression, expected_time",
    [
        ("15th December at 11 AM", "11:00"),
        ("3rd January at 10:30 AM", "10:30"),
        ("December 15 at 2 PM", "14:00"),
        ("Dec 3 at 10:30 AM", "10:30"),
    ],
)
def test_parser_handles_dates_without_year(
    expression,
    expected_time,
):
    mock_client = MockGroq(api_key="test-key")

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    result = parser.parse(expression)

    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    assert result.status == "parsed"
    assert result.appointment_time == expected_time
    assert datetime.strptime(
        result.appointment_date,
        "%Y-%m-%d",
    ).date() >= today
    assert mock_client.call_count == 0


@pytest.mark.parametrize(
    "expression",
    [
        "15st December at 11 AM",
        "3th January at 10 AM",
        "22rd December at 2 PM",
        "11st January at 9 AM",
    ],
)
def test_parser_rejects_invalid_ordinal_suffix(expression):
    mock_client = MockGroq(api_key="test-key")

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    result = parser._try_deterministic_parse(expression)

    assert result is None


@pytest.mark.parametrize(
    "expression",
    [
        "1st December at 11 AM",
        "2nd December at 11 AM",
        "3rd December at 11 AM",
        "4th December at 11 AM",
        "11th December at 11 AM",
        "12th December at 11 AM",
        "13th December at 11 AM",
        "21st December at 11 AM",
        "22nd December at 11 AM",
        "23rd December at 11 AM",
        "31st December at 11 AM",
    ],
)
def test_parser_accepts_valid_ordinal_suffix(expression):
    mock_client = MockGroq(api_key="test-key")

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    result = parser._try_deterministic_parse(expression)

    assert result is not None
    assert result.status == "parsed"

def test_parser_handles_leap_day_without_year():
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(
        "29th February at 11 AM"
    )

    assert result is not None
    assert result.status == "parsed"

    appointment_date = datetime.strptime(
        result.appointment_date,
        "%Y-%m-%d",
    ).date()

    assert appointment_date.month == 2
    assert appointment_date.day == 29
    assert appointment_date >= datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()


def test_parser_rejects_impossible_yearless_date():
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(
        "31st April at 11 AM"
    )

    assert result is None


@pytest.mark.parametrize(
    "expression, expected_time",
    [
        (
            "15th December 2027 at half past ten in the morning",
            "10:30",
        ),
        (
            "15th December 2027 at quarter past eleven in the morning",
            "11:15",
        ),
        (
            "15th December 2027 at quarter to eleven in the morning",
            "10:45",
        ),
        (
            "15th December 2027 at quarter to four in the afternoon",
            "15:45",
        ),
        (
            "15th December 2027 at twenty past three in the afternoon",
            "15:20",
        ),
        (
            "15th December 2027 at twenty to four in the afternoon",
            "15:40",
        ),
    ],
)
def test_parser_handles_spoken_time_expressions(
    expression,
    expected_time,
):
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(expression)

    assert result is not None
    assert result.status == "parsed"
    assert result.appointment_date == "2027-12-15"
    assert result.appointment_time == expected_time

@pytest.mark.parametrize(
    "expression, expected_time",
    [
        ("15th December 2027 at quarter to twelve in the morning", "11:45"),
        ("15th December 2027 at quarter to twelve at night", "23:45"),
    ],
)
def test_parser_handles_spoken_times_near_midnight(
    expression, expected_time
):
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(expression)

    assert result is not None
    assert result.status == "parsed"
    assert result.appointment_time == expected_time


def test_parser_rejects_invalid_spoken_hour():
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(
        "15th December 2027 at half past thirteen in the morning"
    )

    assert result is None


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("3:30 in the afternoon", "15:30"),
        ("ten thirty in the morning", "10:30"),
        ("half past ten in the morning", "10:30"),
        ("quarter to eleven in the morning", "10:45"),
        ("twenty-five past three in the afternoon", "15:25"),
        ("twenty-five to four in the afternoon", "15:35"),
        ("3 in the afternoon", "15:00"),
        ("12 noon", "12:00"),
        ("12 midnight", "00:00"),
    ],
)
def test_parse_spoken_time(expression, expected):
    assert DateTimeParserService._parse_spoken_time(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "3:75 in the afternoon",
        "13 in the morning",
        "around 3 in the afternoon",
        "between 10 and 11 in the morning",
        "three thirty",
    ],
)
def test_parse_spoken_time_rejects_ambiguous_or_invalid_input(expression):
    assert DateTimeParserService._parse_spoken_time(expression) is None


def test_parser_does_not_assume_am_pm_for_spoken_time():
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(
        "15th December 2027 at half past ten"
    )

    assert result is None

@pytest.mark.parametrize(
    "expression, expected_time",
    [
        ("15th December 2027 at 12 noon", "12:00"),
        ("15th December 2027 at 12 midnight", "00:00"),
        ("15th December 2027 at noon", "12:00"),
        ("15th December 2027 at midnight", "00:00"),
    ],
)
def test_parser_handles_noon_and_midnight(
    expression, expected_time
):
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(expression)

    assert result is not None
    assert result.status == "parsed"
    assert result.appointment_date == "2027-12-15"
    assert result.appointment_time == expected_time

@pytest.mark.parametrize(
    "expression",
    [
        "15th December 2027 around 3 in the afternoon",
        "15th December 2027 at about 10 tomorrow morning",
        "15th December 2027 just after 11 AM",
        "15th December 2027 between 10 and 11 tomorrow",
    ],
)
def test_parser_does_not_silently_interpret_approximate_times(
    expression,
):
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser._try_deterministic_parse(expression)

    assert result is None


@pytest.mark.parametrize(
    "expression",
    [
        "15th December 2027 around 3 in the afternoon",
        "15th December 2027 at about 10 tomorrow morning",
        "15th December 2027 just after 11 AM",
        "15th December 2027 between 10 and 11 tomorrow",
    ],
)
def test_parser_requests_clarification_for_approximate_times(
    expression,
    monkeypatch,
):
    mock_client = MockGroq(api_key="test-key")

    mock_client.response_content = json.dumps({
        "status": "needs_clarification",
        "appointment_date": None,
        "appointment_time": None,
        "clarification_question": (
            "Could you please provide one exact appointment time?"
        ),
    })

    monkeypatch.setattr(
        "app.services.datetime_parser.Groq",
        lambda api_key: mock_client,
    )

    parser = DateTimeParserService()
    result = parser.parse(expression)

    assert result.status == "needs_clarification"
    assert result.appointment_time is None
    assert result.clarification_question is not None
    assert mock_client.call_count == 1

def test_parser_preserves_date_when_approximate_time_is_clarified():
    mock_client = MockGroq(api_key="test-key")
    mock_client.response_content = json.dumps({
        "status": "parsed",
        "appointment_date": "2027-12-15",
        "appointment_time": "15:30",
        "clarification_question": None,
    })

    parser = DateTimeParserService.__new__(DateTimeParserService)
    parser.client = mock_client
    parser.model = "test-model"

    result = parser.parse(
        message="3:30 PM",
        previous_date="2027-12-15",
        previous_time=None,
        previous_expression=(
            "15th December 2027 around 3 in the afternoon"
        ),
        previous_clarification_question=(
            "Could you please provide one exact appointment time?"
        ),
    )

    assert result.status == "parsed"
    assert result.appointment_date == "2027-12-15"
    assert result.appointment_time == "15:30"
    assert mock_client.call_count == 1

@pytest.mark.parametrize(
    "expression, expected_time",
    [
        ("tomorrow at 11:00 a.m.", "11:00"),
        ("tomorrow 11:00 AM", "11:00"),
        ("tomorrow at 3:30 p.m.", "15:30"),
    ],
)
def test_parser_handles_tomorrow_with_am_pm_variations(
    expression,
    expected_time,
):
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser.parse(expression)

    expected_date = (
        datetime.now(ZoneInfo("Asia/Kolkata")).date()
        + timedelta(days=1)
    )

    assert result.status == "parsed"
    assert result.appointment_date == expected_date.strftime("%Y-%m-%d")
    assert result.appointment_time == expected_time

def test_coming_sunday_on_sunday_means_following_sunday():
    parser = DateTimeParserService.__new__(DateTimeParserService)

    result = parser.parse("coming Sunday at 11:00 AM")

    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    days_until_sunday = (6 - today.weekday()) % 7
    if days_until_sunday == 0:
        days_until_sunday = 7

    expected_date = today + timedelta(days=days_until_sunday)

    assert result.status == "parsed"
    assert result.appointment_date == expected_date.strftime("%Y-%m-%d")
    assert result.appointment_time == "11:00"