import re
import json
import logging
from datetime import datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from groq import Groq
from pydantic import BaseModel, Field, ValidationError

from app.config import settings


logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")


class DateTimeParseResult(BaseModel):
    """Structured result returned by the date/time parser."""

    status: Literal[
        "parsed",
        "needs_clarification",
        "unparseable",
    ]

    appointment_date: str | None = None
    appointment_time: str | None = None

    clarification_question: str | None = None


class DateTimeParserService:
    """Interpret natural-language appointment dates and times."""

    def __init__(self):
        self.client = Groq(
            api_key=settings.GROQ_API_KEY.get_secret_value()
        )
        self.model = settings.GROQ_MODEL

    @staticmethod
    def _has_valid_ordinal_suffix(day: int, suffix: str | None) -> bool:
        """Check whether an ordinal suffix matches its day number."""

        if suffix is None:
            return True

        if 11 <= day % 100 <= 13:
            expected_suffix = "th"
        else:
            expected_suffix = {
                1: "st",
                2: "nd",
                3: "rd",
            }.get(day % 10, "th")

        return suffix.lower() == expected_suffix

    @staticmethod
    def _parse_spoken_time(
            expression: str,
        ) -> str | None:
            """Convert an unambiguous spoken time into HH:MM."""

            text = expression.strip().lower()

            # Handle noon and midnight explicitly.
            if re.fullmatch(r"(?:12\s*)?noon", text):
                return "12:00"

            if re.fullmatch(r"(?:12\s*)?midnight", text):
                return "00:00"

            # Identify AM/PM from the time-of-day expression.
            period = None

            period_patterns = {
                "AM": r"\b(?:in the )?morning\b|\bAM\b",
                "PM": (
                    r"\b(?:in the )?afternoon\b|"
                    r"\b(?:in the )?evening\b|"
                    r"\b(?:at )?night\b|"
                    r"\bPM\b"
                ),
            }

            for candidate_period, pattern in period_patterns.items():
                if re.search(pattern, text, re.IGNORECASE):
                    period = candidate_period
                    text = re.sub(
                        pattern,
                        "",
                        text,
                        flags=re.IGNORECASE,
                    )
                    break

            if period is None:
                return None

            text = re.sub(r"\bat\b", "", text)
            text = re.sub(r"\s+", " ", text).strip()

            hour_words = {
                "one": 1,
                "two": 2,
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
                "ten": 10,
                "eleven": 11,
                "twelve": 12,
            }

            minute_words = {
                "five": 5,
                "ten": 10,
                "fifteen": 15,
                "twenty": 20,
                "twenty-five": 25,
                "thirty": 30,
                "forty": 40,
                "forty-five": 45,
                "fifty": 50,
                "fifty-five": 55,
            }

            # Match the entire expression, not just a substring.
            match = re.fullmatch(
                r"(?:(?P<relative_minutes>"
                r"half|quarter|five|ten|fifteen|twenty|twenty-five)"
                r"\s+(?P<direction>past|to)\s+)?"
                r"(?P<hour>one|two|three|four|five|six|seven|"
                r"eight|nine|ten|eleven|twelve|\d{1,2})"
                r"(?::(?P<numeric_minutes>\d{2})"
                r"|\s+(?P<spoken_minutes>"
                r"five|ten|fifteen|twenty|twenty-five|"
                r"thirty|forty|forty-five|fifty|fifty-five))?",
                text,
            )

            if not match:
                return None

            hour_text = match.group("hour")
            hour = hour_words.get(hour_text)

            if hour is None:
                hour = int(hour_text)

            if not 1 <= hour <= 12:
                return None

            # Determine the minute component.
            minutes = 0

            numeric_minutes = match.group("numeric_minutes")
            spoken_minutes = match.group("spoken_minutes")
            relative_minutes = match.group("relative_minutes")

            if numeric_minutes is not None:
                minutes = int(numeric_minutes)

                if minutes > 59:
                    return None

            elif spoken_minutes is not None:
                minutes = minute_words[spoken_minutes]

            elif relative_minutes is not None:
                minutes = (
                    30 if relative_minutes == "half"
                    else 15 if relative_minutes == "quarter"
                    else minute_words[relative_minutes]
                )

                if match.group("direction") == "to":
                    hour -= 1
                    minutes = 60 - minutes

            # Convert to 24-hour time.
            if period == "AM":
                hour = 0 if hour == 12 else hour
            else:
                hour = 12 if hour == 12 else hour + 12

            return f"{hour:02d}:{minutes:02d}"


    def _try_deterministic_parse(
            self,
            message: str,
        ) -> DateTimeParseResult | None:
        """Parse explicit dates and AM/PM times without using Groq."""

        message = re.sub(
            r"\b(a|p)\s*\.?\s*m\s*\.?",
            lambda match: f"{match.group(1).upper()}M",
            message,
            flags=re.IGNORECASE,
        )

        # Handle relative dates with explicit AM/PM times.
        relative_patterns = [
            (
                r"^\s*day\s+after\s+tomorrow\s+(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$",
                2,
            ),
            (
                r"^\s*tomorrow\s+(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$",
                1,
            ),
        ]

        for pattern, days_ahead in relative_patterns:
            match = re.fullmatch(
                pattern,
                message,
                flags=re.IGNORECASE,
            )

            if not match:
                continue

            try:
                appointment_date = (
                    datetime.now(IST).date()
                    + timedelta(days=days_ahead)
                )

                time_text = (
                    f"{match.group('hour')}:"
                    f"{match.group('minute') or '00'} "
                    f"{match.group('period').upper()}"
                )

                time_value = datetime.strptime(
                    time_text,
                    "%I:%M %p",
                )

                return DateTimeParseResult(
                    status="parsed",
                    appointment_date=appointment_date.strftime("%Y-%m-%d"),
                    appointment_time=time_value.strftime("%H:%M"),
                    clarification_question=None,
                )

            except ValueError:
                return None

        # Handle weekday expressions with explicit AM/PM times.
        weekday_patterns = [
            (
                r"^\s*"
                r"(?P<weekday>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
                r"\s+(?:(?:morning|afternoon|evening|night)\s+)?"
                r"(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$",
                "upcoming",
            ),
            (
                r"^\s*next\s+"
                r"(?P<weekday>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
                r"\s+(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$",
                "next",
            ),
            (
                r"^\s*this\s+"
                r"(?P<weekday>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
                r"\s+(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$",
                "this",
            ),
            (
                r"^\s*coming\s+"
                r"(?P<weekday>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
                r"\s+(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$",
                "coming",
            ),
        ]

        weekday_numbers = {
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6,
        }

        for pattern, interpretation in weekday_patterns:
            match = re.fullmatch(
                pattern,
                message,
                flags=re.IGNORECASE,
            )

            if not match:
                continue

            try:
                now_date = datetime.now(IST).date()
                target_weekday = weekday_numbers[
                    match.group("weekday").capitalize()
                ]

                time_text = (
                    f"{match.group('hour')}:"
                    f"{match.group('minute') or '00'} "
                    f"{match.group('period').upper()}"
                )

                time_value = datetime.strptime(
                    time_text,
                    "%I:%M %p",
                )

                now = datetime.now(IST)
                now_date = now.date()

                days_ahead = (
                    target_weekday - now_date.weekday()
                ) % 7

                if interpretation in ("next", "coming") and days_ahead == 0:
                    days_ahead = 7

                # For a standalone weekday, use today only if the requested
                # time is still in the future. Otherwise, use next week's day.
                if interpretation == "upcoming" and days_ahead == 0:
                    requested_time = time_value.time()

                    if requested_time <= now.time().replace(tzinfo=None):
                        days_ahead = 7

                appointment_date = (
                    now_date + timedelta(days=days_ahead)
                )

                if interpretation in ("next", "coming") and days_ahead == 0:
                    days_ahead = 7

                appointment_date = (
                    now_date + timedelta(days=days_ahead)
                )

                time_text = (
                    f"{match.group('hour')}:"
                    f"{match.group('minute') or '00'} "
                    f"{match.group('period').upper()}"
                )

                time_value = datetime.strptime(
                    time_text,
                    "%I:%M %p",
                )

                return DateTimeParseResult(
                    status="parsed",
                    appointment_date=appointment_date.strftime("%Y-%m-%d"),
                    appointment_time=time_value.strftime("%H:%M"),
                    clarification_question=None,
                )

            except ValueError:
                return None

        # Resolve weekday dates even when the time is approximate,
        # ranged, or missing. Do not let Groq decide the calendar date.
        weekday_date_match = re.fullmatch(
            r"\s*(?P<interpretation>next|this|coming)\s+"
            r"(?P<weekday>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
            r"(?:\s+.*)?",
            message,
            flags=re.IGNORECASE,
        )

        if weekday_date_match:
            now_date = datetime.now(IST).date()

            target_weekday = weekday_numbers[
                weekday_date_match.group("weekday").capitalize()
            ]

            days_ahead = (
                target_weekday - now_date.weekday()
            ) % 7

            if (
                weekday_date_match.group("interpretation").lower()
                == "next"
                and days_ahead == 0
            ):
                days_ahead = 7

            appointment_date = now_date + timedelta(
                days=days_ahead
            )

            return DateTimeParseResult(
                status="needs_clarification",
                appointment_date=appointment_date.strftime("%Y-%m-%d"),
                appointment_time=None,
                clarification_question=(
                    "I understood the date as "
                    f"{appointment_date.strftime('%A, %d %B %Y')}. "
                    "What exact time would you prefer?"
                ),
            )


        # Do not deterministically parse approximate or ranged times
        # for other date formats. Let the contextual parser handle them.
        ambiguous_time_patterns = [
            r"\baround\b",
            r"\babout\b",
            r"\bapproximately\b",
            r"\bjust after\b",
            r"\bjust before\b",
            r"\bbetween\b",
        ]

        if any(
            re.search(pattern, message, re.IGNORECASE)
            for pattern in ambiguous_time_patterns
        ):
            return None

        # Handle spoken time expressions with a date.
        spoken_match = re.fullmatch(
            r"\s*(?P<day>\d{1,2})(?P<suffix>st|nd|rd|th)?\s+"
            r"(?P<month>[A-Za-z]+)\s+"
            r"(?:(?P<year>\d{4})\s+)?"
            r"at\s+(?P<spoken_time>.+?)\s*[.!]?\s*",
            message,
            flags=re.IGNORECASE,
        )

        if spoken_match:
            suffix = spoken_match.group("suffix")

            if not self._has_valid_ordinal_suffix(
                int(spoken_match.group("day")),
                suffix,
            ):
                return None

            spoken_time = self._parse_spoken_time(
                spoken_match.group("spoken_time")
            )

            if spoken_time is not None:
                try:
                    month_text = spoken_match.group("month")

                    try:
                        month_number = datetime.strptime(
                            month_text,
                            "%B",
                        ).month
                    except ValueError:
                        month_number = datetime.strptime(
                            month_text,
                            "%b",
                        ).month

                    year_text = spoken_match.group("year")

                    if year_text:
                        date_value = datetime(
                            year=int(year_text),
                            month=month_number,
                            day=int(spoken_match.group("day")),
                        ).date()
                    else:
                        today = datetime.now(IST).date()
                        date_value = None

                        for candidate_year in range(
                            today.year,
                            today.year + 9,
                        ):
                            try:
                                candidate = datetime(
                                    year=candidate_year,
                                    month=month_number,
                                    day=int(spoken_match.group("day")),
                                ).date()
                            except ValueError:
                                continue

                            if candidate >= today:
                                date_value = candidate
                                break

                        if date_value is None:
                            return None

                    return DateTimeParseResult(
                        status="parsed",
                        appointment_date=date_value.strftime("%Y-%m-%d"),
                        appointment_time=spoken_time,
                        clarification_question=None,
                    )

                except ValueError:
                    return None


        # Handle explicit date formats.
        patterns = [
            # 15th December at 11 AM
            # 15 Dec at 11:30 AM
            (
                r"^\s*"
                r"(?P<day>\d{1,2})(?P<suffix>st|nd|rd|th)?\s+"
                r"(?P<month>[A-Za-z]+)\s+"
                r"(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$"
            ),

            # December 15 at 2 PM
            # Dec 3 at 10:30 AM
            (
                r"^\s*"
                r"(?P<month>[A-Za-z]+)\s+"
                r"(?P<day>\d{1,2})(?P<suffix>st|nd|rd|th)?\s+"
                r"(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$"
            ),

            # 15th December 2027 at 11 AM
            # 15 Dec 2027 at 11:30 AM
            (
                r"^\s*"
                r"(?P<day>\d{1,2})(?P<suffix>st|nd|rd|th)?\s+"
                r"(?P<month>[A-Za-z]+)\s+"
                r"(?P<year>\d{4})\s+(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$"
            ),

            # 15/12/2027 at 11 AM
            # 15-12-2027 at 3 PM
            (
                r"^\s*"
                r"(?P<day>\d{1,2})[/-]"
                r"(?P<numeric_month>\d{1,2})[/-]"
                r"(?P<year>\d{4})\s+(?:at\s+)?"
                r"(?P<hour>\d{1,2})"
                r"(?::(?P<minute>\d{2}))?\s*"
                r"(?P<period>AM|PM)\s*[.!]?\s*$"
            ),
        ]

        for pattern in patterns:
            match = re.fullmatch(
                pattern,
                message,
                flags=re.IGNORECASE,
            )

            if not match:
                continue

            suffix = match.groupdict().get("suffix")

            if not self._has_valid_ordinal_suffix(
                int(match.group("day")),
                suffix,
            ):
                return None

            try:
                # Numeric date with an explicit year.
                if match.groupdict().get("numeric_month") is not None:
                    date_value = datetime(
                        year=int(match.group("year")),
                        month=int(match.group("numeric_month")),
                        day=int(match.group("day")),
                    ).date()

                # Month-name date without a year.
                elif match.groupdict().get("year") is None:
                    month_text = match.group("month")

                    try:
                        month_number = datetime.strptime(
                            month_text,
                            "%B",
                        ).month
                    except ValueError:
                        month_number = datetime.strptime(
                            month_text,
                            "%b",
                        ).month

                    today = datetime.now(IST).date()
                    day_number = int(match.group("day"))

                    date_value = None

                    # Find the next valid occurrence of this month and day.
                    # This also handles leap years.
                    for candidate_year in range(
                        today.year,
                        today.year + 9,
                    ):
                        try:
                            candidate_date = datetime(
                                year=candidate_year,
                                month=month_number,
                                day=day_number,
                            ).date()
                        except ValueError:
                            continue

                        if candidate_date >= today:
                            date_value = candidate_date
                            break

                    # Reject impossible dates such as 31 April.
                    if date_value is None:
                        return None

                # Month-name date with an explicit year.
                else:
                    month_text = match.group("month")

                    try:
                        date_value = datetime.strptime(
                            f"{match.group('day')} "
                            f"{month_text} "
                            f"{match.group('year')}",
                            "%d %B %Y",
                        ).date()
                    except ValueError:
                        date_value = datetime.strptime(
                            f"{match.group('day')} "
                            f"{month_text} "
                            f"{match.group('year')}",
                            "%d %b %Y",
                        ).date()

                # Parse and validate the time.
                time_text = (
                    f"{match.group('hour')}:"
                    f"{match.group('minute') or '00'} "
                    f"{match.group('period').upper()}"
                )

                time_value = datetime.strptime(
                    time_text,
                    "%I:%M %p",
                )

                return DateTimeParseResult(
                    status="parsed",
                    appointment_date=date_value.strftime("%Y-%m-%d"),
                    appointment_time=time_value.strftime("%H:%M"),
                    clarification_question=None,
                )

            except ValueError:
                return None

        return None



    def parse(
        self,
        message: str,
        previous_date: str | None = None,
        previous_time: str | None = None,
        previous_expression: str | None = None,
        previous_clarification_question: str | None = None,
    ) -> DateTimeParseResult:
        """Interpret a caller's date/time expression."""

        now = datetime.now(IST)

        previous_context = (
            f"Previously understood appointment date: "
            f"{previous_date or 'Not provided'}\n"
            f"Previously understood appointment time: "
            f"{previous_time or 'Not provided'}\n"
            f"Original appointment expression: "
            f"{previous_expression or 'Not provided'}\n"
            f"Previous clarification question asked by the assistant: "
            f"{previous_clarification_question or 'None'}"
        )

        current_context = (
            f"Current date: {now.strftime('%Y-%m-%d')}\n"
            f"Current time: {now.strftime('%H:%M')}\n"
            "Timezone: Asia/Kolkata (IST, UTC+05:30)"
        )

        system_prompt = """
            You are a date and time extraction component for a GP
            appointment booking system.

            Your ONLY task is to interpret the caller's requested
            appointment date and time.

            Return a JSON object with these exact fields:

            {
                "status": "parsed",
                "appointment_date": "YYYY-MM-DD",
                "appointment_time": "HH:MM",
                "clarification_question": null
            }

            Possible statuses:

            1. parsed
            Both appointment date and exact time are unambiguous.

            2. needs_clarification
            The request is incomplete or ambiguous.
            Preserve any date or time already understood and ask
            one short, specific clarification question.

            3. unparseable
            The request cannot reasonably be interpreted.
            Set both date and time to null.

            DATE AND TIME INTERPRETATION:

            - Use the supplied current date and time.
            - The timezone is Asia/Kolkata (IST).
            - Understand relative dates such as today, tomorrow,
            day after tomorrow and next Friday.
            - Understand ordinal dates such as 15th December.
            - Understand spoken times such as half past ten,
            quarter past eleven and quarter to twelve.
            - Understand expressions such as 3 in the afternoon,
            10 in the morning and 7 in the evening.
            - Understand ordinary conversational introductions.
            - If the year is omitted, choose the next future occurrence
            only when the intended date is unambiguous.
            - Do not silently guess an ambiguous weekday or date.
            - Do not assume AM or PM when genuinely ambiguous.
            - An appointment requires one exact clock time.
            - Never convert an approximate time into an exact time.
            - Expressions such as "around 3", "about 10",
            "approximately 11", "just after 2" and
            "just before 4" are approximate.
            - For approximate expressions, return
            "needs_clarification" and ask the caller to provide
            one exact time.
            - Expressions such as "between 10 and 11" or
            "from 10 to 11" represent a time range, not an
            exact appointment time.
            - For a time range, return "needs_clarification"
            and ask the caller to choose one exact time.
            - Do not select the beginning, middle or end of a
            time range on the caller's behalf.
            - If the date is clear but the time is approximate
            or a range, preserve the understood date and set
            appointment_time to null.
            - If the caller provides an exact time in a
            subsequent clarification, preserve the previously
            understood date.
            - Do not invent a missing date or time.

            PREVIOUS CONVERSATION CONTEXT:

            The supplied previous date, time, original expression
            and clarification question are conversational context.

            - Preserve previously understood information unless
            the caller explicitly changes it.
            - If the caller supplies only a new time, preserve the date.
            - If the caller supplies only a new date, preserve the time.
            - If the caller corrects the date, replace only the date.
            - If the caller corrects the time, replace only the time.
            - Use the original appointment expression to interpret
            short replies such as "AM", "PM", "morning" and "afternoon".
            - Never interpret a short clarification in isolation when
            relevant previous context is available.

            CLARIFICATION AND CONFIRMATION:

            The previous clarification question is the last question
            the assistant asked specifically about the appointment
            date or time.

            Interpret short replies in relation to that question.

            - If the previous question asks the caller to confirm one
            specific interpretation, "yes", "correct" or "that's right"
            confirms that interpretation.
            - If the previous question offers multiple alternatives,
            "yes" alone does not identify the intended alternative.
            Ask the caller to choose.
            - If the caller says "no" to a proposed interpretation,
            do not retain it as confirmed. Ask what they intended.
            - If the caller provides a correction, apply that correction
            while preserving the other understood component.

            IMPORTANT RESTRICTIONS:

            - Do not determine practice availability or opening hours.
            - Do not claim that an appointment slot is available.
            - Do not include explanations outside the JSON object.

            OUTPUT REQUIREMENTS:

            For parsed:
            - Return both date and time.
            - Date format: YYYY-MM-DD.
            - Time format: HH:MM (24-hour clock).
            - clarification_question must be null.

            For needs_clarification:
            - Preserve the date if understood; otherwise return null.
            - Preserve the time only if it is exact and unambiguous;
            otherwise return null.
            - For approximate times, ask the caller for one exact time.
            - For time ranges, ask the caller to choose one time.
            - Ask only one short, specific question.

            For unparseable:
            - Set both appointment_date and appointment_time to null.
            - Ask the caller to repeat the request.
            """


        # Always attempt deterministic parsing first.
        # Use it only when it produces a complete date and time.
        # Otherwise, retain Groq for contextual clarifications.
        deterministic_result = self._try_deterministic_parse(
            message
        )

        if (
            deterministic_result is not None
            and deterministic_result.status == "parsed"
            and deterministic_result.appointment_date
            and deterministic_result.appointment_time
        ):
            return deterministic_result

        user_prompt = (
            f"{current_context}\n"
            f"{previous_context}\n\n"
            f"Caller said: {message}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=500,
            )

            content = response.choices[0].message.content

            if not content:
                raise ValueError("The model returned an empty response.")

            result = DateTimeParseResult.model_validate(
                json.loads(content)
            )

            if result.status == "parsed":
                if not result.appointment_date or not result.appointment_time:
                    raise ValueError(
                        "Parsed result is missing date or time."
                    )

                # Validate the returned ISO date and 24-hour time.
                datetime.strptime(
                    result.appointment_date,
                    "%Y-%m-%d",
                )
                datetime.strptime(
                    result.appointment_time,
                    "%H:%M",
                )

            return result

        except (
            ValueError,
            ValidationError,
            json.JSONDecodeError,
        ) as exc:
            logger.warning("Date/time parsing validation failed: %s", exc)

            return DateTimeParseResult(
                status="needs_clarification",
                clarification_question=(
                    "Could you please repeat the date and exact time "
                    "you would prefer?"
                ),
            )

        except Exception as exc:
            logger.exception(
                "Date/time parser API call failed: %s",
                exc,
            )

            if hasattr(exc, "response"):
                logger.error(
                    "Groq error response: %s",
                    exc.response.text,
                )

            return DateTimeParseResult(
                status="unparseable",
                clarification_question=(
                    "I'm having trouble understanding the date and time "
                    "right now. Could you please try again?"
                ),
            )
