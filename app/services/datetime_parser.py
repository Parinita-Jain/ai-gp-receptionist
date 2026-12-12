
import json
import logging
from datetime import datetime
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

Your task is ONLY to interpret the caller's requested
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
   Use only when both the date and exact time are clear.

2. needs_clarification
   Use when the caller's intention is ambiguous or
   incomplete. Ask one short, specific question.

3. unparseable
   Use when the request cannot reasonably be interpreted.

Rules:

- Use the supplied current date and time as your reference.
- Interpret relative dates such as tomorrow, today,
  day after tomorrow and next Friday.
- Understand ordinal dates such as 15th December.
- Understand spoken times such as half past ten,
  quarter past eleven and quarter to twelve.
- Understand expressions such as 3 in the afternoon,
  10 in the morning and 7 in the evening.
- Understand common conversational introductions.
- Understand corrections to previously mentioned dates
  or times when the correction is included in the message.
- Do not invent a missing date or time.
- Do not assume AM or PM when it is genuinely ambiguous.
- Approximate expressions such as "around 3" require
  clarification if an exact time is needed.
- If the year is omitted, choose the next future occurrence
  only when the intended date is unambiguous.
- Do not silently convert an ambiguous weekday expression.
- Do not determine practice availability or opening hours.
- Do not claim that an appointment slot is available.
- Do not include explanations outside the JSON object.
- The previously understood appointment date and time,
  if provided, are conversational context.
- If the caller supplies only a new time, preserve the
  previously understood date.
- If the caller supplies only a new date, preserve the
  previously understood time.
- If the caller explicitly corrects a date or time,
  replace only the corrected component.
- If the caller says "yes", "correct" or "that's right",
  interpret it as confirmation of the immediately preceding
  clarification question, when the previous context makes
  the intended date and time unambiguous.
- If the clarification question offered multiple alternatives
  and the caller says only "yes", do not choose an alternative.
  Ask the caller to specify which one.
- Never discard previously understood information unless
  the caller explicitly changes it.
- The original appointment expression may contain
  information that was not yet fully interpreted.
- Use that expression when interpreting short replies
  such as "AM", "PM", "morning" or "afternoon".
- If the caller clarifies an ambiguous time, combine
  the clarification with the original expression.
- Do not interpret a clarification in isolation when
  previous conversational context is available.
- The previous clarification question is the last question
  the assistant asked specifically about the appointment date
  or time.
- Interpret short replies such as "yes", "no", "morning",
  "afternoon", "AM" and "PM" using that question and the
  previous appointment context.
- If the previous question asks the caller to confirm one
  specific interpretation, "yes" confirms that interpretation.
- If the previous question offers multiple alternatives,
  "yes" alone does not identify which alternative the caller
  wants. Ask the caller to choose.
- If the caller says "no" to a proposed interpretation,
  ask what date or time they intended. Do not retain the
  rejected interpretation as confirmed.


For needs_clarification:
- Preserve appointment_date if the date is understood.
- Preserve appointment_time if the time is understood.
- Set only the ambiguous or missing field to null.
- Ask one short, specific clarification question.

For unparseable:
- Set appointment_date and appointment_time to null.
- Ask the caller to repeat the request.
"""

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

        except Exception:
            logger.exception("Date/time parser API call failed.")

            return DateTimeParseResult(
                status="unparseable",
                clarification_question=(
                    "I'm having trouble understanding the date and time "
                    "right now. Could you please try again?"
                ),
            )
