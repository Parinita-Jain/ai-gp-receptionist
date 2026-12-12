
import re
from datetime import datetime, time
from threading import Lock
from zoneinfo import ZoneInfo

from app.schemas.appointments import AppointmentRequest
from app.services.appointment_service import AppointmentService

from app.services.datetime_parser import DateTimeParserService

IST = ZoneInfo("Asia/Kolkata")


class AppointmentConversationService:
    """Manage structured appointment requests across conversation turns."""

    def __init__(
        self,
        appointment_service: AppointmentService | None = None,
    ):
        self.appointment_service = (
            appointment_service or AppointmentService()
        )
        self.datetime_parser = DateTimeParserService()
        self.sessions: dict[str, dict] = {}
        self.lock = Lock()
        self.session_locks: dict[str, Lock] = {}

    def _get_session_lock(self, session_id: str) -> Lock:
        """Get or create a lock dedicated to one conversation."""

        with self.lock:
            if session_id not in self.session_locks:
                self.session_locks[session_id] = Lock()

            return self.session_locks[session_id]

    def cancel_session(self, session_id: str) -> None:
        """Clear an active appointment workflow for a session."""

        session_lock = self._get_session_lock(session_id)

        with session_lock:
            self.sessions.pop(session_id, None)

    def _response(
        self,
        answer: str,
        reason: str,
        expected_input: str = "none",
    ) -> dict:
        return {
            "answer": answer,
            "grounded": True,
            "answered": False,
            "reason": reason,
            "status": "completed",
            "sources": [],
            "expected_input": expected_input,
        }

    def _parse_phone(self, message: str) -> str | None:
        """Extract and validate an Indian mobile number."""

        digits = re.sub(r"\D", "", message)

        if digits.startswith("91") and len(digits) == 12:
            digits = digits[2:]
        elif digits.startswith("0") and len(digits) == 11:
            digits = digits[1:]

        if re.fullmatch(r"[6-9]\d{9}", digits):
            return digits

        return None

    def _validate_appointment_datetime(
        self,
        appointment_date: str,
        appointment_clock: str,
    ) -> tuple[datetime | None, str | None]:
        """Validate a parsed appointment date and time."""

        try:
            value = datetime.strptime(
                f"{appointment_date} {appointment_clock}",
                "%Y-%m-%d %H:%M",
            ).replace(tzinfo=IST)

        except ValueError:
            return None, "invalid"

        if value <= datetime.now(IST):
            return None, "past"

        if value.weekday() >= 5:
            return None, "closed_day"

        # The practice closes at 5 PM, so 5 PM itself is excluded.
        opening_time = time(9, 0)
        closing_time = time(17, 0)

        if not opening_time <= value.time() < closing_time:
            return None, "outside_hours"

        return value, None
    
    def _parse_datetime(self, message: str) -> datetime | None:
        """Parse supported natural date/time formats into IST."""

        text = message.strip().lower()

        # Remove common conversational introductions.
        text = re.sub(
            r"^(?:i would like|i'd like|i want|please|book me for)\s+",
            "",
            text,
        )

        # Normalise AM/PM variations.
        text = re.sub(r"\ba\s*\.?\s*m\.?", "AM", text)
        text = re.sub(r"\bp\s*\.?\s*m\.?", "PM", text)

        # Normalise spaces and the word 'at'.
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\s+at\s+", " ", text)

        formats = [
            "%d %B %Y %I:%M %p",
            "%d %B %Y %H:%M",
            "%d %b %Y %I:%M %p",
            "%d %b %Y %H:%M",
            "%d/%m/%Y %H:%M",
            "%Y-%m-%d %H:%M",
        ]

        for date_format in formats:
            try:
                value = datetime.strptime(text, date_format)
                value = value.replace(tzinfo=IST)

                if value <= datetime.now(IST):
                    return None

                return value

            except ValueError:
                continue

        return None

    def process_message(
        self,
        session_id: str,
        message: str,
    ) -> dict | None:
        """Handle appointment workflow messages."""

        message = message.strip()

        if not message:
            return None

        lower_message = message.lower()

        session_lock = self._get_session_lock(session_id)

        with session_lock:
            state = self.sessions.get(session_id)

            # Start a new appointment workflow.
            if state is None:
                booking_patterns = [
                    r"^\s*(?:please\s+)?(?:book|schedule|make)\s+(?:me\s+)?(?:an?\s+)?appointment\b",
                    r"\b(?:i want to|i need to|i'd like to|i would like to)\s+(?:book|schedule|make)\s+(?:me\s+)?(?:an?\s+)?appointment\b",
                    r"^\s*(?:i want|i need|i'd like|i would like)\s+an?\s+appointment\b",
                    r"\b(?:can|could) you\s+(?:book|schedule|make)\s+(?:me\s+)?(?:an?\s+)?appointment\b",
                ]

                appointment_intent = any(
                    re.search(pattern, lower_message)
                    for pattern in booking_patterns
                )

                if not appointment_intent:
                    return None

                self.sessions[session_id] = {
                    "step": "collect_name",
                    "patient_name": None,
                    "phone_number": None,
                    "appointment_date": None,
                    "appointment_clock": None,
                    "appointment_time": None,
                    "datetime_expression": None,
                    "datetime_clarification_question": None,
                    "reason": None,
                }

                return self._response(
                    "Certainly. May I have your full name?",
                    "Appointment request initiated.",
                    "name",
                )

            # Allow the caller to cancel the workflow.
            if re.search(r"\b(cancel|stop|never mind)\b", lower_message):
                del self.sessions[session_id]

                return self._response(
                    "Certainly. I've stopped the appointment request. "
                    "No appointment request has been submitted.",
                    "Caller cancelled the appointment workflow.",
                )

            step = state["step"]

            is_datetime_step = step in {
                "collect_datetime",
                "confirm_datetime",
            }

            # Collect patient name.
            if step == "collect_name":
                patient_name = re.sub(
                    r"^(?:my name is|i am|i'm|this is|name is)\s+",
                    "",
                    message,
                    flags=re.IGNORECASE,
                ).strip()

                patient_name = patient_name.strip(" .,!?")

                if len(patient_name) < 2 or len(patient_name) > 150:
                    return self._response(
                        "Could you please provide your full name?",
                        "Invalid patient name.",
                        "name",
                    )

                state["patient_name"] = patient_name
                state["step"] = "collect_phone"

                return self._response(
                    f"Thank you, {patient_name}. Could you provide your "
                    "10-digit Indian mobile number?",
                    "Patient name collected.",
                    "phone",
                )

            # Collect mobile number.
            if step == "collect_phone":
                phone = self._parse_phone(message)

                if not phone:
                    return self._response(
                        "That doesn't appear to be a valid Indian "
                        "mobile number. Please provide all 10 digits.",
                        "Invalid Indian mobile number.",
                        "phone",
                    )

                state["phone_number"] = phone
                state["step"] = "confirm_phone"

                spoken_digits = ", ".join(phone)

                return self._response(
                    f"I heard {spoken_digits}. Is that correct? "
                    "Please say yes or no.",
                    "Mobile number awaiting caller confirmation.",
                    "confirmation",
                )

            # Confirm mobile number.
            if step == "confirm_phone":
                if re.search(
                    r"\b(yes|correct|right|confirm)\b",
                    lower_message,
                ):
                    state["step"] = "collect_datetime"

                    return self._response(
                        "Thank you. What date and time would you "
                        "prefer? For example, 15 December 2026 "
                        "at 10:30 AM.",
                        "Mobile number confirmed.",
                        "date_time",
                    )

                if re.search(
                    r"\b(no|incorrect|wrong)\b",
                    lower_message,
                ):
                    state["phone_number"] = None
                    state["step"] = "collect_phone"

                    return self._response(
                        "No problem. Please provide your 10-digit "
                        "mobile number again.",
                        "Caller rejected the phone number.",
                        "phone",
                    )

                return self._response(
                    "Please say yes if the number is correct, "
                    "or no if you would like to correct it.",
                    "Phone confirmation required.",
                    "confirmation",
                )

            # Collect and clarify appointment date and time.
            if is_datetime_step:
                    previous_date = state.get("appointment_date")
                    previous_time = state.get("appointment_clock")
                    previous_expression = state.get("datetime_expression")

                    # A confirmation response should not be sent to Groq.
                    if step == "confirm_datetime":
                        if re.fullmatch(
                            r"\s*(yes|yes please|correct|that's right|"
                            r"that is right|confirm)\s*[.!]?\s*",
                            lower_message,
                        ):
                            state["step"] = "collect_reason"

                            return self._response(
                                "Thank you. Could you briefly tell me "
                                "the reason for your appointment?",
                                "Appointment date and time confirmed.",
                                "reason",
                            )

                        if re.fullmatch(
                            r"\s*(no|no thanks|incorrect|wrong)\s*[.!]?\s*",
                            lower_message,
                        ):
                            state["step"] = "collect_datetime"

                            return self._response(
                                "No problem. What would you like to change "
                                "about the date or time?",
                                "Caller requested a date/time correction.",
                                "date_time",
                            )

                    # Retain the original expression when the caller
                    # is clarifying or correcting the appointment.
                    if step == "collect_datetime":
                        if not previous_expression:
                            state["datetime_expression"] = message

                        else:
                            state["datetime_expression"] = (
                                f"{previous_expression}; "
                                f"Caller clarification: {message}"
                            )

                    parser_result = self.datetime_parser.parse(
                        message=message,
                        previous_date=previous_date,
                        previous_time=previous_time,
                        previous_expression=previous_expression,
                        previous_clarification_question=(
                            state.get("datetime_clarification_question")
                        ),
                    )

                    if parser_result.status in {
                        "needs_clarification",
                        "unparseable",
                    }:
                        # Preserve any date or time the parser understood.
                        if parser_result.appointment_date:
                            state["appointment_date"] = (
                                parser_result.appointment_date
                            )

                        if parser_result.appointment_time:
                            state["appointment_clock"] = (
                                parser_result.appointment_time
                            )

                        clarification_question = (
                            parser_result.clarification_question
                            or "Could you please repeat your preferred "
                            "appointment date and time?"
                        )

                        state["datetime_clarification_question"] = (
                            clarification_question
                        )

                        return self._response(
                            clarification_question,
                            "Appointment date/time requires clarification.",
                            "date_time",
                        )

                    appointment_date = parser_result.appointment_date
                    appointment_clock = parser_result.appointment_time

                    if not appointment_date or not appointment_clock:
                        return self._response(
                            "Could you please clarify the date and exact time?",
                            "Parsed appointment date/time is incomplete.",
                            "date_time",
                        )

                    appointment_time, validation_error = (
                        self._validate_appointment_datetime(
                            appointment_date,
                            appointment_clock,
                        )
                    )

                    if validation_error == "past":
                        return self._response(
                            "That date and time have already passed. "
                            "Please suggest a future appointment.",
                            "Requested appointment is in the past.",
                            "date_time",
                        )

                    if validation_error == "closed_day":
                        state["datetime_clarification_question"] = (
                            "The practice is closed on weekends. "
                            "Please suggest a Monday to Friday appointment."
                        )
                        return self._response(
                            "The practice is closed on weekends. "
                            "Please suggest a Monday to Friday appointment.",
                            "Requested appointment falls on a weekend.",
                            "date_time",
                        )

                    if validation_error == "outside_hours":
                        return self._response(
                            "The practice is open Monday to Friday, "
                            "from 9 AM to 5 PM. Please suggest a time "
                            "within those hours.",
                            "Requested appointment is outside practice hours.",
                            "date_time",
                        )

                    if validation_error:
                        return self._response(
                            "I couldn't validate that date and time. "
                            "Could you please repeat your preference?",
                            "Invalid appointment date/time.",
                            "date_time",
                        )

                    state["appointment_date"] = appointment_date
                    state["appointment_clock"] = appointment_clock
                    state["appointment_time"] = appointment_time
                    state["datetime_clarification_question"] = None
                    state["step"] = "confirm_datetime"

                    return self._response(
                        "Just to confirm, you would prefer "
                        f"{appointment_time.strftime('%A, %d %B %Y at %I:%M %p')}. "
                        "Is that correct?",
                        "Appointment date and time awaiting confirmation.",
                        "confirmation",
                    )

            # Collect reason for appointment.
            if step == "collect_reason":
                if len(message) < 3 or len(message) > 1000:
                    return self._response(
                        "Could you briefly describe the reason "
                        "for your appointment?",
                        "Invalid appointment reason.",
                        "reason",
                    )

                state["reason"] = message
                state["step"] = "confirm_submission"

                appointment_time = state["appointment_time"]

                summary = (
                    f"Please confirm your appointment request:\n"
                    f"Name: {state['patient_name']}\n"
                    f"Mobile: {state['phone_number']}\n"
                    f"Date and time: "
                    f"{appointment_time.strftime('%d %B %Y, %I:%M %p')}\n"
                    f"Reason: {state['reason']}\n\n"
                    "Shall I submit this request?"
                )

                return self._response(
                    summary,
                    "Appointment details collected; final confirmation required.",
                    "confirmation",
                )

            # Submit appointment request after confirmation.
            if step == "confirm_submission":
                if re.search(
                    r"\b(no|cancel|stop|don't|do not)\b",
                    lower_message,
                ):
                    del self.sessions[session_id]

                    return self._response(
                        "No problem. Your appointment request "
                        "has not been submitted.",
                        "Caller declined final submission.",
                    )

                if re.fullmatch(
                    r"\s*(yes|yes please|confirm|submit|submit it|proceed)\s*[.!]?\s*",
                    lower_message,
                ):
                    request = AppointmentRequest(
                        patient_name=state["patient_name"],
                        phone_number=state["phone_number"],
                        appointment_time=state["appointment_time"],
                        reason=state["reason"],
                    )

                    result = self.appointment_service.create_request(request)

                    del self.sessions[session_id]

                    return {
                        "answer": (
                            f"{result.message} Your request reference "
                            f"number is {result.appointment_id}."
                        ),
                        "grounded": True,
                        "answered": True,
                        "reason": "Appointment request successfully recorded.",
                        "status": "completed",
                        "sources": [],
                    }

                return self._response(
                    "Please say yes to submit the request, "
                    "or no to cancel it.",
                    "Final submission confirmation required.",
                    "confirmation",
                )

        return None
