
import re
from datetime import datetime, timezone
from threading import Lock
from zoneinfo import ZoneInfo

from app.services.appointment_service import AppointmentService
from app.services.patient_identity import (
    normalize_indian_phone,
    normalize_patient_name,
)


IST = ZoneInfo("Asia/Kolkata")


class AppointmentCancellationService:
    """Manage appointment cancellation across conversation turns."""

    def __init__(
        self,
        appointment_service: AppointmentService | None = None,
    ):
        self.appointment_service = (
            appointment_service or AppointmentService()
        )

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
        """Clear an active cancellation workflow."""

        session_lock = self._get_session_lock(session_id)

        with session_lock:
            self.sessions.pop(session_id, None)

    def _response(
        self,
        answer: str,
        reason: str,
        expected_input: str = "none",
        status: str = "collecting_cancellation",
    ) -> dict:
        """Return a consistent receptionist response."""

        return {
            "answer": answer,
            "grounded": True,
            "answered": False,
            "reason": reason,
            "status": status,
            "sources": [],
            "expected_input": expected_input,
        }

    @staticmethod
    def _format_appointment_time(value: datetime) -> str:
        """Format appointment time in Indian Standard Time."""

        if value.tzinfo is None:
            # Database-naive timestamps are treated as UTC.
            value = value.replace(tzinfo=timezone.utc)

        return value.astimezone(IST).strftime(
            "%A, %d %B %Y at %I:%M %p"
        )

    @staticmethod
    def _extract_option_number(message: str) -> int | None:
        """Extract an appointment option number from natural speech."""

        normalized = message.lower().strip()
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = " ".join(normalized.split())

        word_numbers = {
            "one": 1,
            "first": 1,
            "two": 2,
            "second": 2,
            "three": 3,
            "third": 3,
            "four": 4,
            "fourth": 4,
            "five": 5,
            "fifth": 5,
            "six": 6,
            "sixth": 6,
            "seven": 7,
            "seventh": 7,
            "eight": 8,
            "eighth": 8,
            "nine": 9,
            "ninth": 9,
            "ten": 10,
            "tenth": 10,
        }

        # Direct numeric selection: "1", "option 1", "number 1".
        numeric_match = re.fullmatch(
            r"(?:option|number|appointment)?\s*(\d+)",
            normalized,
        )

        if numeric_match:
            return int(numeric_match.group(1))

        # Exact spoken selection: "one", "the first one", "option one".
        spoken_pattern = (
            r"(?:the\s+)?(?:option\s+|number\s+)?"
            r"(one|first|two|second|three|third|four|fourth|"
            r"five|fifth|six|sixth|seven|seventh|eight|eighth|"
            r"nine|ninth|ten|tenth)(?:\s+one)?"
        )

        spoken_match = re.fullmatch(spoken_pattern, normalized)

        if spoken_match:
            return word_numbers[spoken_match.group(1)]

        # Natural sentences explicitly mentioning an option or number.
        option_match = re.search(
            r"\b(?:option|number)\s+"
            r"(\d+|one|first|two|second|three|third|four|fourth|"
            r"five|fifth|six|sixth|seven|seventh|eight|eighth|"
            r"nine|ninth|ten|tenth)\b",
            normalized,
        )

        if option_match:
            value = option_match.group(1)
            return int(value) if value.isdigit() else word_numbers[value]

        # Natural phrases such as "I want the first one".
        ordinal_match = re.search(
            r"\b(?:the\s+)?"
            r"(first|second|third|fourth|fifth|sixth|seventh|"
            r"eighth|ninth|tenth)"
            r"\s+(?:one|appointment)\b",
            normalized,
        )

        if ordinal_match:
            return word_numbers[ordinal_match.group(1)]

        return None

    @staticmethod
    def _normalize_appointment_datetime(value: str) -> str:
        """Normalize common spoken date and time variations."""

        normalized = value.lower().strip()

        # Remove common conversational prefixes.
        normalized = re.sub(
            r"^(?:(?:i would like to|i want to|i'd like to|"
            r"please|can you|could you)\s+)?"
            r"(?:cancel|withdraw)\s+"
            r"(?:(?:my|the)\s+)?"
            r"(?:appointment|booking)\s+"
            r"(?:on\s+)?",
            "",
            normalized,
        )

        normalized = re.sub(
            r"^(?:i would like to|i want to|i'd like to)\s+"
            r"(?:cancel|withdraw)\s+",
            "",
            normalized,
        )

        normalized = re.sub(
            r"^(?:please\s+)?(?:cancel|withdraw)\s+",
            "",
            normalized,
        )

        # Remove weekday names.
        normalized = re.sub(
            r"\b(monday|tuesday|wednesday|thursday|friday|"
            r"saturday|sunday)\b",
            " ",
            normalized,
        )

        # Convert ordinal dates: 5th -> 5, 21st -> 21.
        normalized = re.sub(
            r"(?<=\d)(st|nd|rd|th)\b",
            "",
            normalized,
        )

        # Normalize dotted and spaced AM/PM.
        normalized = re.sub(
            r"\ba\s*\.?\s*m\.?",
            "am",
            normalized,
        )
        normalized = re.sub(
            r"\bp\s*\.?\s*m\.?",
            "pm",
            normalized,
        )

        # Remove punctuation and normalize whitespace.
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()

        # Normalize leading zeros.
        normalized = re.sub(
            r"\b0+(\d)\b",
            r"\1",
            normalized,
        )

        # Normalize numeric Indian date format: DD/MM/YYYY.
        numeric_date_match = re.fullmatch(
            r"(\d{1,2})\s+(\d{1,2})\s+(\d{4})\s+"
            r"(\d{1,2})\s+(\d{2})\s+(am|pm)",
            normalized,
        )

        if numeric_date_match:
            day, month, year, hour, minute, period = (
                numeric_date_match.groups()
            )

            try:
                parsed_datetime = datetime.strptime(
                    f"{day}/{month}/{year} "
                    f"{hour}:{minute} {period}",
                    "%d/%m/%Y %I:%M %p",
                )

                normalized = (
                    f"{parsed_datetime.day} "
                    f"{parsed_datetime.strftime('%B').lower()} "
                    f"{parsed_datetime.year} at "
                    f"{parsed_datetime.strftime('%I').lstrip('0')} "
                    f"{parsed_datetime.strftime('%M')} "
                    f"{period}"
                )

            except ValueError:
                return normalized

        return normalized

    @staticmethod
    def _is_time_only_input(message: str) -> bool:
        """Check whether the caller supplied only an appointment time."""

        normalized = message.lower().strip()

        normalized = re.sub(
            r"\ba\s*\.?\s*m\.?",
            "am",
            normalized,
        )
        normalized = re.sub(
            r"\bp\s*\.?\s*m\.?",
            "pm",
            normalized,
        )

        normalized = re.sub(r"[^a-z0-9\s:]", " ", normalized)
        normalized = " ".join(normalized.split())

        return bool(
            re.fullmatch(
                r"(?:at\s+)?"
                r"(?:0?[1-9]|1[0-2])"
                r"(?::|\s)\d{2}\s*(?:am|pm)?"
                r"|(?:at\s+)?"
                r"(?:0?[1-9]|1[0-2])\s*(?:am|pm)",
                normalized,
            )
        )

    @staticmethod
    def _is_cancellation_intent(message: str) -> bool:
        """Detect an explicit request to cancel an existing appointment."""

        patterns = [
            r"\bcancel\b.*\b(appointment|booking)\b",
            r"\b(appointment|booking)\b.*\bcancel\b",
            r"\bcall off\b.*\b(appointment|booking)\b",
            r"\bwithdraw\b.*\bappointment\b",
        ]

        return any(
            re.search(pattern, message, re.IGNORECASE)
            for pattern in patterns
        )

    @staticmethod
    def _clean_full_name_input(value: str) -> str:
        """Remove a common spoken introduction before validating a full name."""

        name = value.strip()

        # Speech often includes the introduction as part of the answer.
        name = re.sub(
            r"^(?:my\s+name\s+is|this\s+is|i\s+am|i'm)\s+",
            "",
            name,
            flags=re.IGNORECASE,
        )

        return " ".join(name.split()).strip(" .,!?:;")

    @staticmethod
    def _is_valid_full_name(value: str) -> bool:
        """Validate a patient's full name."""

        name = value.strip()

        return bool(
            re.fullmatch(
                r"[A-Za-z][A-Za-z'’-]*"
                r"(?:\s+[A-Za-z][A-Za-z'’-]*){1,3}",
                name,
            )
        )

    def _start_cancellation(self, session_id: str) -> dict:
        """Start a new appointment cancellation conversation."""

        self.sessions[session_id] = {
            "step": "collect_name",
            "patient_name": None,
            "phone_number": None,
            "patient_id": None,
            "appointments": [],
            "selected_appointment": None,
            "pending_appointment_date": None,
        }

        return self._response(
            "Certainly. I can help you with cancelling an "
            "existing appointment. Could you please provide "
            "your full name as registered with the practice?",
            "Appointment cancellation requested.",
            "full_name",
        )

    @staticmethod
    def _extract_phone_number(value: str) -> str:
        """Extract one Indian mobile number from natural speech."""

        if not isinstance(value, str):
            raise ValueError("Mobile number must be provided as text.")

        pattern = (
            r"(?<!\d)"
            r"(?:(?:\+?91|0)[\s-]?)?"
            r"[6-9](?:[\s-]?\d){9}"
            r"(?!\d)"
        )

        matches = re.findall(pattern, value)

        if len(matches) != 1:
            raise ValueError("Please provide exactly one mobile number.")

        return matches[0]

    def _verify_patient(
        self,
        state: dict,
        phone_input: str,
    ) -> dict:
        """Verify a patient using both full name and registered mobile."""

        try:
            extracted_phone = self._extract_phone_number(phone_input)
            phone_number = normalize_indian_phone(extracted_phone)
            normalized_name = normalize_patient_name(
                state["patient_name"]
            )
        except ValueError:
            return self._response(
                "That mobile number doesn't appear to be valid. "
                "Please provide a valid 10-digit Indian mobile number.",
                "Invalid patient identity details.",
                "mobile_number",
            )

        matches = self.appointment_service.find_patients_by_phone(
            phone_number
        )

        exact_matches = [
            patient
            for patient in matches
            if normalize_patient_name(patient["patient_name"])
            == normalized_name
        ]

        if len(exact_matches) == 0:
            return self._response(
                "I couldn't verify a patient record matching both "
                "that name and mobile number. Please check the "
                "details and try again.",
                "No exact patient identity match found.",
                "mobile_number",
            )

        if len(exact_matches) > 1:
            return self._response(
                "I found multiple records matching those details. "
                "Please contact the practice team for assistance.",
                "Multiple exact patient identity matches found.",
                status="verification_required",
            )

        patient = exact_matches[0]

        # Patient ID format is DRGP followed by digits.
        patient_id = str(patient["patient_id"]).strip().upper()

        if not re.fullmatch(r"DRGP\d+", patient_id):
            return self._response(
                "I couldn't verify your patient record. "
                "Please contact the practice team for assistance.",
                "Invalid patient ID format in patient record.",
                status="verification_required",
            )

        state["patient_id"] = int(patient_id[4:])
        state["patient_name"] = patient["patient_name"]
        state["phone_number"] = phone_number

        return self._response(
            f"Thank you, {patient['patient_name']}. "
            "I've verified your patient details. "
            "I'll now check your appointments.",
            "Patient identity verified.",
            "appointment_selection",
        )

    def _load_patient_appointments(self, state: dict) -> dict:
        """Retrieve eligible future appointments for one verified patient."""

        if state["patient_id"] is None:
            return self._response(
                "I couldn't verify your patient details. "
                "Please provide your details again.",
                "Patient verification is required.",
                "full_name",
            )

        appointments = self.appointment_service.find_patient_appointments(
            state["patient_id"]
        )

        now = datetime.now(IST)
        eligible_appointments = []

        for appointment in appointments:
            if appointment["status"] not in {"pending", "confirmed"}:
                continue

            appointment_time = appointment["appointment_time"]

            if appointment_time.tzinfo is None:
                appointment_time = appointment_time.replace(
                    tzinfo=timezone.utc
                )

            appointment_time = appointment_time.astimezone(IST)

            if appointment_time <= now:
                continue

            appointment["appointment_time_ist"] = appointment_time
            eligible_appointments.append(appointment)

        state["appointments"] = eligible_appointments
        state["step"] = "appointment_selection"

        if not eligible_appointments:
            return self._response(
                f"I couldn't find any upcoming pending or confirmed "
                f"appointments for {state['patient_name']}. "
                "There is nothing available to cancel.",
                "No eligible upcoming appointments found.",
                status="completed",
            )

        appointment_options = []

        for index, appointment in enumerate(
            eligible_appointments,
            start=1,
        ):
            formatted_time = self._format_appointment_time(
                appointment["appointment_time_ist"]
            )

            if appointment["status"] == "pending":
                appointment_type = (
                    "Pending request - awaiting practice confirmation"
                )
            else:
                appointment_type = "Confirmed appointment"

            appointment_options.append(
                f"Option number {index}: {formatted_time} - "
                f"{appointment_type} "
                f"(Reference {appointment['appointment_id']})"
            )

        options = "\n".join(appointment_options)

        return self._response(
            f"I found the following upcoming appointment records "
            f"for {state['patient_name']}:\n\n"
            f"{options}\n\n"
            "Please tell me the option number of the appointment "
            "you would like to withdraw or cancel.",
            "Eligible appointment records retrieved for verified patient.",
            "appointment_selection",
        )

    def _select_appointment(
        self,
        state: dict,
        message: str,
    ) -> dict:
        """Select an appointment by option number or date and time."""

        selection = message.strip()
        appointments = state["appointments"]
        selected = None

        # Combine a previously supplied date with a time-only response.
        pending_date = state.get("pending_appointment_date")

        if pending_date and self._is_time_only_input(selection):
            selection = f"{pending_date} at {selection}"

        # 1. Support numeric and spoken option numbers.
        selected_number = self._extract_option_number(selection)

        if selected_number is not None:
            if 1 <= selected_number <= len(appointments):
                selected = appointments[selected_number - 1]
            else:
                selected = next(
                    (
                        appointment
                        for appointment in appointments
                        if appointment["appointment_id"] == selected_number
                    ),
                    None,
                )

        # 2. Match complete date and time.
        if selected is None:
            normalized_selection = (
                self._normalize_appointment_datetime(selection)
            )

            matches = []

            for appointment in appointments:
                formatted_time = self._format_appointment_time(
                    appointment["appointment_time_ist"]
                )

                normalized_appointment = (
                    self._normalize_appointment_datetime(formatted_time)
                )

                if normalized_selection == normalized_appointment:
                    matches.append(appointment)

            if len(matches) == 1:
                selected = matches[0]

        # 2b. Match date and time when the caller omits the year.
        if selected is None:
            normalized_selection = (
                self._normalize_appointment_datetime(selection)
            )

            selection_parts = [
                part
                for part in normalized_selection.split()
                if part != "at"
            ]

            year_optional_matches = []

            for appointment in appointments:
                formatted_time = self._format_appointment_time(
                    appointment["appointment_time_ist"]
                )

                normalized_appointment = (
                    self._normalize_appointment_datetime(formatted_time)
                )

                appointment_parts = [
                    part
                    for part in normalized_appointment.split()
                    if part != "at"
                ]

                appointment_without_year = [
                    part
                    for part in appointment_parts
                    if not re.fullmatch(r"\d{4}", part)
                ]

                if (
                    selection_parts == appointment_parts
                    or selection_parts == appointment_without_year
                ):
                    year_optional_matches.append(appointment)

            if len(year_optional_matches) == 1:
                selected = year_optional_matches[0]

        # 3. Handle date-only input by asking for the missing time.
        if selected is None:
            normalized_selection = (
                self._normalize_appointment_datetime(selection)
            )

            date_matches = []

            for appointment in appointments:
                formatted_time = self._format_appointment_time(
                    appointment["appointment_time_ist"]
                )

                normalized_appointment = (
                    self._normalize_appointment_datetime(formatted_time)
                )

                appointment_date = normalized_appointment.split(
                    " at ",
                    1,
                )[0]

                if (
                    normalized_selection == appointment_date
                    or appointment_date.startswith(
                        normalized_selection + " "
                    )
                ):
                    date_matches.append(appointment)

            if date_matches:
                matching_dates = {
                    appointment["appointment_time_ist"].date()
                    for appointment in date_matches
                }

                # Do not guess if the same date occurs in multiple years.
                if len(matching_dates) > 1:
                    return self._response(
                        "I found appointments on that date in multiple years. "
                        "Please provide the complete date, including the year.",
                        "Date selection is ambiguous across multiple years.",
                        "appointment_selection",
                    )

                state["pending_appointment_date"] = (
                    self._normalize_appointment_datetime(
                        self._format_appointment_time(
                            date_matches[0]["appointment_time_ist"]
                        )
                    ).split(" at ", 1)[0]
                )

                available_times = [
                    self._format_appointment_time(
                        appointment["appointment_time_ist"]
                    )
                    for appointment in date_matches
                ]

                times_text = "; ".join(available_times)

                return self._response(
                    f"I found appointment records on the date you mentioned: "
                    f"{times_text}. "
                    "Could you please specify the appointment time "
                    "so I can identify the correct one?",
                    "Date identified but appointment time is missing.",
                    "appointment_selection",
                )

        # 4. Preserve support for older 24-hour date formats.
        if selected is None:
            date_formats = [
                "%d-%m-%Y %H:%M",
                "%Y-%m-%d %H:%M",
            ]

            parsed_datetime = None

            for date_format in date_formats:
                try:
                    parsed_datetime = datetime.strptime(
                        selection,
                        date_format,
                    ).replace(tzinfo=IST)
                    break
                except ValueError:
                    continue

            if parsed_datetime is not None:
                matches = [
                    appointment
                    for appointment in appointments
                    if appointment["appointment_time_ist"]
                    == parsed_datetime
                ]

                if len(matches) == 1:
                    selected = matches[0]

        # 5. Reject unrecognised or ambiguous selections.
        if selected is None:
            return self._response(
                "I couldn't identify that appointment. "
                "Please provide its option number or its exact "
                "date and time as displayed.",
                "Appointment selection not found or ambiguous.",
                "appointment_selection",
            )

        # 6. Ask for explicit confirmation before cancellation.
        state["selected_appointment"] = selected
        state["step"] = "cancellation_confirmation"

        formatted_time = self._format_appointment_time(
            selected["appointment_time_ist"]
        )

        if selected["status"] == "pending":
            confirmation_message = (
                f"You selected the appointment request for {formatted_time}, "
                f"with reference number {selected['appointment_id']}. "
                "This request is still awaiting confirmation by the practice. "
                "Would you like to withdraw this request?"
            )
        else:
            confirmation_message = (
                f"You selected the confirmed appointment scheduled for "
                f"{formatted_time}, with reference number "
                f"{selected['appointment_id']}. "
                "Are you sure you want to cancel this appointment?"
            )

        return self._response(
            confirmation_message,
            "Appointment selected; explicit withdrawal or cancellation "
            "confirmation required.",
            "cancellation_confirmation",
        )

    def _confirm_cancellation(
        self,
        session_id: str,
        state: dict,
        message: str,
    ) -> dict:
        """Cancel only after an unambiguous affirmative confirmation."""

        normalized = message.lower().strip()

        # Normalize contractions before removing punctuation.
        normalized = re.sub(
            r"\bdon['’]?t\b",
            "dont",
            normalized,
        )

        normalized = re.sub(
            r"\bcan['’]?t\b",
            "cannot",
            normalized,
        )

        normalized = re.sub(
            r"[^a-z0-9\s]",
            " ",
            normalized,
        )

        normalized = " ".join(normalized.split())

        # Explicit negative responses. Keep the patterns broad enough for
        # natural speech, but give clear negation priority over phrases such
        # as "want to cancel" that may occur inside a negative sentence.
        negative_patterns = [
            r"^no\b",
            r"\b(?:i\s+)?(?:do\s+not|dont)\s+want\s+to\s+"
            r"(?:cancel|withdraw)\b",
            r"\b(?:do\s+not|dont)\s+(?:cancel|withdraw)\b",
            r"\bkeep\s+(?:it|the appointment|my appointment)\b",
            r"\bleave\s+(?:it|the appointment)\s+as\s+it\s+is\b",
            r"\bnot\s+interested\s+in\s+"
            r"(?:cancelling|canceling|withdrawing)\b",
        ]

        affirmative_patterns = [
            r"^(?:yes|yes please|confirm|confirmed)$",
            r"\b(?:go ahead|please proceed)\b",
            r"\b(?:please\s+)?(?:cancel|withdraw)\s+"
            r"(?:it|this|the appointment|my appointment|my request)\b",
            r"\b(?:i\s+)?(?:want to|would like to|need to)\s+"
            r"(?:cancel|withdraw)\b",
        ]

        is_negative = any(
            re.search(pattern, normalized)
            for pattern in negative_patterns
        )

        is_affirmative = any(
            re.search(pattern, normalized)
            for pattern in affirmative_patterns
        )

        # A caller may correct an initial refusal: "No, actually cancel it".
        # Such mixed intent must be clarified rather than acted upon.
        explicit_correction = bool(
            re.search(
                r"^no\b.*\b(?:actually|but|however)\b.*"
                r"\b(?:cancel|withdraw)\b",
                normalized,
            )
        )

        if is_negative and is_affirmative and explicit_correction:
            return self._response(
                "I'm not sure whether you want to cancel. "
                "Please say clearly yes or no.",
                "Conflicting cancellation confirmation detected.",
                "cancellation_confirmation",
            )

        # Negated requests such as "no, I don't want to cancel" must be
        # treated as a refusal, not as an affirmative because they contain
        # the words "want to cancel".
        if is_negative:
            self.sessions.pop(session_id, None)

            return self._response(
                "No problem. Your appointment has not been cancelled. "
                "Is there anything else I can help you with?",
                "Caller declined appointment cancellation.",
                status="completed",
            )

        # Unclear responses must not trigger cancellation.
        if not is_affirmative:
            return self._response(
                "Please confirm whether you want to cancel this "
                "appointment. You can say yes or no.",
                "Explicit cancellation confirmation required.",
                "cancellation_confirmation",
            )

        # Unclear responses must not trigger cancellation.
        if not is_affirmative:
            return self._response(
                "Please confirm whether you want to cancel this "
                "appointment. You can say yes or no.",
                "Explicit cancellation confirmation required.",
                "cancellation_confirmation",
            )

        selected = state["selected_appointment"]

        if selected is None or state["patient_id"] is None:
            self.sessions.pop(session_id, None)

            return self._response(
                "I couldn't complete the cancellation because the "
                "appointment details could not be verified. "
                "Please contact the practice team.",
                "Missing verified patient or appointment details.",
                status="failed",
            )

        try:
            cancelled = self.appointment_service.cancel_appointment(
                appointment_id=selected["appointment_id"],
                patient_id=state["patient_id"],
            )
        except Exception:
            self.sessions.pop(session_id, None)

            return self._response(
                "I'm sorry, but I couldn't process the cancellation "
                "due to a system issue. Please contact the practice team.",
                "Database error during appointment cancellation.",
                status="failed",
            )

        self.sessions.pop(session_id, None)

        if not cancelled:
            return self._response(
                "I couldn't cancel that appointment. Its status may "
                "have changed, or it may no longer be eligible for "
                "cancellation. Please contact the practice team.",
                "Appointment cancellation was not completed.",
                status="failed",
            )

        formatted_time = self._format_appointment_time(
            selected["appointment_time_ist"]
        )

        if selected["status"] == "pending":
            success_message = (
                f"Your appointment request for {formatted_time} "
                f"(reference {selected['appointment_id']}) has been "
                "successfully withdrawn. It was not a confirmed appointment."
            )

            reason = "Pending appointment request successfully withdrawn."

        else:
            success_message = (
                f"Your confirmed appointment scheduled for {formatted_time} "
                f"(reference {selected['appointment_id']}) has been "
                "successfully cancelled."
            )

            reason = "Confirmed appointment successfully cancelled."

        return self._response(
            success_message,
            reason,
            status="completed",
        )

    def process_message(
        self,
        session_id: str,
        message: str,
    ) -> dict | None:
        """Process one turn of an appointment cancellation conversation."""

        if not session_id or not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if not message or not message.strip():
            raise ValueError("User message cannot be empty.")

        session_id = session_id.strip()
        message = message.strip()

        session_lock = self._get_session_lock(session_id)

        with session_lock:
            state = self.sessions.get(session_id)

            # Start only for explicit cancellation intent.
            if state is None:
                if not self._is_cancellation_intent(message):
                    return None

                return self._start_cancellation(session_id)

            lower_message = message.lower().strip().rstrip(".!?")

            # Allow the caller to abandon the cancellation workflow.
            if lower_message in {
                "never mind",
                "nevermind",
                "stop",
                "forget it",
                "abort",
                "cancel request",
                "cancel this request",
            }:
                self.sessions.pop(session_id, None)

                return self._response(
                    "No problem. I have stopped the cancellation request. "
                    "Your appointment has not been cancelled.",
                    "Caller abandoned cancellation workflow.",
                    status="completed",
                )

            step = state["step"]

            # Step 1: Collect the patient's full name.
            if step == "collect_name":
                patient_name = self._clean_full_name_input(message)

                if not self._is_valid_full_name(patient_name):
                    return self._response(
                        "Please provide your full name as registered "
                        "with the practice.",
                        "A valid full name is required.",
                        "full_name",
                    )

                state["patient_name"] = patient_name
                state["step"] = "collect_mobile"

                return self._response(
                    f"Thank you, {state['patient_name']}. "
                    "Please provide your registered 10-digit "
                    "mobile number.",
                    "Patient name collected.",
                    "mobile_number",
                )

            # Step 2: Verify name and registered mobile number.
            if step == "collect_mobile":
                verification = self._verify_patient(
                    state,
                    message,
                )

                if state["patient_id"] is None:
                    return verification

                # Step 3: Retrieve eligible appointments.
                result = self._load_patient_appointments(state)

                if result["status"] == "completed":
                    self.sessions.pop(session_id, None)

                return result

            # Step 4: Select the appointment.
            if step == "appointment_selection":
                return self._select_appointment(
                    state,
                    message,
                )

            # Step 5: Require explicit cancellation confirmation.
            if step == "cancellation_confirmation":
                return self._confirm_cancellation(
                    session_id,
                    state,
                    message,
                )

            # Unknown state: safely terminate the workflow.
            self.sessions.pop(session_id, None)

            return self._response(
                "I'm sorry, the cancellation session encountered "
                "an unexpected issue. Please start again.",
                "Unknown cancellation workflow state.",
                status="failed",
            )
