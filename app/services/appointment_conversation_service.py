import logging
import re
from datetime import datetime, time
from difflib import SequenceMatcher
from threading import Lock
from zoneinfo import ZoneInfo

from app.schemas.appointments import AppointmentRequest
from app.services.appointment_service import AppointmentService
from app.services.datetime_parser import DateTimeParserService
from app.services.patient_identity import (
    normalize_indian_phone,
    normalize_patient_name,
)

logger = logging.getLogger(__name__)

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

    @staticmethod
    def _extract_corrected_patient_name(message: str) -> str | None:
        """Extract a patient's name from an explicit identity correction."""

        text = message.strip().replace("’", "'")

        patterns = [
            r"^(?:actually\s+)?(?:i am|i'm|this is)\s+(.+)$",
            r"^(?:actually[,\s]+)?(?:the\s+)?patient(?:'s)?\s+name\s+is\s+(.+)$",
            r"^(?:actually\s+)?(?:the\s+)?correct\s+name\s+is\s+(.+)$",
            r"^(?:i gave you the wrong name|i gave the wrong name)"
            r"\s*[,;:]?\s*(?:it is|it's|the correct name is)?\s*(.+)$",
        ]

        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)

            if match:
                name = match.group(1).strip(" .,!?")

                name = re.sub(
                    r"\s+only$",
                    "",
                    name,
                    flags=re.IGNORECASE,
                ).strip()

                if 2 <= len(name) <= 150:
                    return name

        return None
    
    @staticmethod
    def _classify_confirmation(message: str) -> str | None:
        """Classify natural affirmative and negative responses."""

        normalized = message.lower().strip()

        # Normalise apostrophes and punctuation.
        normalized = normalized.replace("’", "'")
        normalized = re.sub(r"(?<=[a-z])'(?=[a-z])", "", normalized)
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = " ".join(normalized.split())

        if not normalized:
            return None

        words = normalized.split()

        # Define all phrases before performing classification.
        negative_phrases = {
            "no",
            "no thanks",
            "no thank you",
            "incorrect",
            "wrong",
            "thats incorrect",
            "that is incorrect",
            "thats wrong",
            "that is wrong",
            "thats not correct",
            "that is not correct",
            "not correct",
            "not right",
            "not at all",
            "i disagree",
            "i dont agree",
            "cancel",
            "cancel it",
            "cancel the request",
            "stop",
            "no thats not correct",
            "no that is not correct",
            "no its not correct",
            "no it is not correct",
        }

        affirmative_phrases = {
            "yes",
            "yes yes",
            "yes please",
            "yes thank you",
            "correct",
            "thats correct",
            "that is correct",
            "its correct",
            "it is correct",
            "its correct yes",
            "it is correct yes",
            "agree",
            "i agree",
            "agree its correct",
            "agree it is correct",
            "yes thats correct",
            "yes that is correct",
            "yes its correct",
            "yes it is correct",
            "thats right",
            "that is right",
            "yes thats right",
            "yes that is right",
            "confirmed",
            "absolutely",
            "yes absolutely",
            "thats fine",
            "that is fine",
            "looks good",
            "sounds good",
            "go ahead",
            "please proceed",
            "proceed",
            "please submit",
            "submit it",
            "submit the request",
        }

        # Negative instructions take priority.
        if normalized in negative_phrases:
            return "no"

        negative_instructions = (
            "dont submit",
            "do not submit",
            "dont proceed",
            "do not proceed",
            "dont book",
            "do not book",
            "dont confirm",
            "do not confirm",
        )

        if any(phrase in normalized for phrase in negative_instructions):
            return "no"

        # Recognise exact affirmative phrases.
        if normalized in affirmative_phrases:
            return "yes"

        # Recognise longer affirmative responses.
        affirmative_starts = {
            "yes",
            "yeah",
            "yep",
            "yup",
            "sure",
            "certainly",
            "absolutely",
            "correct",
            "confirmed",
            "agree",
        }

        if words[0] in affirmative_starts:
            return "yes"

        return None

    def _parse_phone(self, message: str) -> str | None:
        """Extract and validate an Indian mobile number."""

        digits = re.sub(r"\D", "", message)

        try:
            return normalize_indian_phone(digits)
        except ValueError:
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

    @staticmethod
    def _normalize_appointment_spelling(message: str) -> str:
        """Correct minor spelling errors in the word appointment."""

        def correct_word(match: re.Match) -> str:
            word = match.group(0)

            similarity = SequenceMatcher(
                None,
                word.lower(),
                "appointment",
            ).ratio()

            if similarity >= 0.78:
                return "appointment"

            return word

        return re.sub(
            r"\b[a-zA-Z]{9,13}\b",
            correct_word,
            message,
        )

    def process_message(
        self,
        session_id: str,
        message: str,
        known_patient_name: str | None = None,
    ) -> dict | None:
        """Handle appointment workflow messages."""

        message = message.strip()

        if not message:
            return None

        lower_message = self._normalize_appointment_spelling(message).lower()

        session_lock = self._get_session_lock(session_id)

        with session_lock:
            state = self.sessions.get(session_id)

            # Start a new appointment workflow.
            if state is None:
                booking_patterns = [
                    r"^\s*(?:please\s+)?(?:book|schedule|make)\s+(?:me\s+)?(?:an?\s+)?(?:new\s+)?appointment\b",
                    r"\b(?:i want to|i need to|i'd like to|i would like to)\s+(?:book|schedule|make)\s+(?:me\s+)?(?:an?\s+)?(?:new\s+)?appointment\b",
                    r"^\s*(?:i want|i need|i'd like|i would like)\s+(?:an?\s+)?(?:new\s+)?appointment\b",
                    r"\b(?:can|could) you\s+(?:book|schedule|make)\s+(?:me\s+)?(?:an?\s+)?(?:new\s+)?appointment\b",
                    r"\b(?:another|one more|a further)\s+appointment\b",
                ]

                appointment_intent = any(
                    re.search(pattern, lower_message)
                    for pattern in booking_patterns
                )

                if not appointment_intent:
                    return None

                self.sessions[session_id] = {
                    "step": (
                        "collect_phone"
                        if known_patient_name
                        else "collect_patient_type"
                    ),
                    "patient_type": (
                        "existing" if known_patient_name else None
                    ),
                    "patient_id": None,
                    "patient_name": known_patient_name,
                    "phone_number": None,
                    "appointment_date": None,
                    "appointment_clock": None,
                    "appointment_time": None,
                    "datetime_expression": None,
                    "datetime_clarification_question": None,
                    "reason": None,
                }

                if known_patient_name:
                    return self._response(
                        f"Certainly, {known_patient_name}. "
                        "Could you provide your 10-digit Indian mobile number?",
                        "Appointment request initiated with previously provided patient name.",
                        "phone",
                    )

                return self._response(
                    "Certainly. Is the person who needs the appointment "
                    "a new or existing patient at Demo Riverside GP Practice?",
                    "Appointment request initiated.",
                    "patient_type",
                )

            # Allow the caller to cancel the workflow.
            if re.search(
                r"\b(cancel|stop|never mind)\b",
                lower_message,
            ):
                del self.sessions[session_id]

                return self._response(
                    "Certainly. I've stopped the appointment request. "
                    "No appointment request has been submitted.",
                    "Caller cancelled the appointment workflow.",
                )

            step = state["step"]

            # A failed or uncertain submission must never be retried
            # automatically or passed to the general LLM workflow.
            if step == "submission_error":
                return {
                    "answer": (
                        "I still cannot verify whether your appointment "
                        "request was saved. Please contact the practice "
                        "to check before making another request."
                    ),
                    "grounded": False,
                    "answered": False,
                    "reason": (
                        "Appointment submission outcome remains uncertain."
                    ),
                    "status": "error",
                    "sources": [],
                    "expected_input": "none",
                }


            is_datetime_step = step in {
                "collect_datetime",
                "confirm_datetime",
            }

            # Identify whether the patient is new or existing.
            if step == "collect_patient_type":
                normalized = re.sub(
                    r"[^a-z\s]",
                    " ",
                    lower_message,
                )
                normalized = " ".join(normalized.split())

                new_phrases = {
                    "new",
                    "new patient",
                    "i am new",
                    "im new",
                    "i am a new patient",
                    "im a new patient",
                    "the patient is new",
                    "patient is new",
                    "first time",
                    "first time patient",
                    "never visited before",
                }

                existing_phrases = {
                    "existing",
                    "existing patient",
                    "already registered",
                    "already a patient",
                    "registered patient",
                    "i am existing",
                    "im an existing patient",
                    "the patient is existing",
                    "patient is existing",
                    "the patient is already registered",
                }

                if normalized in new_phrases:
                    state["patient_type"] = "new"
                    state["step"] = "collect_name"

                    return self._response(
                        "No problem. Who is the appointment for? "
                        "Please provide the patient's full name.",
                        "Caller identified as a new patient.",
                        "name",
                    )

                if normalized in existing_phrases:
                    state["patient_type"] = "existing"
                    state["step"] = "collect_existing_lookup"

                    return self._response(
                        "Please provide the patient's registered "
                        "10-digit mobile number.",
                        "Caller identified as an existing patient.",
                        "patient_id_or_mobile",
                    )

                return self._response(
                    "Please tell me whether the patient is new or "
                    "already registered with our practice.",
                    "Patient type could not be identified.",
                    "patient_type",
                )

                        # Look up an existing patient by Patient ID or mobile.
            if step == "collect_existing_lookup":
                register_new = re.search(
                    r"\b(?:register|create|add)\b.*\bnew patient\b",
                    lower_message,
                )

                if register_new:
                    state["patient_id"] = None
                    state["patient_name"] = None
                    state["phone_number"] = None
                    state["patient_type"] = "new"
                    state["step"] = "collect_name"

                    return self._response(
                        "Certainly. I'll register this as a new patient. "
                        "Please provide the patient's full name.",
                        "User requested new patient registration.",
                        "name",
                    )

                lookup = message.strip()

                patient = None
                matches = []

                if re.fullmatch(r"DRGP\d{3,}", lookup, re.IGNORECASE):
                    patient = self.appointment_service.find_patient_by_id(
                        lookup
                    )

                    if patient is None:
                        return self._response(
                            "I couldn't find a matching patient record. "
                            "Please provide the registered 10-digit mobile number.",
                            "Patient ID not found.",
                            "patient_id_or_mobile",
                        )

                    matches = [patient]

                else:
                    phone = self._parse_phone(lookup)

                    if not phone:
                        return self._response(
                            "Please provide a valid 10-digit Indian mobile number.",
                            "Invalid patient lookup input.",
                            "patient_id_or_mobile",
                        )

                    matches = (
                        self.appointment_service.find_patients_by_phone(
                            phone
                        )
                    )

                    if not matches:
                        return self._response(
                            "I couldn't find a patient registered "
                            "with that mobile number. Please check "
                            "the number and try again.",
                            "No patient found for mobile number.",
                            "patient_id_or_mobile",
                        )

                if len(matches) == 1:
                    patient = matches[0]

                    state["patient_id"] = int(
                        patient["patient_id"][4:]
                    )
                    state["patient_name"] = patient["patient_name"]
                    state["phone_number"] = patient["phone_number"]
                    state["step"] = "confirm_existing_patient"

                    return self._response(
                        f"I found the patient record for "
                        f"{patient['patient_name']}. "
                        "Is this the person the appointment is for?",
                        "Existing patient identified; awaiting confirmation.",
                        "confirmation",
                    )

                state["matching_patients"] = matches
                state["step"] = "collect_existing_patient_selection"

                patient_options = "; ".join(
                    p["patient_name"] for p in matches
                )

                return self._response(
                    "I found multiple patients registered with "
                    f"that mobile number: {patient_options}. "
                    "Please tell me the patient's full name "
                    "for whom the appointment is required.",
                    "Multiple family members found for mobile number.",
                    "patient_selection",
                )

            # Select the correct family member.
            if step == "collect_existing_patient_selection":
                matches = state["matching_patients"]
                selection = message.strip().rstrip(".,!?;:").casefold()

                selected = next(
                    (
                        p for p in matches
                        if p["patient_id"].casefold() == selection
                    ),
                    None,
                )

                if selected is None:
                    name_matches = [
                        p for p in matches
                        if normalize_patient_name(p["patient_name"])
                        == normalize_patient_name(
                            message.strip().rstrip(".,!?;:")
                        )
                    ]

                    if len(name_matches) == 1:
                        selected = name_matches[0]

                if selected is None:
                    return self._response(
                        "I couldn't identify the patient from that "
                        "response. Please provide the patient's exact full name.",
                        "Patient selection was ambiguous or invalid.",
                        "patient_selection",
                    )

                state["patient_id"] = int(
                    selected["patient_id"][4:]
                )
                state["patient_name"] = selected["patient_name"]
                state["phone_number"] = selected["phone_number"]
                state["step"] = "confirm_existing_patient"

                return self._response(
                    f"Is the appointment for "
                    f"{selected['patient_name']}?",
                    "Family member selected; awaiting confirmation.",
                    "confirmation",
                )

            # Confirm the selected existing patient.
            if step == "confirm_existing_patient":
                # Detect an explicit request to book for another family member.
                family_member_request = re.search(
                    r"\b(?:family member|my wife|my husband|my spouse|"
                    r"my daughter|my son|my mother|my father|my parent|"
                    r"my sister|my brother|on behalf of my)\b",
                    lower_message,
                )

                if family_member_request:
                    state["patient_id"] = None
                    state["patient_name"] = None
                    state["phone_number"] = None
                    state["patient_type"] = "new"
                    state["step"] = "collect_name"

                    return self._response(
                        "Certainly. The appointment will be for another family "
                        "member. Please provide their full name.",
                        "Caller requested an appointment for another family member.",
                        "name",
                    )

                confirmation = self._classify_confirmation(message)

                if confirmation == "yes":
                    state["step"] = "collect_datetime"

                    return self._response(
                        f"Thank you. The appointment is for "
                        f"{state['patient_name']}. What date and time "
                        "would you prefer?",
                        "Existing patient confirmed.",
                        "date_time",
                    )

                if confirmation == "no":
                    register_new = re.search(
                        r"\b(?:register|create|add)\b.*\bnew patient\b",
                        lower_message,
                    )

                    state["patient_id"] = None
                    state["patient_name"] = None
                    state["phone_number"] = None

                    if register_new:
                        state["patient_type"] = "new"
                        state["step"] = "collect_name"

                        return self._response(
                            "Certainly. I'll register this as a new patient. "
                            "Please provide the patient's full name.",
                            "User requested new patient registration.",
                            "name",
                        )

                    state["step"] = "collect_existing_lookup"

                    return self._response(
                        "No problem. Please provide the correct "
                        "registered 10-digit mobile number.",
                        "Existing patient selection rejected.",
                        "patient_id_or_mobile",
                    )

                return self._response(
                    "Please confirm whether the appointment is for "
                    f"{state['patient_name']}. Say yes or no.",
                    "Existing patient confirmation required.",
                    "confirmation",
                )

            
            # Confirm a new family member sharing an existing mobile number.
            if step == "confirm_family_member":

                # First check whether the caller is correcting the patient name.
                corrected_name = self._extract_corrected_patient_name(
                    message
                )

                if corrected_name:
                    matches = (
                        self.appointment_service.find_patients_by_phone(
                            state["phone_number"]
                        )
                    )

                    exact_matches = [
                        patient for patient in matches
                        if normalize_patient_name(patient["patient_name"])
                        == normalize_patient_name(corrected_name)
                    ]

                    # One matching record: verify this existing patient.
                    if len(exact_matches) == 1:
                        patient = exact_matches[0]

                        state["patient_id"] = int(
                            patient["patient_id"][4:]
                        )
                        state["patient_name"] = patient["patient_name"]
                        state["patient_type"] = "existing"
                        state["step"] = "confirm_existing_patient"

                        return self._response(
                            f"I found an existing patient record for "
                            f"{patient['patient_name']}. "
                            "Is this the person the appointment is for?",
                            "Corrected name matched an existing patient.",
                            "confirmation",
                        )

                    # Multiple records: use the existing selection workflow.
                    if len(exact_matches) > 1:
                        state["matching_patients"] = exact_matches
                        state["step"] = "collect_existing_patient_selection"

                        patient_options = "; ".join(
                            patient["patient_name"]
                            for patient in exact_matches
                        )

                        return self._response(
                            "I found multiple patient records matching "
                            f"that name: {patient_options}. Please provide "
                            "the patient's exact full name.",
                            "Multiple patient records matched corrected name.",
                            "patient_selection",
                        )

                    # No match: do not silently register a new patient.
                    state["patient_name"] = corrected_name

                    return self._response(
                        f"I couldn't find {corrected_name} registered "
                        "under this mobile number. Is this person a "
                        "different family member sharing the number? "
                        "Please say yes or no.",
                        "Corrected name not found; clarification required.",
                        "confirmation",
                    )

                confirmation = self._classify_confirmation(message)

                if confirmation == "yes":
                    state["patient_id"] = None
                    state["patient_type"] = "new"
                    state["step"] = "collect_datetime"

                    return self._response(
                        f"Thank you. I'll create a separate patient "
                        f"record for {state['patient_name']} using "
                        "this shared mobile number. What date and "
                        "time would you prefer?",
                        "New family member confirmed.",
                        "date_time",
                    )

                if confirmation == "no":
                    state["patient_name"] = None
                    state["phone_number"] = None
                    state["patient_id"] = None
                    state["step"] = "collect_name"

                    return self._response(
                        "No problem. Please provide the correct "
                        "patient's full name.",
                        "Family relationship not confirmed; requesting corrected name.",
                        "name",
                    )

                return self._response(
                    f"Is {state['patient_name']} a family member "
                    "sharing this mobile number? Please say yes or no.",
                    "Family member confirmation required.",
                    "confirmation",
                )

            # Collect patient name.
            if step == "collect_name":
                patient_name = re.sub(
                    r"^.*?\bfull\s+name\s+is\s+",
                    "",
                    message,
                    flags=re.IGNORECASE,
                ).strip()

                patient_name = re.sub(
                    r"^(?:my name is|i am|i'm|this is|name is)\s+",
                    "",
                    patient_name,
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

            
            # Confirm mobile number and check for an existing patient.
            if step == "confirm_phone":
                confirmation = self._classify_confirmation(message)

                if confirmation == "yes":
                    matches = (
                        self.appointment_service.find_patients_by_phone(
                            state["phone_number"]
                        )
                    )

                    exact_matches = [
                        patient for patient in matches
                        if normalize_patient_name(patient["patient_name"])
                        == normalize_patient_name(state["patient_name"])
                    ]

                    # Exactly one matching patient: reuse the record.
                    if len(exact_matches) == 1:
                        patient = exact_matches[0]

                        state["patient_id"] = int(
                            patient["patient_id"][4:]
                        )
                        state["patient_name"] = patient["patient_name"]
                        state["step"] = "confirm_existing_patient"

                        return self._response(
                            f"I found an existing patient record for "
                            f"{patient['patient_name']}. "
                            "Is this the person the appointment is for?",
                            "Existing patient found using mobile number.",
                            "confirmation",
                        )

                    # Multiple records with the same name and number.
                    if len(exact_matches) > 1:
                        state["matching_patients"] = exact_matches
                        state["step"] = "collect_existing_patient_selection"

                        patient_options = "; ".join(
                            p["patient_name"] for p in exact_matches
                        )

                        return self._response(
                            "I found multiple matching patient records: "
                            f"{patient_options}. Please provide the "
                            "patient's exact full name.",
                            "Multiple matching patient records found.",
                            "patient_selection",
                        )

                    # The number exists, but under another person's name.
                    if matches:
                        existing_names = ", ".join(
                            sorted({
                                patient["patient_name"]
                                for patient in matches
                            })
                        )

                        state["step"] = "confirm_family_member"

                        return self._response(
                            f"This mobile number is already registered "
                            f"under {existing_names}. Is "
                            f"{state['patient_name']} a family member "
                            "who shares this mobile number?",
                            "Different patient name found for shared mobile number.",
                            "confirmation",
                        )

                    # No existing record: continue as a new patient.
                    state["patient_id"] = None
                    state["step"] = "collect_datetime"

                    return self._response(
                        "Thank you. What date and time would you "
                        "prefer? For example, 15 December 2026 "
                        "at 10:30 AM.",
                        "Mobile number confirmed; no existing patient found.",
                        "date_time",
                    )

                if confirmation == "no":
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
                previous_clarification_question = state.get(
                    "datetime_clarification_question"
                )

                # Handle clear yes/no confirmations directly.
                # Any other response may be a date/time correction,
                # so allow the parser to interpret it.
                if step == "confirm_datetime":
                    confirmation = self._classify_confirmation(message)

                    if confirmation == "yes":
                        state["step"] = "collect_reason"

                        return self._response(
                            "Thank you. Could you briefly tell me "
                            "the reason for your appointment?",
                            "Appointment date and time confirmed.",
                            "reason",
                        )

                    if confirmation == "no":
                        state["step"] = "collect_datetime"

                        return self._response(
                            "No problem. What would you like to change "
                            "about the date or time?",
                            "Caller requested a date/time correction.",
                            "date_time",
                        )

                    # Do not return here. The caller may be correcting
                    # the date or time rather than confirming it.

                # Preserve the original expression and caller's
                # subsequent clarification/correction.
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
                        previous_clarification_question
                    ),
                )

                # The parser needs more information or could not
                # confidently interpret the caller's response.
                if parser_result.status in {
                    "needs_clarification",
                    "unparseable",
                }:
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
                        or "Could you please clarify your preferred "
                        "appointment date and exact time?"
                    )

                    state["datetime_clarification_question"] = (
                        clarification_question
                    )
                    state["step"] = "collect_datetime"

                    return self._response(
                        clarification_question,
                        "Appointment date/time requires clarification.",
                        "date_time",
                    )

                appointment_date = parser_result.appointment_date
                appointment_clock = parser_result.appointment_time

                if not appointment_date or not appointment_clock:
                    state["step"] = "collect_datetime"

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
                    state["datetime_clarification_question"] = (
                        "That date and time have already passed. "
                        "Please suggest a future appointment."
                    )
                    state["step"] = "collect_datetime"

                    return self._response(
                        state["datetime_clarification_question"],
                        "Requested appointment is in the past.",
                        "date_time",
                    )

                if validation_error == "closed_day":
                    state["datetime_clarification_question"] = (
                        "The practice is closed on weekends. "
                        "Please suggest a Monday to Friday appointment."
                    )
                    state["step"] = "collect_datetime"

                    return self._response(
                        state["datetime_clarification_question"],
                        "Requested appointment falls on a weekend.",
                        "date_time",
                    )

                if validation_error == "outside_hours":
                    state["datetime_clarification_question"] = (
                        "The practice is open Monday to Friday, "
                        "from 9 AM to 5 PM. Please suggest a time "
                        "within those hours."
                    )
                    state["step"] = "collect_datetime"

                    return self._response(
                        state["datetime_clarification_question"],
                        "Requested appointment is outside practice hours.",
                        "date_time",
                    )

                if validation_error:
                    state["datetime_clarification_question"] = (
                        "I couldn't validate that date and time. "
                        "Could you please repeat your preference?"
                    )
                    state["step"] = "collect_datetime"

                    return self._response(
                        state["datetime_clarification_question"],
                        "Invalid appointment date/time.",
                        "date_time",
                    )

                if appointment_time is None:
                    state["step"] = "collect_datetime"
                    return self._response(
                        "I couldn't confirm the appointment date and time. "
                        "Could you please repeat your preference?",
                        "Appointment date/time is missing.",
                        "date_time",
                    )

                # The date and time are valid. Ask the caller to confirm.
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

                if appointment_time is None:
                    state["step"] = "collect_datetime"
                    return self._response(
                        "I need to confirm your appointment date and time first. "
                        "Could you please provide it again?",
                        "Appointment date/time is missing.",
                        "date_time",
                    )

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
                confirmation = self._classify_confirmation(message)

                if confirmation == "no":
                    del self.sessions[session_id]

                    return self._response(
                        "No problem. Your appointment request "
                        "has not been submitted.",
                        "Caller declined final submission.",
                    )

                if confirmation == "yes":
                    request = AppointmentRequest(
                        patient_name=state["patient_name"],
                        phone_number=state["phone_number"],
                        appointment_time=state["appointment_time"],
                        reason=state["reason"],
                    )

                    try:
                        result = self.appointment_service.create_request(
                            request,
                            patient_id=state.get("patient_id"),
                        )
                    except Exception:
                        logger.exception(
                            "Appointment submission failed for session %s",
                            session_id,
                        )

                        state["step"] = "submission_error"

                        return {
                            "answer": (
                                "I'm sorry, but I couldn't confirm that "
                                "your appointment request was saved. "
                                "Please contact the practice to verify "
                                "the request before trying again."
                            ),
                            "grounded": False,
                            "answered": False,
                            "reason": (
                                "Appointment persistence could not "
                                "be confirmed."
                            ),
                            "status": "error",
                            "sources": [],
                            "expected_input": "none",
                        }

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
                    "Please confirm whether I should submit your "
                    "appointment request. Please say yes or no.",
                    "Final submission confirmation required.",
                    "confirmation",
                )

        return None
