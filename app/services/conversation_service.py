
import logging
import re
import time
from threading import Lock

from app.core.safety import (
    detect_emergency,
    get_emergency_response,
)
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService

from app.services.appointment_conversation_service import (
    AppointmentConversationService,
)

from app.services.appointment_cancellation_service import (
    AppointmentCancellationService,
)


MAX_HISTORY_MESSAGES = 10
logger = logging.getLogger(__name__)


class ConversationService:
    """Coordinate safety checks, workflows, retrieval and session memory."""

    def __init__(
        self,
        retrieval_service: RetrievalService | None = None,
        llm_service: LLMService | None = None,
        appointment_conversation_service: AppointmentConversationService | None = None,
        appointment_cancellation_service: AppointmentCancellationService | None = None,
    ):
        self.retrieval_service = (
            retrieval_service or RetrievalService()
        )
        self.llm_service = llm_service or LLMService()

        self.appointment_conversation_service = (
            appointment_conversation_service
            or AppointmentConversationService()
        )

        self.appointment_cancellation_service = (
            appointment_cancellation_service
            or AppointmentCancellationService()
        )

        # Conversation history, indexed by session ID.
        self.sessions: dict[str, list[dict[str, str]]] = {}

        # Explicitly provided patient names, indexed by session ID.
        self.patient_names: dict[str, str] = {}

        # Repeat-prescription conversation state.
        self.repeat_prescription_sessions: dict[str, dict] = {}

        # Protect shared conversation history.
        self.lock = Lock()

    def _get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return a copy of recent conversation history."""

        with self.lock:
            history = self.sessions.get(session_id, [])
            return history[-MAX_HISTORY_MESSAGES:].copy()

    def _save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Save the latest conversation turn."""

        with self.lock:
            history = self.sessions.setdefault(session_id, [])

            history.extend(
                [
                    {
                        "role": "user",
                        "content": user_message,
                    },
                    {
                        "role": "assistant",
                        "content": assistant_message,
                    },
                ]
            )

            self.sessions[session_id] = history[-MAX_HISTORY_MESSAGES:]

    @staticmethod
    def _is_explicit_booking_request(message: str) -> bool:
        """Identify requests to make appointments, not informational questions."""

        normalized = message.lower().strip()

        informational_patterns = [
            r"^how\s+(do|can|would)\s+i\s+book\b",
            r"^how\s+(does|do)\s+.*\b(book|schedule)\b",
            r"^(what|which)\s+.*\b(appointment|booking)\b",
            r"^(can|do)\s+i\s+.*\b(need|require)\s+an?\s+appointment\b",
            r"^explain\b.*\b(appointment|booking)\b",
        ]

        if any(
            re.search(pattern, normalized)
            for pattern in informational_patterns
        ):
            return False

        action_pattern = (
            r"\b(book|booking|schedule|scheduling|"
            r"arrange|reserve|make)\b"
        )

        appointment_pattern = (
            r"\b(appointment|appointments|appointmant|"
            r"aapointemnt|appointement|appointmnt|booking)\b"
        )

        return bool(
            re.search(action_pattern, normalized)
            and re.search(appointment_pattern, normalized)
        )

    @staticmethod
    def _extract_patient_name(message: str) -> str | None:
        """Extract a name explicitly introduced by the caller."""

        match = re.search(
            r"\bmy name is\s+"
            r"([A-Za-z][A-Za-z'’-]*"
            r"(?:\s+[A-Za-z][A-Za-z'’-]*){0,3})"
            r"(?=$|[,.!?])",
            message,
            flags=re.IGNORECASE,
        )

        if not match:
            return None

        return match.group(1).strip()

    def _process_repeat_prescription(
        self,
        session_id: str,
        message: str,
        known_patient_name: str | None = None,
    ) -> dict | None:
        """Handle repeat-prescription requests across conversation turns."""

        state = self.repeat_prescription_sessions.get(session_id)

        if state is None:
            if not re.search(
                r"\b(repeat prescription|repeat prescription request|"
                r"repeat medication)\b",
                message,
                re.IGNORECASE,
            ):
                return None

            state = {
                "step": "collect_name",
                "patient_name": known_patient_name,
                "medication_name": None,
            }

            self.repeat_prescription_sessions[session_id] = state

            if known_patient_name:
                state["step"] = "collect_medication"

                answer = (
                    f"Thank you, {known_patient_name}. "
                    "Which medication would you like to request "
                    "a repeat prescription for?"
                )
            else:
                answer = (
                    "Certainly. Could you please provide "
                    "your full name?"
                )

            return {
                "answer": answer,
                "grounded": True,
                "answered": False,
                "reason": "Repeat-prescription request started.",
                "status": "collecting_repeat_prescription",
                "sources": [],
            }

        lower_message = message.lower().strip()

        if re.fullmatch(
            r"(cancel|cancel it|never mind|nevermind|stop)",
            lower_message.rstrip(".!?"),
        ):
            self.repeat_prescription_sessions.pop(session_id, None)

            return {
                "answer": (
                    "No problem. I have stopped this repeat-prescription "
                    "request. Is there anything else I can help you with?"
                ),
                "grounded": True,
                "answered": True,
                "reason": "Repeat-prescription request cancelled.",
                "status": "completed",
                "sources": [],
            }

        if state["step"] == "collect_name":
            patient_name = (
                self._extract_patient_name(message) or message.strip()
            )

            if not re.fullmatch(
                r"[A-Za-z][A-Za-z'’-]*"
                r"(?:\s+[A-Za-z][A-Za-z'’-]*){1,3}",
                patient_name,
            ):
                return {
                    "answer": "Could you please provide your full name?",
                    "grounded": True,
                    "answered": False,
                    "reason": "A valid full name is required.",
                    "status": "collecting_repeat_prescription",
                    "sources": [],
                }

            state["patient_name"] = patient_name
            state["step"] = "collect_medication"

            return {
                "answer": (
                    f"Thank you, {patient_name}. "
                    "Which medication would you like to request "
                    "a repeat prescription for?"
                ),
                "grounded": True,
                "answered": False,
                "reason": "Patient name collected.",
                "status": "collecting_repeat_prescription",
                "sources": [],
            }

        if state["step"] == "collect_medication":
            if re.fullmatch(
                r"(yes|no|okay|ok|thanks|thank you)",
                lower_message.rstrip(".!?"),
            ):
                return {
                    "answer": (
                        "Could you please tell me the name "
                        "of the medication?"
                    ),
                    "grounded": True,
                    "answered": False,
                    "reason": "Medication name is still required.",
                    "status": "collecting_repeat_prescription",
                    "sources": [],
                }

            state["medication_name"] = message.strip()
            state["step"] = "confirm"

            return {
                "answer": (
                    f"Just to confirm, {state['patient_name']}, "
                    f"you are requesting a repeat prescription for "
                    f"{state['medication_name']}. Is that correct?"
                ),
                "grounded": True,
                "answered": False,
                "reason": "Repeat-prescription details collected.",
                "status": "collecting_repeat_prescription",
                "sources": [],
            }

        if state["step"] == "confirm":
            affirmative = {
                "yes",
                "yes please",
                "correct",
                "that's correct",
                "that is correct",
                "yes that's correct",
                "yes that is correct",
                "please proceed",
                "go ahead",
                "submit it",
            }

            negative = {
                "no",
                "no thanks",
                "incorrect",
                "that's incorrect",
                "that is incorrect",
                "that's wrong",
                "that is wrong",
            }

            normalized = message.lower().strip().rstrip(".!?")

            if normalized in negative:
                state["step"] = "collect_medication"
                state["medication_name"] = None

                return {
                    "answer": (
                        "No problem. Please tell me the correct "
                        "medication name."
                    ),
                    "grounded": True,
                    "answered": False,
                    "reason": "Caller rejected the medication details.",
                    "status": "collecting_repeat_prescription",
                    "sources": [],
                }

            if normalized not in affirmative:
                return {
                    "answer": (
                        "Please confirm whether the repeat-prescription "
                        "details are correct. You can say yes or no."
                    ),
                    "grounded": True,
                    "answered": False,
                    "reason": "Confirmation is required.",
                    "status": "collecting_repeat_prescription",
                    "sources": [],
                }

            patient_name = state["patient_name"]
            medication_name = state["medication_name"]

            self.repeat_prescription_sessions.pop(session_id, None)

            return {
                "answer": (
                    f"Thank you, {patient_name}. I have captured your "
                    f"request for a repeat prescription of "
                    f"{medication_name} in this demo. It has not been "
                    "sent to a pharmacy or the practice. Please contact "
                    "the practice team to complete your request."
                ),
                "grounded": True,
                "answered": False,
                "reason": (
                    "Demo repeat-prescription conversation completed; "
                    "no external submission."
                ),
                "status": "completed",
                "sources": [],
            }

        return None

    def process_message(
        self,
        session_id: str,
        message: str,
        known_patient_name: str | None = None,
    ) -> dict | None:
        """Process one caller message and return a receptionist response."""

        if not session_id or not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if not message or not message.strip():
            raise ValueError("User message cannot be empty.")

        session_id = session_id.strip()
        message = message.strip()

        extracted_name = self._extract_patient_name(message)

        if extracted_name:
            with self.lock:
                self.patient_names[session_id] = extracted_name

        # 1. Emergency handling always takes priority.
        if detect_emergency(message):
            self.appointment_conversation_service.cancel_session(
                session_id
            )

            self.appointment_cancellation_service.cancel_session(
                session_id
            )

            self.repeat_prescription_sessions.pop(
                session_id,
                None,
            )

            answer = get_emergency_response()

            self._save_turn(
                session_id,
                message,
                answer,
            )

            return {
                "session_id": session_id,
                "answer": answer,
                "grounded": None,
                "answered": False,
                "reason": (
                    "Emergency phrase detected. "
                    "Normal processing skipped."
                ),
                "status": "emergency",
                "sources": [],
            }

        # 2. Cancellation has priority over every normal workflow.
        #
        # Existing cancellation sessions must always be processed by
        # AppointmentCancellationService, even when the caller's next
        # response does not contain the word "appointment".
        #
        # New cancellation requests are also routed here before booking,
        # repeat prescriptions or the general LLM.
        cancellation_result = (
            self.appointment_cancellation_service.process_message(
                session_id=session_id,
                message=message,
            )
        )

        if cancellation_result is not None:
            self._save_turn(
                session_id,
                message,
                cancellation_result["answer"],
            )

            return {
                "session_id": session_id,
                **cancellation_result,
            }

        # 3. Repeat-prescription workflow.
        with self.lock:
            current_patient_name = self.patient_names.get(session_id)

        repeat_result = self._process_repeat_prescription(
            session_id=session_id,
            message=message,
            known_patient_name=current_patient_name,
        )

        if repeat_result is not None:
            self._save_turn(
                session_id,
                message,
                repeat_result["answer"],
            )

            return {
                "session_id": session_id,
                **repeat_result,
            }

        # 4. Structured appointment booking workflow.
        with self.lock:
            current_patient_name = self.patient_names.get(session_id)

        appointment_result = (
            self.appointment_conversation_service.process_message(
                session_id=session_id,
                message=message,
                known_patient_name=current_patient_name,
            )
        )

        if appointment_result is not None:
            self._save_turn(
                session_id,
                message,
                appointment_result["answer"],
            )

            return {
                "session_id": session_id,
                **appointment_result,
            }

        # 5. Prevent unhandled booking requests reaching the general LLM.
        if self._is_explicit_booking_request(message):
            answer = (
                "I'd be happy to help you book an appointment. "
                "I couldn't understand your request clearly. "
                "Could you please repeat or rephrase it?"
            )

            self._save_turn(
                session_id,
                message,
                answer,
            )

            return {
                "session_id": session_id,
                "answer": answer,
                "grounded": False,
                "answered": False,
                "reason": (
                    "Explicit booking request was not handled by "
                    "the structured appointment workflow."
                ),
                "status": "clarification_required",
                "sources": [],
                "expected_input": "booking_request",
            }

        # 6. General RAG conversation.
        history = self._get_history(session_id)

        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()

        retrieved_chunks = self.retrieval_service.retrieve(
            query=message,
            top_k=3,
        )

        retrieval_time = time.perf_counter() - retrieval_start

        llm_start = time.perf_counter()

        result = self.llm_service.generate_response(
            message=message,
            retrieved_chunks=retrieved_chunks,
            conversation_history=history,
        )

        llm_time = time.perf_counter() - llm_start
        total_time = time.perf_counter() - total_start

        logger.info(
            "RAG pipeline latency | retrieval=%.3fs | "
            "llm=%.3fs | retrieval_and_llm=%.3fs | chunks=%d",
            retrieval_time,
            llm_time,
            total_time,
            len(retrieved_chunks),
        )

        self._save_turn(
            session_id,
            message,
            result.answer,
        )

        sources = [
            {
                "id": chunk["id"],
                "source": chunk["source"],
                "category": chunk["category"],
                "similarity": chunk["similarity"],
            }
            for chunk in retrieved_chunks
        ]

        return {
            "session_id": session_id,
            "answer": result.answer,
            "grounded": result.grounded,
            "answered": result.answered,
            "reason": result.reason,
            "status": "completed",
            "sources": sources,
        }
