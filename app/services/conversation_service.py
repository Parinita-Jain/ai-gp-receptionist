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


MAX_HISTORY_MESSAGES = 10


class ConversationService:
    """Coordinate safety checks, retrieval, LLM responses and session memory."""

    def __init__(
        self,
        retrieval_service: RetrievalService | None = None,
        llm_service: LLMService | None = None,
        appointment_conversation_service: AppointmentConversationService | None = None,
    ):
        self.retrieval_service = (
            retrieval_service or RetrievalService()
        )
        self.llm_service = llm_service or LLMService()
        self.appointment_conversation_service = (
            appointment_conversation_service
            or AppointmentConversationService()
        )

        # In-memory conversation history, indexed by session ID.
        self.sessions: dict[str, list[dict[str, str]]] = {}

        # Protect shared session history from simultaneous access.
        self.lock = Lock()

    def _get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return a copy of the recent history for a session."""

        with self.lock:
            history = self.sessions.get(session_id, [])

            return history[-MAX_HISTORY_MESSAGES:].copy()

    def _save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Save the latest user and assistant messages."""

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

            # Retain only the latest ten messages.
            self.sessions[session_id] = history[-MAX_HISTORY_MESSAGES:]

    def process_message(
        self,
        session_id: str,
        message: str,
    ) -> dict:
        """Process one user message and return the receptionist response."""

        if not session_id or not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if not message or not message.strip():
            raise ValueError("User message cannot be empty.")

        session_id = session_id.strip()
        message = message.strip()

        # Step 1: Check for emergencies before normal processing.
        if detect_emergency(message):
            self.appointment_conversation_service.cancel_session(session_id)
            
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
                "reason": "Emergency phrase detected. Normal processing skipped.",
                "status": "emergency",
                "sources": [],
            }

        # Step 2: Handle structured appointment conversations.
        appointment_result = (
            self.appointment_conversation_service.process_message(
                session_id=session_id,
                message=message,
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

        # Step 3: Get recent conversation history.
        history = self._get_history(session_id)


        # Step 4: Retrieve relevant knowledge.
        retrieved_chunks = self.retrieval_service.retrieve(
            query=message,
            top_k=3,
        )

        # Step 4: Generate a grounded response.
        result = self.llm_service.generate_response(
            message=message,
            retrieved_chunks=retrieved_chunks,
            conversation_history=history,
        )

        # Step 5: Save the completed conversation turn.
        self._save_turn(
            session_id,
            message,
            result.answer,
        )

        # Step 6: Prepare source information for traceability.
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
