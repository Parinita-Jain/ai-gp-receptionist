import logging
from time import perf_counter

from fastapi import APIRouter, HTTPException, Request

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.conversation_service import ConversationService


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api",
    tags=["Conversation"],
)


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    http_request: Request,
) -> ChatResponse:
    """Process a user message through the receptionist."""

    start_time = perf_counter()

    conversation_service: ConversationService = (
        http_request.app.state.conversation_service
    )

    try:
        result = conversation_service.process_message(
            session_id=request.session_id,
            message=request.message,
        )

        elapsed = perf_counter() - start_time

        logger.info(
            "CHAT_REQUEST_COMPLETED | session_id=%s | "
            "status=%s | duration_ms=%.2f",
            request.session_id,
            result["status"],
            elapsed * 1000,
        )

        return ChatResponse.model_validate(result)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "CHAT_PROCESSING_FAILED | session_id=%s",
            request.session_id,
        )

        raise HTTPException(
            status_code=503,
            detail="The receptionist service is temporarily unavailable.",
        ) from error