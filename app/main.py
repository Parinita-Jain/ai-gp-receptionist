import sys

import logging

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.health import router as health_router

from app.services.conversation_service import ConversationService

from app.services.appointment_conversation_service import (
    AppointmentConversationService,
)

from app.services.appointment_service import AppointmentService

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Configure application logging for Render.
app_logger = logging.getLogger("app")
app_logger.setLevel(logging.INFO)
app_logger.propagate = False

if not app_logger.handlers:
    log_handler = logging.StreamHandler(sys.stdout)

    log_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
    )

    app_logger.addHandler(log_handler)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="AI GP Receptionist",
    description=(
        "A voice-enabled GP receptionist demo using "
        "RAG and a language model."
    ),
    version="1.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static",
)

# Create shared services.
app.state.appointment_conversation_service = (
    AppointmentConversationService()
)
app.state.appointment_service = AppointmentService()

# Inject shared services into the conversation service.
app.state.conversation_service = ConversationService(
    appointment_conversation_service=(
        app.state.appointment_conversation_service
    ),
    appointment_service=app.state.appointment_service,
)

# Register API routes.
app.include_router(chat_router)
app.include_router(health_router)

@app.get("/")
def root():
    return FileResponse(FRONTEND_DIR / "index.html")