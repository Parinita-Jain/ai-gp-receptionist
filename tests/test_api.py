import pytest
from fastapi.testclient import TestClient

from app.main import app

@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


class FakeConversationService:
    """Mock conversation service for API tests."""

    def process_message(self, session_id: str, message: str):
        if "chest pain" in message.lower():
            return {
                "session_id": session_id,
                "answer": "Contact emergency services immediately.",
                "grounded": None,
                "answered": False,
                "reason": "Emergency phrase detected.",
                "status": "emergency",
                "sources": [],
            }

        if "headache" in message.lower():
            return {
                "session_id": session_id,
                "answer": (
                    "I cannot provide medical advice. "
                    "I can direct your question to a healthcare professional."
                ),
                "grounded": True,
                "answered": False,
                "reason": "The practice policy does not allow medical advice.",
                "status": "completed",
                "sources": [
                    {
                        "id": 2,
                        "source": "practice_information.md",
                        "category": "medical_policy",
                        "similarity": 0.85,
                    }
                ],
            }

        return {
            "session_id": session_id,
            "answer": "We are open Monday to Friday, 9 AM to 5 PM.",
            "grounded": True,
            "answered": True,
            "reason": "Information found in the knowledge base.",
            "status": "completed",
            "sources": [
                {
                    "id": 1,
                    "source": "practice_information.md",
                    "category": "opening_hours",
                    "similarity": 0.92,
                }
            ],
        }


def test_chat_endpoint_success(client, monkeypatch):
    monkeypatch.setattr(
        app.state,
        "conversation_service",
        FakeConversationService(),
        raising=False,
    )

    response = client.post(
        "/api/chat",
        json={
            "session_id": "test-001",
            "message": "What are the opening hours?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == "test-001"
    assert data["grounded"] is True
    assert data["answered"] is True
    assert data["status"] == "completed"
    assert len(data["sources"]) == 1


def test_chat_endpoint_medical_refusal(client, monkeypatch):
    monkeypatch.setattr(
        app.state,
        "conversation_service",
        FakeConversationService(),
        raising=False,
    )

    response = client.post(
        "/api/chat",
        json={
            "session_id": "test-medical",
            "message": "What should I take for my headache?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["grounded"] is True
    assert data["answered"] is False
    assert len(data["sources"]) == 1


def test_chat_endpoint_emergency(client, monkeypatch):
    monkeypatch.setattr(
        app.state,
        "conversation_service",
        FakeConversationService(),
        raising=False,
    )

    response = client.post(
        "/api/chat",
        json={
            "session_id": "test-002",
            "message": "I am having severe chest pain.",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "emergency"
    assert data["grounded"] is None
    assert data["answered"] is False
    assert data["sources"] == []


def test_chat_endpoint_rejects_empty_message(client):
    response = client.post(
        "/api/chat",
        json={
            "session_id": "test-003",
            "message": "",
        },
    )

    assert response.status_code == 422


def test_chat_endpoint_handles_service_failure(client, monkeypatch):

    class FailingConversationService:
        def process_message(self, session_id: str, message: str):
            raise RuntimeError("Simulated service failure.")

    monkeypatch.setattr(
        app.state,
        "conversation_service",
        FailingConversationService(),
        raising=False,
    )

    response = client.post(
        "/api/chat",
        json={
            "session_id": "test-004",
            "message": "What are the opening hours?",
        },
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "The receptionist service is temporarily unavailable."
    )


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "AI GP Receptionist",
    }
