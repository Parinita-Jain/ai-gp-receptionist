import pytest
from fastapi.testclient import TestClient

from app.main import app

import app.api.appointments as appointments_api
from app.schemas.appointments import AppointmentResponse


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


class FakeAppointmentService:
    
    def create_request(self, request):
        return AppointmentResponse(
            appointment_id=123,
            patient_id="DRGP-000001",
            patient_name=request.patient_name,
            appointment_time=request.appointment_time,
            status="pending",
            message=(
                "Your appointment request has been recorded. "
                "Your Patient ID is DRGP-000001. "
                "It is pending confirmation by the practice."
            ),
        )

def test_appointment_endpoint_success(client, monkeypatch):
    monkeypatch.setattr(
        appointments_api,
        "appointment_service",
        FakeAppointmentService(),
    )

    response = client.post(
        "/api/appointments",
        json={
            "patient_name": "Test Patient",
            "phone_number": "9876543210",
            "appointment_time": "2027-01-15T10:30:00+00:00",
            "reason": "Routine consultation",
        },
    )

    assert response.status_code == 201

    data = response.json()
    assert data["appointment_id"] == 123
    assert data["patient_name"] == "Test Patient"
    assert data["status"] == "pending"
    assert "pending confirmation" in data["message"]


def test_appointment_endpoint_rejects_invalid_input(client):
    response = client.post(
        "/api/appointments",
        json={
            "patient_name": "",
            "phone_number": "9876543210",
            "appointment_time": "2027-01-15T10:30:00+00:00",
            "reason": "Routine consultation",
        },
    )

    assert response.status_code == 422


def test_appointment_endpoint_handles_service_failure(client, monkeypatch):
    class FailingAppointmentService:
        def create_request(self, request):
            raise RuntimeError("Simulated database failure.")

    monkeypatch.setattr(
        appointments_api,
        "appointment_service",
        FailingAppointmentService(),
    )

    response = client.post(
        "/api/appointments",
        json={
            "patient_name": "Test Patient",
            "phone_number": "9876543210",
            "appointment_time": "2027-01-15T10:30:00+00:00",
            "reason": "Routine consultation",
        },
    )

    assert response.status_code == 503
    assert "Unable to record your appointment request" in response.json()["detail"]
