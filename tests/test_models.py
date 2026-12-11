
from pgvector.sqlalchemy import Vector

from app.database.connection import Base
from app.database.models import Appointment, KnowledgeChunk


def test_models_registered():
    """Verify both models are registered with SQLAlchemy."""

    assert "knowledge_chunks" in Base.metadata.tables
    assert "appointments" in Base.metadata.tables


def test_knowledge_chunk_embedding_dimensions():
    """Verify the knowledge embedding column uses 768 dimensions."""

    embedding_type = KnowledgeChunk.__table__.c.embedding.type

    assert isinstance(embedding_type, Vector)
    assert embedding_type.dim == 768


def test_knowledge_chunk_required_fields():
    """Verify important knowledge fields are non-nullable."""

    table = KnowledgeChunk.__table__

    assert table.c.content.nullable is False
    assert table.c.embedding.nullable is False
    assert table.c.source.nullable is False
    assert table.c.category.nullable is False


def test_appointment_required_fields():
    """Verify important appointment fields are non-nullable."""

    table = Appointment.__table__

    assert table.c.patient_name.nullable is False
    assert table.c.phone_number.nullable is False
    assert table.c.appointment_time.nullable is False
    assert table.c.reason.nullable is False
