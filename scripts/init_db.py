from sqlalchemy import text

from app.database.connection import Base, engine
from app.database.models import Appointment, KnowledgeChunk


def initialize_database():
    """Create application tables if they do not already exist."""

    with engine.begin() as connection:
        connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector")
        )

        Base.metadata.create_all(bind=connection)

    print("Database tables created successfully.")


if __name__ == "__main__":
    initialize_database()
