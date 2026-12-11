
from pathlib import Path

from app.database.connection import SessionLocal
from app.database.models import KnowledgeChunk
from app.services.chunking_service import chunk_markdown
from app.services.embedding_service import EmbeddingService

from sqlalchemy import text

from app.database.connection import SessionLocal, engine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"

def check_database_connection():
    """Verify database connectivity before generating embeddings."""

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        print("Database connection: OK")

    except Exception as error:
        raise RuntimeError(
            "Database connection failed. "
            "No embeddings were generated."
        ) from error


def ingest_file(file_path: Path, embedding_service: EmbeddingService):
    """Chunk, embed and store one knowledge-base document."""

    content = file_path.read_text(encoding="utf-8")
    chunks = chunk_markdown(content)

    if not chunks:
        print(f"No content to ingest: {file_path.name}")
        return 0

    source = file_path.name
    category = "practice_information"

    print(f"\nProcessing: {source}")
    print(f"Chunks generated: {len(chunks)}")

    records = []

    # Generate all embeddings before modifying the database.
    for index, chunk in enumerate(chunks, start=1):
        vector = embedding_service.embed_document(chunk["content"])

        records.append(
            KnowledgeChunk(
                content=chunk["content"],
                embedding=vector,
                source=source,
                category=category,
            )
        )

        print(f"Embedded chunk {index}/{len(chunks)}")

    # Replace existing records for this source atomically.
    with SessionLocal.begin() as db:
        db.query(KnowledgeChunk).filter(
            KnowledgeChunk.source == source
        ).delete(synchronize_session=False)

        db.add_all(records)

    print(f"Successfully stored {len(records)} chunks.")
    return len(records)


def main():
    check_database_connection()

    embedding_service = EmbeddingService()

    files = sorted(KNOWLEDGE_BASE_DIR.glob("*.md"))

    if not files:
        print("No Markdown files found in knowledge_base.")
        return

    total_chunks = 0

    for file_path in files:
        total_chunks += ingest_file(file_path, embedding_service)

    print(f"\nIngestion completed. Total chunks stored: {total_chunks}")


if __name__ == "__main__":
    main()
