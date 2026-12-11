from sqlalchemy import select

from app.database.connection import SessionLocal
from app.database.models import KnowledgeChunk
from app.services.embedding_service import EmbeddingService


class RetrievalService:
    """Retrieve relevant knowledge using vector similarity search."""

    def __init__(self):
        self.embedding_service = EmbeddingService()

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return the most relevant knowledge chunks for a query."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Step 1: Generate the query embedding.
        query_vector = self.embedding_service.embed_query(query)

        # Step 2: Calculate cosine distance in PostgreSQL.
        distance = KnowledgeChunk.embedding.cosine_distance(
            query_vector
        ).label("distance")

        statement = (
            select(KnowledgeChunk, distance)
            .order_by(distance)
            .limit(top_k)
        )

        # Step 3: Execute the similarity search.
        with SessionLocal() as db:
            results = db.execute(statement).all()

        # Step 4: Format the retrieved results.
        retrieved_chunks = []

        for chunk, cosine_distance in results:
            retrieved_chunks.append(
                {
                    "id": chunk.id,
                    "content": chunk.content,
                    "source": chunk.source,
                    "category": chunk.category,
                    "similarity": round(
                        1.0 - float(cosine_distance), 4
                    ),
                }
            )

        return retrieved_chunks
