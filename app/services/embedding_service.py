
from google import genai
from google.genai import types

from app.config import settings


class EmbeddingService:
    """Generate consistent Gemini embeddings for documents and queries."""

    def __init__(self):
        self.client = genai.Client(
            api_key=settings.GEMINI_API_KEY.get_secret_value()
        )
        self.model = settings.EMBEDDING_MODEL
        self.dimensions = settings.EMBEDDING_DIMENSIONS

    def _embed(self, text: str, task_type: str) -> list[float]:
        """Generate an embedding using the configured model and dimensions."""

        if not text or not text.strip():
            raise ValueError("Text to embed cannot be empty.")

        response = self.client.models.embed_content(
            model=self.model,
            contents=text.strip(),
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.dimensions,
            ),
        )

        if not response.embeddings:
            raise RuntimeError("Gemini returned no embeddings.")

        vector = response.embeddings[0].values

        if len(vector) != self.dimensions:
            raise RuntimeError(
                f"Expected {self.dimensions} dimensions, "
                f"received {len(vector)}."
            )

        return vector

    def embed_document(self, text: str) -> list[float]:
        """Generate an embedding for a knowledge-base document."""
        return self._embed(text, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a user's retrieval query."""
        return self._embed(text, "RETRIEVAL_QUERY")
