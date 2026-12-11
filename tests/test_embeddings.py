
from unittest.mock import MagicMock, patch

import pytest

from app.services.embedding_service import EmbeddingService


@pytest.fixture
def embedding_service():
    with patch("app.services.embedding_service.genai.Client"):
        return EmbeddingService()


def test_embed_document_returns_768_dimensions(embedding_service):
    expected_vector = [0.1] * 768

    embedding_service.client.models.embed_content.return_value = (
        MagicMock(
            embeddings=[MagicMock(values=expected_vector)]
        )
    )

    result = embedding_service.embed_document("Practice opening hours")

    assert len(result) == 768
    assert result == expected_vector


def test_embed_query_uses_retrieval_query(embedding_service):
    embedding_service.client.models.embed_content.return_value = (
        MagicMock(
            embeddings=[MagicMock(values=[0.1] * 768)]
        )
    )

    embedding_service.embed_query("When does the practice open?")

    call_config = (
        embedding_service.client.models.embed_content.call_args.kwargs["config"]
    )

    assert call_config.task_type == "RETRIEVAL_QUERY"
    assert call_config.output_dimensionality == 768


def test_empty_text_is_rejected(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_document("   ")


def test_wrong_embedding_dimension_is_rejected(embedding_service):
    embedding_service.client.models.embed_content.return_value = (
        MagicMock(
            embeddings=[MagicMock(values=[0.1] * 3072)]
        )
    )

    with pytest.raises(RuntimeError):
        embedding_service.embed_document("Practice opening hours")
