from app.services.embedding_service import EmbeddingService


def main():
    service = EmbeddingService()

    document = "The GP practice is open Monday to Friday, 9 AM to 5 PM."
    query = "What are the practice opening hours?"

    document_vector = service.embed_document(document)
    query_vector = service.embed_query(query)

    print("Gemini API test successful.")
    print(f"Model: {service.model}")
    print(f"Document vector dimensions: {len(document_vector)}")
    print(f"Query vector dimensions: {len(query_vector)}")

    assert len(document_vector) == 768
    assert len(query_vector) == 768


if __name__ == "__main__":
    main()
