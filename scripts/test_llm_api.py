
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService


def main():
    retrieval_service = RetrievalService()
    llm_service = LLMService()

    test_questions = [
        "What are the practice opening hours?",
        "Who is the lead GP at this practice?",
        "Can you tell me what is causing my headache?",
    ]

    for question in test_questions:
        print("\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print("=" * 70)

        # Retrieve relevant knowledge.
        chunks = retrieval_service.retrieve(
            query=question,
            top_k=3,
        )

        print("\nRetrieved sections:")

        for chunk in chunks:
            print(
                f"- {chunk['category']} | "
                f"ID: {chunk['id']} | "
                f"Similarity: {chunk['similarity']}"
            )

        # Generate a grounded response using Groq.
        result = llm_service.generate_response(
            message=question,
            retrieved_chunks=chunks,
        )

        print("\nGroq response:")
        print(f"Supported: {result.supported}")
        print(f"Answer: {result.answer}")
        print(f"Reason: {result.reason}")


if __name__ == "__main__":
    main()
