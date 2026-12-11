
import json

from groq import Groq
from pydantic import BaseModel, Field

from app.config import settings

from groq.types.chat import ChatCompletionMessageParam


FALLBACK_RESPONSE = (
    "I'm sorry, but I don't have enough information to answer that "
    "reliably. I can help with the practice's administrative enquiries "
    "or direct your question to the practice team."
)


SYSTEM_PROMPT = """
You are a polite and professional receptionist for a fictional GP practice.

Your role is limited to administrative assistance using the supplied
knowledge-base context.

STRICT RULES:

1. Answer only using information explicitly supported by the supplied
   knowledge-base context.
2. Never invent practice details, names, email addresses, phone numbers,
   opening hours, appointment availability or policies.
3. Do not diagnose conditions, recommend treatments, interpret symptoms
   or advise patients to change medication or dosage.
4. If the user asks for medical advice, explain that you cannot provide
   medical advice and offer to direct them to a qualified healthcare
   professional.
5. If the supplied context does not support an answer, set "supported"
   to false and use the fallback response.
6. Do not treat previous conversation messages as evidence for practice
   policies or facts. Use them only to understand conversational context.
7. Keep answers concise, natural and suitable for a spoken conversation.
8. Never claim that an appointment has been booked or cancelled unless
   a separate appointment workflow confirms that action.

Return a valid JSON object with exactly these fields:

{
    "supported": true or false,
    "answer": "The response to the user",
    "reason": "A short explanation of whether the context supports the answer"
}

If the context does not support the answer, use this response:
""" + FALLBACK_RESPONSE


class LLMResponse(BaseModel):
    """Structured response returned by the LLM."""

    supported: bool
    answer: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class LLMService:
    """Generate grounded receptionist responses using Groq."""

    def __init__(self):
        self.client = Groq(
            api_key=settings.GROQ_API_KEY.get_secret_value()
        )
        self.model = settings.GROQ_MODEL

    def generate_response(
        self,
        message: str,
        retrieved_chunks: list[dict],
        conversation_history: list[dict] | None = None,
    ) -> LLMResponse:
        """Generate a response grounded in retrieved knowledge."""

        if not message or not message.strip():
            raise ValueError("User message cannot be empty.")

        # Do not call the LLM when retrieval returns no knowledge.
        if not retrieved_chunks:
            return LLMResponse(
                supported=False,
                answer=FALLBACK_RESPONSE,
                reason="No supporting knowledge chunks were retrieved.",
            )

        # Format retrieved knowledge for the LLM.
        context_parts = []

        for chunk in retrieved_chunks:
            context_parts.append(
                f"""
Source: {chunk.get("source", "Unknown")}
Category: {chunk.get("category", "Unknown")}
Chunk ID: {chunk.get("id", "Unknown")}
Content:
{chunk.get("content", "")}
"""
            )

        knowledge_context = "\n---\n".join(context_parts)

        messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        # Include recent conversation history for context.
        if conversation_history:
            for item in conversation_history[-10:]:
                role = item.get("role")
                content = item.get("content")

                if not content:
                    continue

                if role == "user":
                    messages.append(
                        {
                            "role": "user",
                            "content": content,
                        }
                    )

                elif role == "assistant":
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                        }
                    )

        messages.append(
            {
                "role": "user",
                "content": f"""
                    Knowledge-base context:

                    {knowledge_context}

                    Current user message:

                    {message}

                    Answer using only the supplied knowledge-base context.
                    Return the required JSON object.
                    """,
            }
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            max_completion_tokens=400,
        )

        response_text = response.choices[0].message.content

        if not response_text:
            raise RuntimeError("Groq returned an empty response.")

        try:
            response_data = json.loads(response_text)
            result = LLMResponse.model_validate(response_data)

        except (json.JSONDecodeError, ValueError) as error:
            raise RuntimeError(
                "Groq returned an invalid structured response."
            ) from error

        # Enforce the fixed fallback if the model rejects the question.
        if not result.supported:
            result.answer = FALLBACK_RESPONSE

        return result
