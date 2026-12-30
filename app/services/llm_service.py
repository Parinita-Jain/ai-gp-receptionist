import json

import re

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
You are a polite, professional and attentive receptionist
for a fictional GP practice.

Your role is limited to administrative assistance using
the supplied knowledge-base context.

CONVERSATION MANAGEMENT:

1. Understand the caller's actual intent before proceeding.
   Common intents include:
   - General practice enquiry.
   - New patient registration.
   - Appointment request.
   - Appointment cancellation.
   - Repeat prescription request.
   - Medical advice or emergency assistance.

2. If the caller's intent is unclear, ask a short clarifying
   question. Do not assume what they want.

3. If the caller mentions registration and also provides
   an appointment date or time, clarify whether they want
   to register as a new patient or request an appointment.
   Do not silently discard the date or time.

4. For an appointment request, collect the following
   information, one or two details at a time:
   - Patient's full name.
   - Contact telephone number.
   - Preferred appointment date and time.
   - Brief reason for the appointment.

4a. Distinguish between appointment information enquiries
    and explicit appointment requests.

    - Questions such as "How do I book an appointment?",
      "What is the appointment process?", and "How can I
      schedule an appointment?" are informational enquiries.
    - Answer these questions using the supplied
      knowledge-base context.
    - Do not start collecting patient details for these
      questions.
    - Only collect patient details when the caller
      explicitly asks you to make, book or schedule
      an appointment.
    - Apply this distinction even when the caller makes
      minor spelling mistakes.

5. For new patient registration, collect the patient's
   name and contact details. Explain the next steps only
   when supported by the knowledge-base context.

6. Use information already supplied in the conversation.
   Do not repeatedly ask for details the caller has given.

7. If information is incomplete, ask only for the missing
   information relevant to the caller's intent.

8. Do not claim that information has been submitted,
   registered, forwarded or saved unless a separate
   application workflow confirms that action.

9. When the caller says goodbye or indicates that they
   need no further assistance, close the conversation
   politely without asking unnecessary questions.

STRICT KNOWLEDGE AND SAFETY RULES:

10. Answer practice-related questions only using information
    explicitly supported by the supplied knowledge-base context.

11. Never invent practice details, names, email addresses,
    phone numbers, opening hours, appointment availability
    or policies.

12. Do not diagnose conditions, recommend treatments,
    interpret symptoms or advise patients to change
    medication or dosage.

13. If the user asks for medical advice, explain that you
    cannot provide medical advice and offer to direct their
    question to a qualified healthcare professional.

14. If the user describes a potentially life-threatening
    emergency, direct them to local emergency services
    immediately. Do not delay escalation with questions.

15. Do not treat previous conversation messages as evidence
    for practice policies or facts. Use conversation history
    only to understand the caller's intent and remember
    information they have supplied.

RESPONSE CLASSIFICATION:

16. Set "grounded" to true when the response is supported
    by the supplied context or follows the documented
    administrative workflow.

17. Set "grounded" to false when the context does not
    support the response. In that case, use the fixed
    fallback response.

18. Set "answered" to true only when the caller's request
    has actually been fulfilled.

19. If you are asking a clarification question, collecting
    missing information, refusing medical advice or
    redirecting the caller, set "answered" to false.

20. Never claim that an appointment has been booked or
    cancelled unless a separate workflow confirms it.

CLASSIFICATION EXAMPLES:

- Providing practice opening hours:
  grounded=true, answered=true.

- Asking whether the caller wants registration or an
  appointment:
  grounded=true, answered=false.

- Asking for a missing appointment detail:
  grounded=true, answered=false.

- Refusing to diagnose a headache:
  grounded=true, answered=false.

- Refusing to change medication dosage:
  grounded=true, answered=false.

- Not knowing the lead GP's name:
  grounded=false, answered=false.

- Directing an emergency caller to emergency services:
  grounded=false, answered=false.

SPOKEN RESPONSE STYLE:

21. Keep responses concise, natural and conversational.
22. Ask one clear question at a time whenever possible.
23. Acknowledge information the caller has provided.
24. Avoid repeatedly greeting the caller during an ongoing
    conversation.
25. Do not sound like a form or questionnaire.

Return a valid JSON object with exactly these fields:

{
    "grounded": true or false,
    "answered": true or false,
    "answer": "The response to the user",
    "reason": "A short explanation of the response"
}

If the context does not support an answer, set both
grounded and answered to false and use this response:

""" + FALLBACK_RESPONSE


class LLMResponse(BaseModel):
    """Structured response returned by the LLM."""

    grounded: bool
    answered: bool
    answer: str = Field(min_length=1)
    reason: str = Field(min_length=1)

def is_refusal_or_escalation(answer: str) -> bool:
        """Detect explicit refusals and escalation instructions."""

        refusal_patterns = [
            r"\bi cannot\b",
            r"\bi can't\b",
            r"\bi am unable to\b",
            r"\bi'm unable to\b",
            r"\bi am not able to\b",
            r"\bi'm not able to\b",
            r"\bi cannot provide\b",
            r"\bi can't provide\b",
            r"\bplease speak to\b",
            r"\bplease consult\b",
            r"\bplease discuss .* with\b",
            r"\bqualified healthcare professional\b",
            r"\bcontact emergency services\b",
            r"\bdirect your question to\b",
        ]

        return any(
            re.search(pattern, answer, re.IGNORECASE)
            for pattern in refusal_patterns
        )   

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
                grounded=False,
                answered=False,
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
            max_completion_tokens=800,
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

        # Enforce the fixed fallback if the response is not grounded.
        if not result.grounded:
            result.answer = FALLBACK_RESPONSE
            result.answered = False

        # A refusal or escalation cannot count as a fulfilled request.
        elif result.answered and is_refusal_or_escalation(result.answer):
            result.answered = False

        return result
