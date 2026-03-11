"""
generator.py - LLM-based answer generation via Groq (LLaMA 3.1)
"""
import logging
from groq import Groq
from config import GROQ_API_KEY, LLM_MODEL, MAX_TOKENS, TEMPERATURE, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)

_client: Groq = None


def get_groq_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Please add it to your .env file or environment variables."
            )
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def generate_answer(question: str, context: str) -> str:
    """
    Generate a Sanskrit answer given a question and retrieved context.
    Uses LLaMA 3.1 via Groq with strict Sanskrit-only prompt rules.
    """
    client = get_groq_client()

    user_message = USER_PROMPT_TEMPLATE.format(
        context=context,
        question=question,
    )

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )
        answer = response.choices[0].message.content.strip()
        logger.info(f"LLM answer generated ({len(answer)} chars)")
        return answer

    except Exception as e:
        logger.error(f"Groq API error: {e}")
        return "न ज्ञायते"  # "not known" — safe fallback
