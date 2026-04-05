# llm/groq_llm.py — LLM integration via Groq API (supports LLaMA and Gemma)

import os
from groq import Groq

# Supported models on Groq (free tier)
SUPPORTED_MODELS = {
    "llama3-8b-8192": "Meta LLaMA 3 8B",
    "gemma2-9b-it":   "Google Gemma 2 9B",
    "llama3-70b-8192": "Meta LLaMA 3 70B (slower)",
}


def get_groq_client(api_key: str = "") -> Groq:
    """Initialize Groq client. Falls back to GROQ_API_KEY env variable."""
    key = api_key or os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise ValueError(
            "Groq API key not found. Set it in config.py or as GROQ_API_KEY environment variable."
        )
    return Groq(api_key=key)


def generate_answer(prompt: str, model_name: str, api_key: str = "") -> str:
    """
    Send prompt to Groq-hosted LLM and return the answer.

    Args:
        prompt: Full formatted prompt string
        model_name: Groq model ID (e.g. "llama3-8b-8192")
        api_key: Groq API key (optional if set in env)

    Returns:
        Model's response as a string
    """
    client = get_groq_client(api_key)

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful technical assistant specializing in electronics and programming."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,      # Low temperature for factual, grounded answers
        max_tokens=512,
    )

    return response.choices[0].message.content.strip()
