"""OpenAI-compatible LLM client and environment-driven factory."""

import os

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_API_KEY = "ollama"
DEFAULT_MODEL = "qwen2.5:7b"


class OpenAICompatibleLLMClient:
    """LLM client for any OpenAI-compatible API (local or hosted)."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        # Lazy import avoids requiring openai at import time if unused.
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model

    def complete(self, system_prompt: str, user_message: str) -> str:
        """Generate a grounded response with low temperature for factual consistency."""
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
        )
        return completion.choices[0].message.content


def create_llm_client() -> OpenAICompatibleLLMClient:
    """Instantiate an OpenAI-compatible LLM client from environment variables.

    Defaults to a local Ollama server (`http://localhost:11434/v1`).
    For any hosted provider (e.g., Groq, OpenRouter, OpenAI), set
    `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env`.
    """
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).strip()
    api_key = os.getenv("LLM_API_KEY", DEFAULT_API_KEY).strip()
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL).strip()

    if not api_key:
        raise ValueError("LLM_API_KEY must not be empty.")

    return OpenAICompatibleLLMClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
    )