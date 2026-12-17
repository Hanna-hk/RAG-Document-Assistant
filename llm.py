"""LLM provider abstractions and factory selection driven by environment variables."""

import os


class GroqLLMClient:
    """LLM client for Groq-hosted models using a unified completion interface."""

    def __init__(self, api_key: str, model: str) -> None:
        # Lazy import avoids requiring the groq package when another provider is used.
        from groq import Groq

        self._client = Groq(api_key=api_key)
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


class OpenAICompatibleLLMClient:
    """LLM client for any OpenAI-compatible API (Ollama, vLLM, OpenRouter, Together, etc.)."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        # Lazy import avoids requiring the openai package when using Groq.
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


def create_llm_client() -> GroqLLMClient | OpenAICompatibleLLMClient:
    """Instantiate the configured LLM client from environment variables.

    Supported `LLM_PROVIDER` values:
        - `groq` (default): uses `GROQ_API_KEY` and `GROQ_MODEL`.
        - `openai_compatible` | `ollama`: uses `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.

    Raises:
        ValueError: If `LLM_PROVIDER` is not a recognized option.
    """
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "groq":
        return GroqLLMClient(
            api_key=os.environ["GROQ_API_KEY"],
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        )
    if provider in ("openai_compatible", "ollama"):
        return OpenAICompatibleLLMClient(
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("LLM_API_KEY", "ollama"),
            model=os.getenv("LLM_MODEL", "qwen2.5:7b"),
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (use 'groq' or 'openai_compatible')")