import os


class GroqLLMClient:
    """Generates the answer with a Groq-hosted model."""

    def __init__(self, api_key, model):
        from groq import Groq  # imported lazily: not needed for other providers

        self._client = Groq(api_key=api_key)
        self._model = model

    def complete(self, system_prompt, user_message):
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
    """Any OpenAI-compatible chat API: a local Ollama server (default),
    OpenRouter, Together, Mistral, a self-hosted vLLM server, and so on."""

    def __init__(self, base_url, api_key, model):
        from openai import OpenAI  # imported lazily

        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model

    def complete(self, system_prompt, user_message):
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
        )
        return completion.choices[0].message.content


def create_llm_client():
    """Build the LLM client from environment variables.

    LLM_PROVIDER=groq (default)            -> GROQ_API_KEY, GROQ_MODEL
    LLM_PROVIDER=openai_compatible | ollama -> LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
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