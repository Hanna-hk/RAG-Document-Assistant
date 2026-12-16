from groq import Groq


class GroqLLMClient:
    """Generates the answer with a Groq-hosted model."""

    def __init__(self, api_key, model):
        self._client = Groq(api_key=api_key)
        self._model = model

    def complete(self, system_prompt, user_message):
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1
        )
        return completion.choices[0].message.content