"""Unit tests for `RagService` using offline fakes without models, DB, or LLM calls."""

from rag import RagService
class FakeEmbedder:
    """Deterministic embedder stub returning a fixed query vector."""
    def embed(self, text: str) -> list[float]:
        """Return a constant 3D embedding vector for any input query."""
        return [0.1, 0.2, 0.3]


class FakeStore:
    """In-memory vector store stub returning preconfigured similarity matches."""
    def __init__(self, matches: list[dict]) -> None:
        """Store the mock chunk matches to return from `search`.
        Args:
            matches: List of chunk dictionaries to return when queried.
        """
        self._matches = matches

    def search(self, embedding: list[float], **kwargs) -> list[dict]:
        """Return the preconfigured matches regardless of query or filters."""
        return self._matches


class FakeLLM:
    """LLM client stub recording prompts and returning a deterministic answer."""
    def __init__(self) -> None:
        """Initialize an empty list to track received user prompts."""
        self.calls: list[str] = []

    def complete(self, system_prompt: str, user_message: str) -> str:
        """Record `user_message` and return a fixed sample response."""
        self.calls.append(user_message)
        return "National library was founded in 2018."


def test_answer_without_matches_skips_llm() -> None:
    """Ensure `RagService.answer` skips the LLM when no chunks pass threshold.
    Verifies that an empty retrieval result returns an empty `sources` list,
    a "no information" fallback message, and makes zero calls to `FakeLLM`.
    """
    llm = FakeLLM()
    answer, sources = RagService(FakeEmbedder(), FakeStore([]), llm).answer("q")
    assert sources == []
    assert "no information" in answer.lower()
    assert llm.calls == []


def test_answer_with_matches_passes_context_with_page() -> None:
    """Ensure retrieved chunks are formatted with source and page metadata in the prompt.
    Verifies that `RagService.answer` returns the generated answer and original
    `matches`, and includes `(example.pdf, p. 3)` context in the prompt sent to the LLM.
    """
    matches = [
        {
            "content": "National library was founded in 2018",
            "metadata": {"source": "example.pdf", "page": 3},
            "similarity": 0.9,
        }
    ]
    llm = FakeLLM()
    answer, sources = RagService(FakeEmbedder(), FakeStore(matches), llm).answer("When?")

    assert "2018" in answer
    assert sources == matches
    assert "example.pdf, p. 3" in llm.calls[0]


def test_search_settings_are_passed_to_store() -> None:
    """Ensure `top_k`, `threshold`, and `source` are forwarded to `store.search`.
    Verifies that custom `RagService` configuration and per-query document
    filtering reach the underlying vector store with expected keyword arguments.
    """

    class RecordingStore:
        """Vector store stub capturing keyword arguments passed to `search`."""
        def search(self, embedding: list[float], **kwargs) -> list[dict]:
            """Save `kwargs` for assertion and return no matches."""
            self.kwargs = kwargs
            return []

    store = RecordingStore()
    RagService(FakeEmbedder(), store, FakeLLM(), top_k=3, threshold=0.7).answer(
        "q", source="a.pdf"
    )

    assert store.kwargs == {"match_count": 3, "threshold": 0.7, "source": "a.pdf"}