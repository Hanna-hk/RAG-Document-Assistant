"""Unit tests for RagService using offline fakes (no model, DB, or LLM API required)."""

from rag import RagService


class FakeEmbedder:
    """Stub embedder returning a fixed query vector."""

    def embed(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeStore:
    """Stub vector store returning preconfigured search matches."""

    def __init__(self, matches: list[dict]) -> None:
        self._matches = matches

    def search(self, embedding: list[float], **kwargs) -> list[dict]:
        return self._matches


class FakeLLM:
    """Stub LLM client that records prompts and returns a fixed response."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, system_prompt: str, user_message: str) -> str:
        self.calls.append(user_message)
        return "NovaLeaf was founded in 2018."


def test_answer_without_matches_skips_llm() -> None:
    """Verify no LLM call is made when retrieval returns no chunks above threshold."""
    llm = FakeLLM()

    answer, sources = RagService(FakeEmbedder(), FakeStore([]), llm).answer("q")

    assert sources == []
    assert "no information" in answer.lower()
    assert llm.calls == []


def test_answer_with_matches_passes_context_with_page() -> None:
    """Verify retrieved chunks include source and page headers in the LLM prompt."""
    matches = [
        {
            "content": "NovaLeaf was founded in 2018",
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
    """Verify top_k, threshold and source filter reach the vector store."""

    class RecordingStore:
        def search(self, embedding: list[float], **kwargs) -> list[dict]:
            self.kwargs = kwargs
            return []

    store = RecordingStore()
    RagService(FakeEmbedder(), store, FakeLLM(), top_k=3, threshold=0.7).answer(
        "q", source="a.pdf"
    )

    assert store.kwargs == {"match_count": 3, "threshold": 0.7, "source": "a.pdf"}