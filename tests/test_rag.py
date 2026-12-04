from rag import RagService


class FakeEmbedder:
    def embed(self, text):
        return [0.1, 0.2, 0.3]


class FakeStore:
    def __init__(self, matches):
        self._matches = matches

    def search(self, embedding, **kwargs):
        return self._matches


class FakeLLM:
    def __init__(self):
        self.calls = []

    def complete(self, system_prompt, user_message):
        self.calls.append(user_message)
        return "NovaLeaf was founded in 2018."


def test_answer_without_matches_skips_llm():
    llm = FakeLLM()
    answer, sources = RagService(FakeEmbedder(), FakeStore([]), llm).answer("q")
    assert sources == []
    assert "no information" in answer.lower()
    assert llm.calls == []


def test_answer_with_matches_passes_context_with_page():
    matches = [{"content": "NovaLeaf was founded in 2018",
                "metadata": {"source": "example.pdf", "page": 3},
                "similarity": 0.9}]
    llm = FakeLLM()
    answer, sources = RagService(FakeEmbedder(), FakeStore(matches), llm).answer("When?")
    assert "2018" in answer
    assert sources == matches
    assert "example.pdf, page 3" in llm.calls[0]