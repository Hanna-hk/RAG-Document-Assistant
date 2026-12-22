"""Retrieval-Augmented Generation (RAG) orchestration and prompt formatting."""

from typing import Any, Optional
SYSTEM_PROMPT = """You are an assistant that answers STRICTLY based on the given context.
If there is no answer in the context, reply: "There is no information in the documents."
Always end every factual sentence with an inline citation copied EXACTLY
from the [Source: ...] header of the chunk you used, for example (report.pdf, p. 3)."""


def format_chunk(match: dict[str, Any]) -> str:
    """Format a retrieved chunk with a `[Source: ...]` header for LLM context.
    Args:
        match: Vector store match containing `content` and `metadata`
        (with `source` and optional `page`).
    Returns:
        Formatted string combining the source header and chunk text.
    """
    meta = match["metadata"]
    page = f", p. {meta['page']}" if "page" in meta else ""
    return f"[Source: {meta['source']}{page}]\n{match['content']}"


class RagService:
    """Answers user queries by retrieving relevant chunks and prompting an LLM."""

    def __init__(
        self,
        embedder: Any,
        store: Any,
        llm: Any,
        top_k: int = 5,
        threshold: float = 0.7,
    ) -> None:
        """Initialize the RAG service with injected components and search settings.

        Args:
            embedder: Embedding client exposing `embed(text: str) -> list[float]`.
            store: Vector store exposing `search(embedding, match_count, threshold, source)`.
            llm: LLM client exposing `complete(system_prompt: str, user_message: str) -> str`.
            top_k: Maximum number of chunks to retrieve per query.
            threshold: Minimum similarity score required for a retrieved chunk.
        """
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self.top_k = top_k
        self.threshold = threshold

    def answer(self, query: str, source: Optional[str] = None) -> tuple[str, list[dict[str, Any]]]:
        """Generate a grounded answer for `query` using retrieved document chunks.
        If no chunks meet `self.threshold`, returns a fallback message without
        calling the LLM.
        Args:
            query: User question to answer.
            source: Optional document filename to restrict retrieval to.

        Returns:
            A tuple of `(answer_text, matches)` where `matches` is the list of
            retrieved chunk records used to build the context.
        """
        matches = self._store.search(
            self._embedder.embed(query),
            match_count=self.top_k,
            threshold=self.threshold,
            source=source,
        )
        if not matches:
            return "There is no information in documents", []
        context = "\n\n---\n\n".join(format_chunk(m) for m in matches)
        answer = self._llm.complete(
            SYSTEM_PROMPT, f"Context:\n{context}\n\nQuery: {query}"
        )
        if "There is no information in the documents" in answer:
            return answer, []
        return answer, matches