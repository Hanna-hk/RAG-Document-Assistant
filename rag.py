SYSTEM_PROMPT = """You are an assistant that answers STRICTLY based on the given context.
If there is no answer in the context, say so.
Cite every fact inline as (file name, p. N), using the [Source: ...] header of the chunk.
Answer concisely in Markdown."""


def format_chunk(match):
    meta = match["metadata"]
    page = f", page {meta['page']}" if "page" in meta else ""
    return f"[Source: {meta['source']}{page}]\n{match['content']}"


class RagService:
    def __init__(self, embedder, store, llm):
        self._embedder = embedder
        self._store = store
        self._llm = llm

    def answer(self, query, source=None):
        matches = self._store.search(self._embedder.embed(query), source=source)
        if not matches:
            return "There is no information in documents", []
        context = "\n\n---\n\n".join(format_chunk(m) for m in matches)
        answer = self._llm.complete(
            SYSTEM_PROMPT, f"Context:\n{context}\n\nQuery: {query}"
        )
        return answer, matches