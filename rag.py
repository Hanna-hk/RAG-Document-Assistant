import os
from supabase import create_client
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq
import time

class SentenceTransformerEmbedder:
    """Multilingual embeddings. E5 models expect 'query:' / 'passage:' prefixes."""

    def __init__(self, model_name = "intfloat/multilingual-e5-small"):
        self._model = SentenceTransformer(model_name)
    def embed(self, text):
        return self._model.encode([text])[0].tolist()
    def embed_many(self, texts):
        return self._model.encode(texts).tolist()
class SupabaseVectorStore:
    """Stores document chunks and finds the most similar ones."""
    def __init__(self, url, key, table="documents"):
        self._client = create_client(url, key)
        self._table = table
    def search(self, embedding, match_count=5, threshold=0.3):
        response = self._client.rpc("match_documents",{
            "query_embedding": embedding,
            "match_threshold": threshold,
            "match_count": match_count
        }).execute()
        return response.data

    def _with_retry(self, fn, attempts=3):
        for attempt in range(attempts):
            try:
                return fn()
            except Exception:
                if attempt == attempts - 1:
                    raise
                time.sleep(2 ** attempt)

    def _delete_source(self, source):
        self._with_retry(
            lambda: self._client.table(self._table)
            .delete().eq("metadata->>source", source).execute()
        )

    def replace_document(self, source, rows, batch_size=20):
        """Replace all chunks of `source`. On failure, remove partial data."""
        self._delete_source(source)
        try:
            for i in range(0, len(rows), batch_size):
                batch = rows[i:i + batch_size]
                self._with_retry(
                    lambda b=batch: self._client.table(self._table).insert(b).execute()
                )
        except Exception:
            try:
                self._delete_source(source)  # never leave a half-indexed document
            except Exception:
                pass
            raise


class GroqLLMClient:
    """
    generates the answer with a Groq-hosted model.
    """
    def __init__(self, api_key, model):
        self._client = Groq(api_key = api_key)
        self._model = model
    def complete(self, system_prompt, user_message):
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{user_message}"}
            ]
        )
        return completion.choices[0].message.content
SYSTEM_PROMPT = """"You are an assistant that answers STRICTLY based on the given context.
If there is no answer in the context, say so.
Always name the source file and page number (taken from the [Source: ...] header)
that the information came from."""

def format_chunk(match):
    meta = match["metadata"]
    page = f", page {meta['page']}" if "page" in meta else ""
    return f"[Source: {meta['source']}{page}]\n{match['content']}"

class RagService:
    def __init__(self, embedder, store, llm):
        self._embedder = embedder
        self._store = store
        self._llm = llm
    def answer(self, query):
        matches = self._store.search(self._embedder.embed(query))
        if not matches:
            return "There is no information in documents", []
        context = "\n\n---\n\n".join(
            f"[Resource: {m['metadata']['source']}]\n{m['content']}" for m in matches
        )
        answer = self._llm.complete(
            SYSTEM_PROMPT, f"Context:\n{context}\n\nQuery: {query}"
        )
        return answer, matches