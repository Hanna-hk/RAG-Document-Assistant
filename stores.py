import time

from supabase import create_client


class SupabaseVectorStore:
    """Stores document chunks and finds the most similar ones."""

    def __init__(self, url, key, table="documents"):
        self._client = create_client(url, key)
        self._table = table

    def search(self, embedding, match_count=5, threshold=0.3, source=None):
        response = self._client.rpc("match_documents", {
            "query_embedding": embedding,
            "match_threshold": threshold,
            "match_count": match_count,
            "filter_source": source,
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

    def list_sources(self):
        response = self._client.table(self._table).select("metadata->>source").execute()
        sources = {row["source"] for row in response.data if row.get("source")}
        return sorted(sources)