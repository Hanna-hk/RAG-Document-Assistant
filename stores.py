"""Supabase (pgvector) store for persisting, replacing, and searching document chunks."""

import time
from typing import Any, Callable, Optional, TypeVar

from supabase import create_client

T = TypeVar("T")


class SupabaseVectorStore:
    """Manages document chunk embeddings and similarity search in Supabase."""

    def __init__(self, url: str, key: str, table: str = "documents") -> None:
        """Initialize the Supabase client targeting the specified vector table.

        Args:
            url: Supabase project URL.
            key: Supabase API key.
            table: Target table name storing chunk content, metadata, and embeddings.
        """
        self._client = create_client(url, key)
        self._table = table

    def search(
        self,
        embedding: list[float],
        match_count: int = 5,
        threshold: float = 0.8,
        source: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return top-matching chunks above `threshold` via the `match_documents` RPC.

        Args:
            embedding: Query embedding vector.
            match_count: Maximum number of matching chunks to return.
            threshold: Minimum similarity score required for a match.
            source: Optional filename filter (`metadata->>source`).

        Returns:
            List of matching chunk records returned by the RPC.
        """
        response = self._client.rpc(
            "match_documents",
            {
                "query_embedding": embedding,
                "match_threshold": threshold,
                "match_count": match_count,
                "filter_source": source,
            },
        ).execute()
        return response.data

    def _with_retry(self, fn: Callable[[], T], attempts: int = 3) -> T:
        """Execute a database call with exponential backoff on exceptions.

        Sleeps `2 ** attempt` seconds between failed attempts and re-raises
        the final exception if all attempts fail.

        Args:
            fn: Zero-argument callable performing the database operation.
            attempts: Maximum number of execution attempts.

        Returns:
            The return value of `fn`.
        """
        for attempt in range(attempts):
            try:
                return fn()
            except Exception:
                if attempt == attempts - 1:
                    raise
                time.sleep(2 ** attempt)

    def _delete_source(self, source: str) -> None:
        """Remove all stored chunks belonging to `source`."""
        self._with_retry(
            lambda: self._client.table(self._table)
            .delete()
            .eq("metadata->>source", source)
            .execute()
        )

    def replace_document(
        self, source: str, rows: list[dict[str, Any]], batch_size: int = 20
    ) -> None:
        """Replace all stored chunks for `source` with batched inserts.

        This operation is not transactional: existing chunks are deleted first,
        then new rows are inserted in batches. If an insert fails, it performs
        a best-effort delete of `source` to avoid leaving partial data behind
        before re-raising the original error.

        Args:
            source: Document filename stored in `metadata->>source`.
            rows: Chunk records to insert.
            batch_size: Maximum number of rows inserted per request.
        """
        self._delete_source(source)
        try:
            for i in range(0, len(rows), batch_size):
                batch = rows[i : i + batch_size]
                self._with_retry(
                    lambda b=batch: self._client.table(self._table).insert(b).execute()
                )
        except Exception:
            try:
                # Best-effort cleanup to avoid leaving a half-indexed document.
                self._delete_source(source)
            except Exception:
                pass
            raise

    def list_sources(self) -> list[str]:
        """Return a sorted list of unique document filenames currently indexed."""
        response = self._client.table(self._table).select("metadata->>source").execute()
        sources = {row["source"] for row in response.data if row.get("source")}
        return sorted(sources)