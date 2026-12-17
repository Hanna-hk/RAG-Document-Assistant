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

    def replace_document(self, source: str, rows: list[dict[str, Any]]) -> None:
        """Atomically replace all stored chunks for `source`.

        The delete and insert run inside the `replace_document` SQL function,
        which is a single transaction: if anything fails, the previous version
        stays in place. Retrying is safe because each call replaces the document.

        Args:
            source: Document filename stored in `metadata->>source`.
            rows: Chunk records to insert.
        """
        self._with_retry(
            lambda: self._client.rpc(
                "replace_document", {"p_source": source, "p_rows": rows}
            ).execute()
        )

    def list_sources(self) -> list[str]:
        """Return a sorted list of unique document filenames currently indexed."""
        response = self._client.rpc("list_sources", {}).execute()
        return [row["source"] for row in response.data]