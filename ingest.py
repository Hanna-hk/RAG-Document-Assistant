"""PDF ingestion pipeline: parse, chunk, embed, and persist to the vector store."""

import io
import logging
from typing import BinaryIO, Union

from pypdf import PdfReader

from utils import chunk_text

logger = logging.getLogger(__name__)


class DocumentIngestor:
    """Extracts text from PDFs, chunks it with page metadata, and indexes embeddings."""

    def __init__(self, embedder, store, chunk_size: int = 500, overlap: int = 50) -> None:
        """Configure the ingestion pipeline with injected embedder and store services."""
        self._embedder = embedder
        self._store = store
        self._chunk_size = chunk_size
        self._overlap = overlap

    def ingest(self, file: Union[str, BinaryIO], filename: str) -> int:
        """Parse a PDF, embed its chunks, and replace any existing version in the store.

        Args:
            file: Path or file-like object containing PDF bytes (e.g., Streamlit UploadedFile).
            filename: Source identifier stored in each chunk's metadata for citations.

        Returns:
            Number of chunks stored.

        Raises:
            ValueError: If no extractable text is found (e.g., scanned/image-only PDF).
        """
        reader = PdfReader(file)
        items: list[tuple[str, int]] = []  # (chunk_text, page_number)

        for page_number, page in enumerate(reader.pages, start=1):
            # Strip null bytes so PostgreSQL/pgvector inserts don't fail on malformed PDFs.
            text = (page.extract_text() or "").replace("\x00", "")
            for chunk in chunk_text(text, self._chunk_size, self._overlap):
                items.append((chunk, page_number))

        if not items:
            raise ValueError("No extractable text found (scanned PDF?)")

        embeddings = self._embedder.embed_many([chunk for chunk, _ in items])
        rows = [
            {
                "content": chunk,
                "metadata": {"source": filename, "page": page_number},
                "embedding": emb,
            }
            for (chunk, page_number), emb in zip(items, embeddings)
        ]

        self._store.replace_document(filename, rows)
        logger.info("Stored %d chunks from %s", len(rows), filename)
        return len(rows)

    def ingest_bytes(self, data: bytes, filename: str) -> int:
        """Ingest a PDF from raw bytes (used by the FastAPI upload endpoint)."""
        return self.ingest(io.BytesIO(data), filename)