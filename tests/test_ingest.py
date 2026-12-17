"""Unit tests for DocumentIngestor using offline fakes (no model or DB required)."""

from unittest.mock import MagicMock

import pytest

from ingest import DocumentIngestor


class FakeEmbedder:
    """Stub embedder returning deterministic fixed-size vectors."""

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeStore:
    """In-memory vector store stub capturing the last replaced document."""

    def replace_document(self, source: str, rows: list[dict]) -> None:
        self.source = source
        self.rows = rows


def patch_reader(mocker, pages_text: list[str | None]) -> None:
    """Mock `ingest.PdfReader` to yield pages with the given extracted text."""
    pages = []
    for text in pages_text:
        page = MagicMock()
        page.extract_text.return_value = text
        pages.append(page)
    reader = MagicMock()
    reader.pages = pages
    mocker.patch("ingest.PdfReader", return_value=reader)


def test_ingest_stores_chunks_with_page_numbers(mocker) -> None:
    """Verify multi-page PDFs preserve 1-based page metadata for citations."""
    patch_reader(mocker, ["first page text", "second page text"])
    store = FakeStore()

    count = DocumentIngestor(FakeEmbedder(), store).ingest("ignored", "doc.pdf")

    assert count == 2
    assert store.source == "doc.pdf"
    assert [r["metadata"]["page"] for r in store.rows] == [1, 2]


def test_ingest_raises_when_no_text(mocker) -> None:
    """Verify image-only or empty PDFs fail fast with a ValueError."""
    patch_reader(mocker, [None, ""])

    with pytest.raises(ValueError):
        DocumentIngestor(FakeEmbedder(), FakeStore()).ingest("ignored", "scan.pdf")