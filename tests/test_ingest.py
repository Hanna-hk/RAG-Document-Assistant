"""Unit tests for DocumentIngestor using offline fakes and mocked PDF reading."""

from unittest.mock import MagicMock
import pytest
from ingest import DocumentIngestor


class FakeEmbedder:
    """Deterministic embedder stub returning fixed 3D vectors without loading a model."""

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Return one constant embedding vector per input text."""
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeStore:
    """In-memory vector store stub recording the most recent `replace_document` call."""
    def replace_document(self, source: str, rows: list[dict]) -> None:
        """Capture the source name and chunk rows instead of writing to a database."""
        self.source = source
        self.rows = rows


def patch_reader(mocker, pages_text: list[str | None]) -> None:
    """Patch `ingest.PdfReader` to yield mock pages with predetermined text.
    Args:
        mocker: `pytest-mock` fixture used to patch `ingest.PdfReader`.
        pages_text: Sequence of text values returned by `page.extract_text()`
            for each simulated page (`None` simulates an unreadable/empty page).
    """
    pages = []
    for text in pages_text:
        page = MagicMock()
        page.extract_text.return_value = text
        pages.append(page)
    reader = MagicMock()
    reader.pages = pages
    mocker.patch("ingest.PdfReader", return_value=reader)


def test_ingest_stores_chunks_with_page_numbers(mocker) -> None:
    """Ensure multi-page PDFs are stored with accurate 1-based page metadata.

    Verifies that `DocumentIngestor.ingest` returns the stored chunk count,
    saves under the given `source` filename, and preserves page numbering
    for downstream citations.
    """
    patch_reader(mocker, ["first page text", "second page text"])
    store = FakeStore()

    count = DocumentIngestor(FakeEmbedder(), store).ingest("ignored", "doc.pdf")

    assert count == 2
    assert store.source == "doc.pdf"
    assert [r["metadata"]["page"] for r in store.rows] == [1, 2]


def test_ingest_raises_when_no_text(mocker) -> None:
    """Ensure empty or image-only PDFs raise a ValueError instead of storing empty rows."""
    patch_reader(mocker, [None, ""])

    with pytest.raises(ValueError):
        DocumentIngestor(FakeEmbedder(), FakeStore()).ingest("ignored", "scan.pdf")