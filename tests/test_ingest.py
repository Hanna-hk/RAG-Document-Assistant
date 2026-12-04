from unittest.mock import MagicMock

import pytest

from ingest import DocumentIngestor


class FakeEmbedder:
    def embed_many(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeStore:
    def replace_document(self, source, rows):
        self.source = source
        self.rows = rows


def patch_reader(mocker, pages_text):
    pages = []
    for text in pages_text:
        page = MagicMock()
        page.extract_text.return_value = text
        pages.append(page)
    reader = MagicMock()
    reader.pages = pages
    mocker.patch("ingest.PdfReader", return_value=reader)


def test_ingest_stores_chunks_with_page_numbers(mocker):
    patch_reader(mocker, ["first page text", "second page text"])
    store = FakeStore()
    count = DocumentIngestor(FakeEmbedder(), store).ingest("ignored", "doc.pdf")

    assert count == 2
    assert store.source == "doc.pdf"
    assert [r["metadata"]["page"] for r in store.rows] == [1, 2]


def test_ingest_raises_when_no_text(mocker):
    patch_reader(mocker, [None, ""])
    with pytest.raises(ValueError):
        DocumentIngestor(FakeEmbedder(), FakeStore()).ingest("ignored", "scan.pdf")