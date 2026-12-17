import logging

from pypdf import PdfReader
from utils import chunk_text
import io

logger = logging.getLogger(__name__)

class DocumentIngestor:
    def __init__(self, embedder, store, chunk_size = 500, overlap=50):
        self._embedder = embedder
        self._store = store
        self._chunk_size = chunk_size
        self._overlap = overlap
    def ingest(self, file, filename):
        """Parse a PDF, chunk it, embed it, and store it. Returns the chunk count.

            Args:
                file: A path or any file-like object with the PDF bytes
                        (e.g. a Streamlit UploadedFile or io.BytesIO).
                filename: Name stored in the metadata as the document's source.
        """
        reader = PdfReader(file)
        items = []  # (chunk_text, page_number)
        for page_number, page in enumerate(reader.pages, start=1):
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

    def ingest_bytes(self, data, filename):
        return self.ingest(io.BytesIO(data), filename)