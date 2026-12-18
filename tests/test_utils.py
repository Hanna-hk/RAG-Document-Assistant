"""Unit tests for the word-based sliding-window chunker in `utils.py`."""

from utils import chunk_text


def test_chunk_text_basic_split() -> None:
    """Ensure text longer than `chunk_size` splits into multiple string chunks.
    Verifies that a 100-word input with `chunk_size=50` produces more than one
    chunk and that every returned element is a `str`.
    """
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text(text, chunk_size=50, overlap=10)

    assert len(chunks) > 1
    assert all(isinstance(c, str) for c in chunks)


def test_chunk_text_short_text_single_chunk() -> None:
    """Ensure input shorter than `chunk_size` stays in a single unmodified chunk.
    Verifies that short text returns a one-element list matching the original string.
    """
    text = "short text"
    chunks = chunk_text(text, chunk_size=500, overlap=50)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_overlap_works() -> None:
    """Ensure adjacent chunks share overlapping words at their boundary.
    Verifies that with `chunk_size=10` and `overlap=5`, the first two chunks
    have a non-empty word intersection.
    """
    text = " ".join(f"word{i}" for i in range(20))
    chunks = chunk_text(text, chunk_size=10, overlap=5)

    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert len(first_words & second_words) > 0


def test_chunk_text_empty_string() -> None:
    """Ensure an empty string produces no real content (`[]` or `[""]`).
    Verifies boundary behavior when `chunk_text` receives empty input.
    """
    chunks = chunk_text("", chunk_size=500, overlap=50)

    assert chunks == [] or chunks == [""]