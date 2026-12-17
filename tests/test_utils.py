"""Unit tests for the sliding-window word chunker in `utils.py`."""

from utils import chunk_text


def test_chunk_text_basic_split() -> None:
    """Verify long text is split into multiple string chunks."""
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text(text, chunk_size=50, overlap=10)

    assert len(chunks) > 1
    assert all(isinstance(c, str) for c in chunks)


def test_chunk_text_short_text_single_chunk() -> None:
    """Verify text shorter than `chunk_size` remains a single chunk."""
    text = "short text"
    chunks = chunk_text(text, chunk_size=500, overlap=50)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_overlap_works() -> None:
    """Verify consecutive chunks share overlapping boundary words."""
    text = " ".join(f"word{i}" for i in range(20))
    chunks = chunk_text(text, chunk_size=10, overlap=5)

    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert len(first_words & second_words) > 0


def test_chunk_text_empty_string() -> None:
    """Verify empty input returns an empty list (or a single empty chunk)."""
    chunks = chunk_text("", chunk_size=500, overlap=50)

    assert chunks == [] or chunks == [""]