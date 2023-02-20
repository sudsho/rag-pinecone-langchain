"""tests for the chunking pipeline (no openai/pinecone calls)."""
from src.ingest import chunk_pages


def _fake_pages(n_pages=3, chars_per_page=2000):
    pages = []
    for i in range(n_pages):
        pages.append((i, ("word " * (chars_per_page // 5)).strip()))
    return pages


def test_chunks_have_text_and_page():
    pages = _fake_pages()
    chunks = chunk_pages(pages, chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 0
    for c in chunks:
        assert "text" in c
        assert "page" in c
        assert isinstance(c["page"], int)
        assert len(c["text"]) > 0


def test_empty_pages_skipped():
    pages = [(0, ""), (1, "hello world. " * 60), (2, "   ")]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)
    pages_seen = {c["page"] for c in chunks}
    assert pages_seen == {1}


def test_chunk_size_is_respected_roughly():
    pages = _fake_pages(n_pages=1, chars_per_page=4000)
    small = chunk_pages(pages, chunk_size=200, chunk_overlap=20)
    big = chunk_pages(pages, chunk_size=1000, chunk_overlap=100)
    # smaller chunk size should produce more chunks
    assert len(small) > len(big)
