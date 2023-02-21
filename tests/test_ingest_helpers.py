"""tests for the small pure helpers in ingest.py."""
from src.ingest import _vector_id, embed_chunks, upsert_chunks


def test_vector_id_is_deterministic():
    a = _vector_id("foo.pdf", 1, 5)
    b = _vector_id("foo.pdf", 1, 5)
    assert a == b
    assert len(a) == 24


def test_vector_id_changes_with_inputs():
    a = _vector_id("foo.pdf", 1, 5)
    b = _vector_id("bar.pdf", 1, 5)
    c = _vector_id("foo.pdf", 2, 5)
    d = _vector_id("foo.pdf", 1, 6)
    assert len({a, b, c, d}) == 4


def test_embed_chunks_empty():
    # should NOT call openai when there's nothing to embed.
    assert embed_chunks([]) == []


def test_upsert_chunks_empty():
    # should NOT touch pinecone when there's nothing to upsert.
    assert upsert_chunks("any-index", "f.pdf", [], []) == 0
