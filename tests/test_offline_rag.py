"""tests for the offline RAG machinery (hashing embedder, in-memory store,
extractive llm, end-to-end pipeline). No keys, no network."""
import numpy as np

from src.embeddings import HashingEmbedder, get_embedder
from src.vectorstore import InMemoryVectorStore
from src.llm import ExtractiveLLM, get_llm
from src.rag import OfflineRAG


def test_hashing_embedder_is_deterministic_and_normalized():
    emb = HashingEmbedder(dim=64)
    a = emb.embed_query("cosine similarity metric")
    b = emb.embed_query("cosine similarity metric")
    assert np.allclose(a, b)
    assert a.shape == (64,)
    assert abs(np.linalg.norm(a) - 1.0) < 1e-5


def test_hashing_embedder_similarity_reflects_overlap():
    emb = HashingEmbedder(dim=256)
    q = emb.embed_query("vector database cosine similarity")
    close = emb.embed_query("a vector database uses cosine similarity")
    far = emb.embed_query("bananas grow in tropical climates")
    assert float(q @ close) > float(q @ far)


def test_get_embedder_falls_back_to_hashing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    emb, backend = get_embedder(prefer_openai=True)
    assert backend == "hashing"
    assert isinstance(emb, HashingEmbedder)


def test_in_memory_store_topk_and_namespace():
    store = InMemoryVectorStore()
    store.upsert([
        {"id": "1", "values": [1.0, 0.0], "metadata": {"text": "a", "page": 0}},
        {"id": "2", "values": [0.0, 1.0], "metadata": {"text": "b", "page": 1}},
    ], namespace="ns")
    assert store.count(namespace="ns") == 2
    res = store.query([1.0, 0.05], top_k=1, namespace="ns")
    assert len(res) == 1
    assert res[0]["id"] == "1"
    assert res[0]["score"] > 0.9
    # other namespace is empty
    assert store.query([1.0, 0.0], top_k=1, namespace="other") == []


def test_in_memory_store_metadata_filter():
    store = InMemoryVectorStore()
    store.upsert([
        {"id": "1", "values": [1.0, 0.0], "metadata": {"source": "x", "text": "a"}},
        {"id": "2", "values": [0.9, 0.1], "metadata": {"source": "y", "text": "b"}},
    ])
    res = store.query([1.0, 0.0], top_k=5, filter={"source": "y"})
    assert [m["id"] for m in res] == ["2"]


def test_extractive_llm_cites_and_declines():
    llm = ExtractiveLLM()
    matches = [{"metadata": {"text": "Cosine similarity measures the angle between vectors.", "page": 3, "source": "d.txt"}}]
    ans = llm.answer("What does cosine similarity measure?", matches)
    assert "cosine" in ans["answer"].lower()
    assert "[p. 3]" in ans["answer"]
    assert ans["sources"] == [{"source": "d.txt", "page": 3}]
    # unrelated question -> no overlap -> decline
    none = llm.answer("Who won the world cup?", matches)
    assert none["answer"] == "I don't know."


def test_get_llm_falls_back_to_extractive(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm, backend = get_llm(prefer_openai=True)
    assert backend == "extractive"
    assert isinstance(llm, ExtractiveLLM)


def test_offline_rag_end_to_end():
    rag = OfflineRAG(k=3)
    res = rag.ingest_dir("data/corpus", namespace="t")
    assert sum(r["chunks"] for r in res) > 0
    assert rag.store.count(namespace="t") == sum(r["chunks"] for r in res)

    out = rag.ask("What similarity metric do vector databases use?", namespace="t")
    assert "cosine" in out["answer"].lower()
    assert out["sources"]
    assert out["matches"]
    # top hit should be the vector database doc
    assert out["matches"][0]["source"] == "vector_databases.txt"

    miss = rag.ask("What is the capital of France?", namespace="t")
    assert miss["answer"] == "I don't know."
