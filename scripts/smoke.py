"""offline smoke test for the RAG pipeline.

Runs the whole flow with NO API keys, NO network, NO model downloads:

    ingest bundled docs -> embed (hashing) -> in-memory vector store
    -> embed query -> top-k cosine retrieve -> extractive cited answer

Exits non-zero if anything is wrong, so `make smoke` / CI can gate on it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag import OfflineRAG

CORPUS_DIR = os.path.join("data", "corpus")

QUESTIONS = [
    "What similarity metric do vector databases use?",
    "What are the four stages of a RAG pipeline?",
    "Why is chunk overlap useful?",
    "What is the capital of France?",  # not in corpus -> expect I don't know
]


def main():
    print("=" * 66)
    print("RAG offline smoke  (pinecone + langchain + openai all stubbed out)")
    print("=" * 66)

    rag = OfflineRAG(chunk_size=500, chunk_overlap=60, k=3)
    print(f"embedding backend : {rag.embed_backend}")
    print(f"llm backend       : {rag.llm_backend}")
    print(f"vector store      : {type(rag.store).__name__}")
    print()

    print(f"ingesting corpus from {CORPUS_DIR} ...")
    results = rag.ingest_dir(CORPUS_DIR, namespace="smoke")
    total_chunks = sum(r["chunks"] for r in results)
    for r in results:
        print(f"  {r['source']:<40} pages={r['pages']} chunks={r['chunks']}")
    print(f"total vectors in store: {rag.store.count(namespace='smoke')}")
    print()

    assert results, "no documents ingested"
    assert total_chunks > 0, "no chunks produced"
    assert rag.store.count(namespace="smoke") == total_chunks, "store count mismatch"

    ok = True
    for q in QUESTIONS:
        res = rag.ask(q, namespace="smoke")
        print("-" * 66)
        print(f"Q: {q}")
        print(f"A: {res['answer']}")
        if res["sources"]:
            cites = ", ".join(
                f"{s['source']} p.{s['page']}" for s in res["sources"]
            )
            print(f"   sources: {cites}")
        print("   retrieved:")
        for m in res["matches"]:
            print(f"     [{m['score']:.3f}] {m['source']} p.{m['page']}: {m['snippet']}...")

        if q.startswith("What is the capital"):
            if res["answer"].strip().lower().rstrip(".") != "i don't know":
                print("   !! expected 'I don't know' for out-of-corpus question")
                ok = False
        else:
            if not res["matches"]:
                print("   !! expected at least one retrieved chunk")
                ok = False
            if not res["sources"]:
                print("   !! expected at least one citation")
                ok = False

    print("=" * 66)
    if ok:
        print("SMOKE PASSED")
        return 0
    print("SMOKE FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
