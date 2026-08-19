"""offline RAG pipeline.

Wires the dependency free pieces into one end-to-end flow that needs no API
keys and no network:

    load docs -> chunk -> embed (hashing) -> in-memory store
    query -> embed -> top-k cosine retrieve -> extractive cited answer

When openai/pinecone ARE installed and keys are set, the same shape is served
by the real modules (src.ingest / src.query); this module is the fallback that
always runs. It reuses chunk_pages() from src.ingest so chunking behaviour is
identical to the real path.
"""
import hashlib
from pathlib import Path

from src.ingest import chunk_pages, _vector_id
from src.embeddings import get_embedder
from src.vectorstore import InMemoryVectorStore
from src.llm import get_llm


def load_document(path):
    """return list of (page_num, text) for a .txt/.md or .pdf file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return [(0, path.read_text(encoding="utf-8"))]
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    raise ValueError(f"unsupported document type: {suffix}")


class OfflineRAG:
    def __init__(self, chunk_size=500, chunk_overlap=50, k=4, embed_dim=256):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.k = k
        self.embedder, self.embed_backend = get_embedder(dim=embed_dim)
        self.llm, self.llm_backend = get_llm()
        self.store = InMemoryVectorStore()

    def ingest_path(self, path, namespace=None):
        source = Path(path).name
        pages = load_document(path)
        chunks = chunk_pages(pages, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        if not chunks:
            return {"source": source, "pages": len(pages), "chunks": 0, "upserted": 0}
        vectors = self.embedder.embed_documents([c["text"] for c in chunks])
        items = []
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            items.append({
                "id": _vector_id(source, chunk["page"], i),
                "values": vec,
                "metadata": {"source": source, "page": chunk["page"], "text": chunk["text"]},
            })
        n = self.store.upsert(items, namespace=namespace)
        return {"source": source, "pages": len(pages), "chunks": len(chunks), "upserted": n}

    def ingest_dir(self, directory, namespace=None, patterns=("*.txt", "*.md", "*.pdf")):
        directory = Path(directory)
        results = []
        files = sorted({p for pat in patterns for p in directory.glob(pat)})
        for p in files:
            results.append(self.ingest_path(p, namespace=namespace))
        return results

    def retrieve(self, question, k=None, namespace=None, filter=None):
        qvec = self.embedder.embed_query(question)
        return self.store.query(qvec, top_k=k or self.k, namespace=namespace, filter=filter)

    def ask(self, question, k=None, namespace=None, filter=None):
        matches = self.retrieve(question, k=k, namespace=namespace, filter=filter)
        result = self.llm.answer(question, matches)
        result["matches"] = [
            {
                "score": round(m["score"], 4),
                "source": m["metadata"].get("source"),
                "page": m["metadata"].get("page"),
                "snippet": m["metadata"].get("text", "")[:80],
            }
            for m in matches
        ]
        return result
