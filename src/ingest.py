"""ingest a PDF: load -> chunk -> embed -> upsert to pinecone."""
import argparse
import hashlib
from pathlib import Path

from pypdf import PdfReader

# Heavy / key-requiring deps are guarded so the pure helpers (chunk_pages,
# _vector_id) and the offline pipeline import with no openai/pinecone/langchain
# installed. They are imported lazily inside the functions that actually need a
# real key + network.
try:  # pragma: no cover - exercised only when langchain is installed
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    _HAVE_LC_SPLITTER = True
except Exception:  # fall back to the dependency free splitter
    from src.textsplit import SimpleRecursiveSplitter as RecursiveCharacterTextSplitter
    _HAVE_LC_SPLITTER = False

from src.utils import load_config, load_env, get_logger


log = get_logger("ingest")


def load_pdf(path):
    """return list of (page_num, text) tuples for a PDF."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((i, text))
    return pages


def chunk_pages(pages, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page_num, text in pages:
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            chunks.append({"page": page_num, "text": piece})
    return chunks


def embed_chunks(chunks, model="text-embedding-ada-002", batch_size=64):
    """call openai embeddings in batches. returns list of vectors."""
    if not chunks:
        return []
    import openai  # lazy: real embedding path needs a key + network

    vectors = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        resp = openai.Embedding.create(
            input=[c["text"] for c in batch],
            model=model,
        )
        for item in resp["data"]:
            vectors.append(item["embedding"])
    return vectors


def _vector_id(source, page, idx):
    h = hashlib.md5(f"{source}::{page}::{idx}".encode()).hexdigest()
    return h[:24]


def upsert_chunks(index_name, source, chunks, vectors, namespace=None, batch=100):
    """upsert (id, vector, metadata) triples into pinecone."""
    if not chunks or not vectors:
        return 0
    import pinecone  # lazy: real upsert path needs a key + network

    idx = pinecone.Index(index_name)
    items = []
    for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
        items.append({
            "id": _vector_id(source, chunk["page"], i),
            "values": vec,
            "metadata": {
                "source": source,
                "page": chunk["page"],
                "text": chunk["text"],
            },
        })
    for j in range(0, len(items), batch):
        idx.upsert(vectors=items[j : j + batch], namespace=namespace)
    return len(items)


def ingest_file(path, index_name, namespace=None, chunk_size=500, chunk_overlap=50,
                embedding_model="text-embedding-ada-002"):
    """end-to-end: read pdf, chunk, embed, upsert. returns counts."""
    log.info("ingesting %s", path)
    pages = load_pdf(path)
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    log.info("chunked into %d pieces from %d pages", len(chunks), len(pages))
    vectors = embed_chunks(chunks, model=embedding_model)
    n = upsert_chunks(index_name, source=Path(path).name, chunks=chunks,
                      vectors=vectors, namespace=namespace)
    log.info("upserted %d vectors", n)
    return {"pages": len(pages), "chunks": len(chunks), "upserted": n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    from src.openai_client import init_openai
    from src.pinecone_client import init_pinecone, ensure_index

    load_env()
    init_openai()
    init_pinecone()

    cfg = load_config(args.config)
    ensure_index(cfg["pinecone"]["index_name"], dimension=cfg["pinecone"]["dimension"])
    res = ingest_file(
        path=args.pdf,
        index_name=cfg["pinecone"]["index_name"],
        namespace=args.namespace,
        chunk_size=cfg["chunking"]["chunk_size"],
        chunk_overlap=cfg["chunking"]["chunk_overlap"],
        embedding_model=cfg["embeddings"]["model"],
    )
    print(res)


if __name__ == "__main__":
    main()
