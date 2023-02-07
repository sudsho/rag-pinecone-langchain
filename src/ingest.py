"""ingest a PDF: load -> chunk -> embed -> upsert to pinecone."""
from pathlib import Path

import openai
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter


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
    vectors = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        resp = openai.Embedding.create(
            input=[c["text"] for c in batch],
            model=model,
        )
        # response order matches input order
        for j, item in enumerate(resp["data"]):
            vectors.append(item["embedding"])
    return vectors


if __name__ == "__main__":
    import sys
    pages = load_pdf(sys.argv[1])
    chunks = chunk_pages(pages)
    print("pages:", len(pages), "chunks:", len(chunks))
