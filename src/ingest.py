"""ingest a PDF: load -> chunk -> embed -> upsert to pinecone."""
from pathlib import Path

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
    """split per-page text into chunks. each chunk keeps its page number."""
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


if __name__ == "__main__":
    import sys
    pages = load_pdf(sys.argv[1])
    chunks = chunk_pages(pages)
    print("pages:", len(pages), "chunks:", len(chunks))
