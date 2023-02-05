"""ingest a PDF: load -> chunk -> embed -> upsert to pinecone."""
from pathlib import Path

from pypdf import PdfReader


def load_pdf(path):
    """return list of (page_num, text) tuples for a PDF."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((i, text))
    return pages


if __name__ == "__main__":
    import sys
    pages = load_pdf(sys.argv[1])
    print("loaded", len(pages), "pages")
    for i, t in pages[:1]:
        print("page", i, "->", t[:200])
