"""bulk-ingest a folder of PDFs into pinecone."""
import argparse
from pathlib import Path

from src.utils import load_config, load_env
from src.openai_client import init_openai
from src.pinecone_client import init_pinecone, ensure_index
from src.ingest import ingest_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="folder of PDFs")
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    load_env()
    init_openai()
    init_pinecone()
    cfg = load_config(args.config)
    ensure_index(cfg["pinecone"]["index_name"], dimension=cfg["pinecone"]["dimension"])

    folder = Path(args.dir)
    pdfs = sorted(folder.glob("*.pdf"))
    print(f"found {len(pdfs)} PDFs")
    for p in pdfs:
        print("ingest:", p.name)
        res = ingest_file(
            path=str(p),
            index_name=cfg["pinecone"]["index_name"],
            namespace=args.namespace,
            chunk_size=cfg["chunking"]["chunk_size"],
            chunk_overlap=cfg["chunking"]["chunk_overlap"],
            embedding_model=cfg["embeddings"]["model"],
        )
        print("  ", res)


if __name__ == "__main__":
    main()
