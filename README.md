# rag-pinecone-langchain

RAG over arbitrary PDFs using LangChain, Pinecone and OpenAI. Ships a FastAPI
backend with `/ask` (and a streaming `/ask_stream`) plus a Streamlit UI for
upload-and-chat.

## what it does

1. you upload a PDF
2. it's split into chunks (recursive splitter) and embedded with `text-embedding-ada-002`
3. vectors go into a Pinecone index
4. on a question, top-k chunks are retrieved (similarity or MMR)
5. `gpt-3.5-turbo` answers using only those chunks, with page-number citations

## architecture

```
+------------+         +-------------+         +-------------+
|            |  upload |             |  embed  |             |
|  Streamlit +-------> |   FastAPI   +-------> |   OpenAI    |
|   (UI)     |  ask    |  /upload    |         |  (ada-002,  |
|            | <-----+ |  /ask       | <-----+ |   gpt-3.5)  |
+------------+         |  /ask_stream|         +-------------+
                       +------+------+
                              |
                              | upsert / query
                              v
                       +-------------+
                       |  Pinecone   |
                       |   index     |
                       +-------------+
```

## stack

- `langchain` 0.0.131 (RetrievalQA + vectorstore wrapper)
- `pinecone-client` 2.x for the vector index
- `openai` 0.27 (embeddings + chat completion, with streaming)
- `pypdf` 3.5 for PDF text extraction
- `fastapi` + `uvicorn` for the API
- `streamlit` 1.21 for the UI

## setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env and put in your OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_ENV
```

## run locally

```bash
make ingest   # chunk + upsert sample PDF to pinecone
make api      # FastAPI on :8000
make ui       # Streamlit on :8501  (open http://localhost:8501)
```

## run with docker

```bash
docker compose up --build
# api  -> http://localhost:8000/docs
# ui   -> http://localhost:8501
```

## bulk ingest

```bash
python scripts/run_ingest.py --dir /path/to/pdfs --namespace mybatch
```

## config

All knobs live in `configs/default.yaml` -- chunk size, overlap, retrieval
strategy (similarity vs mmr), top-k, model name, etc.

## tests

```bash
pytest -q
```

unit tests cover chunking, prompt rendering, vector-id determinism, config
loading and the `/health` endpoint. there's no test that actually calls
openai/pinecone -- those are mocked out.

## CI

Sample GitHub Actions workflow at `ci/test.yml.example`. Move to
`.github/workflows/test.yml` to enable.

## status

works end-to-end on a single doc and a folder of docs. next up: better
chunking for tables, multi-doc namespaces in the UI, eval harness with a few
QA pairs.

## license

MIT
