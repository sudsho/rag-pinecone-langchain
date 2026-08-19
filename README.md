# rag-pinecone-langchain

RAG over arbitrary PDFs using LangChain, Pinecone and OpenAI. Ships a FastAPI
backend with `/ask` (and a streaming `/ask_stream`) plus a Streamlit UI for
upload-and-chat.

## Quick start (runs offline, no keys)

The full stack wants a Pinecone API key, a Pinecone environment and an OpenAI
key. To make the pipeline runnable with none of that, the repo ships an offline
path that swaps in dependency free stand ins:

- a **hashing embedder** (numpy bag of words, L2 normalised) instead of OpenAI embeddings
- an **in-memory vector store** (numpy cosine similarity) instead of Pinecone
- an **extractive LLM** (deterministic sentence selection with citations) instead of gpt-3.5

It ingests the bundled docs in `data/corpus/`, embeds a query, retrieves the
top-k chunks by cosine similarity, and returns a cited answer. No keys, no
network, no model download.

```
$ python scripts/smoke.py        # or: make smoke
==================================================================
RAG offline smoke  (pinecone + langchain + openai all stubbed out)
==================================================================
embedding backend : hashing
llm backend       : extractive
vector store      : InMemoryVectorStore

ingesting corpus from data\corpus ...
  retrieval_augmented_generation.txt       pages=1 chunks=4
  text_chunking.txt                        pages=1 chunks=3
  vector_databases.txt                     pages=1 chunks=4
total vectors in store: 11

------------------------------------------------------------------
Q: What similarity metric do vector databases use?
A: Vector Databases and Similarity Search  A vector database stores high dimensional embeddings and answers nearest neighbor queries over them. [p. 0] The most common similarity metric is cosine similarity, which measures the angle between two vectors and ignores their magnitude. [p. 0]
   sources: vector_databases.txt p.0
   retrieved:
     [0.287] vector_databases.txt p.0: Vector Databases and Similarity Search ...
     [0.195] vector_databases.txt p.0: can be matched against millions of stored vectors quickly ...
     [0.102] vector_databases.txt p.0: related. Euclidean distance and dot product are also used ...
------------------------------------------------------------------
Q: What are the four stages of a RAG pipeline?
A: A RAG pipeline has four stages. [p. 0]
   sources: retrieval_augmented_generation.txt p.0
------------------------------------------------------------------
Q: Why is chunk overlap useful?
A: Chunk overlap repeats a small number of characters from the end of one chunk at the start of the next. [p. 0] A typical configuration uses a chunk size of a few hundred to a thousand characters with an overlap of ten to twenty percent. [p. 0]
   sources: text_chunking.txt p.0
------------------------------------------------------------------
Q: What is the capital of France?
A: I don't know.
==================================================================
SMOKE PASSED
```

The last question is deliberately out of corpus: nothing in the docs overlaps
it, so the extractive answerer declines with "I don't know" instead of
inventing an answer, the same grounding contract the real LLM path enforces.

Run the tests (all offline, openai/pinecone/langchain not required):

```
$ pytest -q
......................
22 passed in 2.04s
```

### What a real LLM and vector DB add

The offline path proves the wiring end to end, but the stand ins are simple on
purpose. Swapping in the real components upgrades quality without changing the
shape of the pipeline:

- **OpenAI `text-embedding-ada-002`** gives semantic embeddings, so a question
  and its answer land near each other even when they share no words. The
  hashing embedder only matches on literal term overlap.
- **Pinecone** provides a persistent, horizontally scalable ANN index with
  metadata filtering and namespaces across millions of vectors. The in-memory
  store is a brute-force numpy scan that lives only for the process.
- **`gpt-3.5-turbo`** writes fluent, synthesised answers. The extractive
  answerer only stitches together sentences copied verbatim from the retrieved
  chunks.

The real path lives in `src/ingest.py`, `src/query.py` and `src/api/main.py`
and is documented under `setup` and `run locally` below. Those modules import
openai/pinecone/langchain lazily, so the package imports and the offline demo
run even when the heavy deps are not installed.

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
