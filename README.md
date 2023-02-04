# rag-pinecone-langchain

RAG over arbitrary PDFs with LangChain, Pinecone and OpenAI. Ships a FastAPI
backend with an /ask endpoint and a small Streamlit UI to upload a doc and
chat with it.

## stack

- `langchain` 0.0.131 for the RetrievalQA chain
- `pinecone` for the vector index
- OpenAI `text-embedding-ada-002` for embeddings, `gpt-3.5-turbo` for the LLM
- `pypdf` for PDF loading
- FastAPI + Streamlit on top

## setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in keys
```

## usage

```bash
make ingest         # chunk + upsert sample PDF to pinecone
make api            # FastAPI on :8000
make ui             # Streamlit on :8501
```

## status

Work in progress.
