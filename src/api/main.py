"""FastAPI app for the RAG service."""
from fastapi import FastAPI

app = FastAPI(title="rag-pinecone-langchain")


@app.get("/health")
def health():
    return {"status": "ok"}
