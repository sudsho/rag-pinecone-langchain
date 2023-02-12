"""FastAPI app for the RAG service."""
from fastapi import FastAPI
from pydantic import BaseModel

from src.utils import load_config, load_env
from src.openai_client import init_openai
from src.pinecone_client import init_pinecone
from src.query import build_qa_chain, ask

load_env()
init_openai()
init_pinecone()

CFG = load_config()

app = FastAPI(title="rag-pinecone-langchain")


class AskRequest(BaseModel):
    question: str
    namespace: str | None = None
    k: int | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    chain = build_qa_chain(
        index_name=CFG["pinecone"]["index_name"],
        namespace=req.namespace,
        k=req.k or CFG["retrieval"]["k"],
        llm_model=CFG["llm"]["model"],
        temperature=CFG["llm"]["temperature"],
    )
    return ask(chain, req.question)
