"""FastAPI app for the RAG service."""
import os
import shutil
import tempfile

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.utils import load_config, load_env, get_logger
from src.openai_client import init_openai
from src.pinecone_client import init_pinecone, ensure_index
from src.query import build_qa_chain, ask, similarity_search, stream_answer
from src.ingest import ingest_file

load_env()
init_openai()
init_pinecone()

CFG = load_config()
log = get_logger("api")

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
        search_type=CFG["retrieval"].get("search_type", "similarity"),
        fetch_k=CFG["retrieval"].get("fetch_k", 20),
        lambda_mult=CFG["retrieval"].get("lambda_mult", 0.5),
    )
    return ask(chain, req.question)


@app.post("/ask_stream")
def ask_stream_endpoint(req: AskRequest):
    """server-sent style streaming. yields tokens as they come from openai."""
    matches = similarity_search(
        index_name=CFG["pinecone"]["index_name"],
        query=req.question,
        k=req.k or CFG["retrieval"]["k"],
        namespace=req.namespace,
    )

    def generate():
        for token in stream_answer(req.question, matches, llm_model=CFG["llm"]["model"]):
            yield token

    return StreamingResponse(generate(), media_type="text/plain")


@app.post("/upload")
def upload(file: UploadFile = File(...), namespace: str = Form(None)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="only PDFs are supported")
    ensure_index(CFG["pinecone"]["index_name"], dimension=CFG["pinecone"]["dimension"])
    tmpdir = tempfile.mkdtemp()
    try:
        path = os.path.join(tmpdir, file.filename)
        with open(path, "wb") as out:
            shutil.copyfileobj(file.file, out)
        result = ingest_file(
            path=path,
            index_name=CFG["pinecone"]["index_name"],
            namespace=namespace,
            chunk_size=CFG["chunking"]["chunk_size"],
            chunk_overlap=CFG["chunking"]["chunk_overlap"],
            embedding_model=CFG["embeddings"]["model"],
        )
        return {"status": "ok", **result}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
