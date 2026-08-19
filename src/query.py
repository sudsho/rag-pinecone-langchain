"""query side: similarity search against pinecone, plus a RetrievalQA chain.

openai / pinecone / langchain are imported lazily inside each function so this
module imports even when those packages are absent (the offline pipeline in
src.rag does not use this module). The real key-requiring path is unchanged; it
just needs the packages installed at call time.
"""


def embed_query(text, model="text-embedding-ada-002"):
    import openai

    resp = openai.Embedding.create(input=[text], model=model)
    return resp["data"][0]["embedding"]


def similarity_search(index_name, query, k=4, namespace=None, filter=None):
    """raw pinecone query for a string, returns list of matches with metadata.

    filter is a pinecone metadata filter dict, e.g. {"source": "foo.pdf"}.
    """
    import pinecone

    idx = pinecone.Index(index_name)
    vec = embed_query(query)
    kwargs = dict(
        vector=vec,
        top_k=k,
        include_metadata=True,
        namespace=namespace,
    )
    if filter:
        kwargs["filter"] = filter
    res = idx.query(**kwargs)
    return res.get("matches", [])


def build_qa_chain(index_name, namespace=None, k=4, llm_model="gpt-3.5-turbo",
                   temperature=0.0, search_type="similarity", fetch_k=20, lambda_mult=0.5):
    """LangChain RetrievalQA wired to a Pinecone vector store.

    search_type: "similarity" or "mmr". mmr trades off relevance vs diversity,
    which helps when the doc has many near-duplicate passages.
    """
    from langchain.chains import RetrievalQA
    from langchain.chat_models import ChatOpenAI
    from langchain.embeddings.openai import OpenAIEmbeddings
    from langchain.vectorstores import Pinecone as LCPinecone

    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vectorstore = LCPinecone.from_existing_index(
        index_name=index_name,
        embedding=embeddings,
        namespace=namespace,
        text_key="text",
    )
    if search_type == "mmr":
        search_kwargs = {"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult}
    else:
        search_kwargs = {"k": k}
    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )
    llm = ChatOpenAI(model_name=llm_model, temperature=temperature)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    return chain


def stream_answer(question, matches, llm_model="gpt-3.5-turbo"):
    """call the chat completion API with stream=True. yields token strings."""
    import openai

    context = "\n\n".join(
        f"[page {m['metadata'].get('page')}] {m['metadata'].get('text','')}"
        for m in matches
    )
    messages = [
        {"role": "system", "content": "Answer using only the provided context. Cite page numbers."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    resp = openai.ChatCompletion.create(
        model=llm_model,
        messages=messages,
        stream=True,
        temperature=0.0,
    )
    for chunk in resp:
        delta = chunk["choices"][0].get("delta", {})
        token = delta.get("content")
        if token:
            yield token


def ask(chain, question):
    """run the chain. returns dict with answer + sources."""
    result = chain({"query": question})
    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "page": doc.metadata.get("page"),
            "source": doc.metadata.get("source"),
            "snippet": doc.page_content[:200],
        })
    return {"answer": result["result"], "sources": sources}
