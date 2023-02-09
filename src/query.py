"""query side: similarity search against pinecone, plus a RetrievalQA chain."""
import openai
import pinecone


def embed_query(text, model="text-embedding-ada-002"):
    resp = openai.Embedding.create(input=[text], model=model)
    return resp["data"][0]["embedding"]


def similarity_search(index_name, query, k=4, namespace=None):
    """raw pinecone query for a string, returns list of matches with metadata."""
    idx = pinecone.Index(index_name)
    vec = embed_query(query)
    res = idx.query(
        vector=vec,
        top_k=k,
        include_metadata=True,
        namespace=namespace,
    )
    return res.get("matches", [])
