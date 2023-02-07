"""pinecone init + index helpers."""
import os

import pinecone


_INITIALIZED = False


def init_pinecone():
    global _INITIALIZED
    if _INITIALIZED:
        return
    api_key = os.environ.get("PINECONE_API_KEY")
    env = os.environ.get("PINECONE_ENV")
    if not api_key or not env:
        raise RuntimeError("PINECONE_API_KEY / PINECONE_ENV not set")
    pinecone.init(api_key=api_key, environment=env)
    _INITIALIZED = True


def ensure_index(name, dimension=1536, metric="cosine"):
    """create index if it doesn't already exist."""
    init_pinecone()
    if name not in pinecone.list_indexes():
        pinecone.create_index(name=name, dimension=dimension, metric=metric)
    return pinecone.Index(name)


def list_namespaces(index_name):
    init_pinecone()
    idx = pinecone.Index(index_name)
    stats = idx.describe_index_stats()
    return list(stats.get("namespaces", {}).keys())
