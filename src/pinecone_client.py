"""pinecone init + index helpers.

`pinecone` is imported lazily so this module imports even when the client is
not installed (the offline pipeline never touches Pinecone). The real client is
required only when one of these functions is actually called.
"""
import os


_INITIALIZED = False


def _pinecone():
    import pinecone  # lazy: real vector-DB path needs a key + network

    return pinecone


def init_pinecone():
    global _INITIALIZED
    if _INITIALIZED:
        return
    api_key = os.environ.get("PINECONE_API_KEY")
    env = os.environ.get("PINECONE_ENV")
    if not api_key or not env:
        raise RuntimeError("PINECONE_API_KEY / PINECONE_ENV not set")
    _pinecone().init(api_key=api_key, environment=env)
    _INITIALIZED = True


def ensure_index(name, dimension=1536, metric="cosine"):
    """create index if it doesn't already exist."""
    pinecone = _pinecone()
    init_pinecone()
    if name not in pinecone.list_indexes():
        pinecone.create_index(name=name, dimension=dimension, metric=metric)
    return pinecone.Index(name)


def list_namespaces(index_name):
    pinecone = _pinecone()
    init_pinecone()
    idx = pinecone.Index(index_name)
    stats = idx.describe_index_stats()
    return list(stats.get("namespaces", {}).keys())
