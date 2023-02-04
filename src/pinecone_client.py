"""pinecone init + index helpers."""
import os
import pinecone


def init_pinecone():
    api_key = os.environ.get("PINECONE_API_KEY")
    env = os.environ.get("PINECONE_ENV")
    if not api_key or not env:
        raise RuntimeError("PINECONE_API_KEY / PINECONE_ENV not set")
    pinecone.init(api_key=api_key, environment=env)
