"""thin wrapper around openai for embeddings + chat completion."""
import os
import openai


def init_openai():
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set")
    openai.api_key = key
