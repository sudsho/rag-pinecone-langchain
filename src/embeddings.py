"""embedding backends.

Two backends:

* HashingEmbedder  - dependency free, deterministic, numpy only. Hashes word
  tokens into a fixed dimensional bag of words vector and L2 normalises it, so
  cosine similarity reflects term overlap. This is what the offline smoke uses:
  no API key, no model download, no network.
* OpenAIEmbedder   - the real embedding path (text-embedding-ada-002). Imported
  lazily and only used when an OPENAI_API_KEY is available.

The public interface is embed_documents(list_of_str) and embed_query(str),
both returning numpy float32 arrays, matching how langchain embedders behave.
"""
import hashlib
import re

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text):
    return _TOKEN_RE.findall(text.lower())


class HashingEmbedder:
    """deterministic bag of words hashing embedder (offline, no keys)."""

    def __init__(self, dim=256):
        self.dim = dim

    def _embed_one(self, text):
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts):
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts])

    def embed_query(self, text):
        return self._embed_one(text)


class OpenAIEmbedder:
    """real OpenAI embeddings. Only importable when openai is installed."""

    def __init__(self, model="text-embedding-ada-002"):
        import openai  # noqa: F401  (import guarded: only used with a real key)

        self.model = model
        self._openai = openai

    def embed_documents(self, texts):
        resp = self._openai.Embedding.create(input=list(texts), model=self.model)
        return np.array([d["embedding"] for d in resp["data"]], dtype=np.float32)

    def embed_query(self, text):
        resp = self._openai.Embedding.create(input=[text], model=self.model)
        return np.array(resp["data"][0]["embedding"], dtype=np.float32)


def get_embedder(prefer_openai=False, model="text-embedding-ada-002", dim=256):
    """return an embedder. Falls back to HashingEmbedder when openai is not
    available or no key is set, so the offline path always works."""
    import os

    if prefer_openai and os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAIEmbedder(model=model), "openai"
        except Exception:
            pass
    return HashingEmbedder(dim=dim), "hashing"
