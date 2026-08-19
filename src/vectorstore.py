"""in-memory vector store: numpy cosine similarity over stored vectors.

A dependency free stand in for Pinecone. It holds vectors and metadata in
memory, supports namespaces and a simple equality metadata filter, and answers
top-k similarity queries with cosine similarity. The query() return shape
mirrors what src.query.similarity_search expects from a real Pinecone query:
a list of {"id", "score", "metadata"} dicts.
"""
import numpy as np


class InMemoryVectorStore:
    def __init__(self):
        # namespace -> dict(ids=list, vectors=np.ndarray, metadatas=list)
        self._ns = {}

    def _bucket(self, namespace):
        key = namespace or ""
        if key not in self._ns:
            self._ns[key] = {"ids": [], "vectors": None, "metadatas": []}
        return self._ns[key]

    def upsert(self, items, namespace=None):
        """items: list of {"id", "values", "metadata"}."""
        if not items:
            return 0
        b = self._bucket(namespace)
        new_vecs = np.array([it["values"] for it in items], dtype=np.float32)
        b["ids"].extend(it["id"] for it in items)
        b["metadatas"].extend(it["metadata"] for it in items)
        b["vectors"] = new_vecs if b["vectors"] is None else np.vstack([b["vectors"], new_vecs])
        return len(items)

    def query(self, vector, top_k=4, namespace=None, filter=None, include_metadata=True):
        b = self._bucket(namespace)
        if b["vectors"] is None or len(b["ids"]) == 0:
            return []
        q = np.asarray(vector, dtype=np.float32)
        mat = b["vectors"]
        qn = np.linalg.norm(q)
        mn = np.linalg.norm(mat, axis=1)
        denom = mn * (qn if qn > 0 else 1.0)
        denom[denom == 0] = 1.0
        scores = (mat @ q) / denom

        order = np.argsort(-scores)
        matches = []
        for i in order:
            meta = b["metadatas"][i]
            if filter and not all(meta.get(k) == v for k, v in filter.items()):
                continue
            m = {"id": b["ids"][i], "score": float(scores[i])}
            if include_metadata:
                m["metadata"] = meta
            matches.append(m)
            if len(matches) >= top_k:
                break
        return matches

    def count(self, namespace=None):
        return len(self._bucket(namespace)["ids"])

    def namespaces(self):
        return [k for k in self._ns.keys()]
