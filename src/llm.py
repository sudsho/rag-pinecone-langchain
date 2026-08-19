"""answer generators.

* ExtractiveLLM - dependency free, deterministic. It does not call any model.
  Given a question and the retrieved chunks, it scores each sentence in the
  context by term overlap with the question and stitches the best sentences
  into an answer, appending page/source citations. This is the offline stand
  in for the OpenAI chat model: no key, no network, fully reproducible.
* OpenAIChatLLM - the real path (gpt-3.5-turbo). Imported lazily and only used
  when an OPENAI_API_KEY is available.
"""
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "on",
    "that", "this", "it", "as", "with", "by", "be", "at", "from", "what", "which",
    "how", "why", "when", "where", "does", "do", "can", "into", "so", "than",
}


def _terms(text):
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1}


def _split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


class ExtractiveLLM:
    """deterministic extractive answerer (offline, no keys)."""

    def __init__(self, max_sentences=2):
        self.max_sentences = max_sentences

    def answer(self, question, matches):
        q_terms = _terms(question)
        scored = []
        for m in matches:
            meta = m.get("metadata", {})
            page = meta.get("page")
            source = meta.get("source")
            for sent in _split_sentences(meta.get("text", "")):
                overlap = len(q_terms & _terms(sent))
                if overlap > 0:
                    scored.append((overlap, len(sent), sent, page, source))

        if not scored:
            return {"answer": "I don't know.", "sources": []}

        # best overlap first; shorter sentence breaks ties (more focused)
        scored.sort(key=lambda x: (-x[0], x[1]))
        picked = scored[: self.max_sentences]

        sentences, sources, seen = [], [], set()
        for _, _, sent, page, source in picked:
            cite = f"[p. {page}]" if page is not None else f"[{source}]"
            sentences.append(f"{sent} {cite}")
            key = (source, page)
            if key not in seen:
                seen.add(key)
                sources.append({"source": source, "page": page})
        return {"answer": " ".join(sentences), "sources": sources}


class OpenAIChatLLM:
    """real OpenAI chat completion. Only importable when openai is installed."""

    def __init__(self, model="gpt-3.5-turbo", temperature=0.0):
        import openai  # noqa: F401 (import guarded: only used with a real key)

        self.model = model
        self.temperature = temperature
        self._openai = openai

    def answer(self, question, matches):
        context = "\n\n".join(
            f"[page {m['metadata'].get('page')}] {m['metadata'].get('text', '')}"
            for m in matches
        )
        messages = [
            {"role": "system", "content": "Answer using only the provided context. Cite page numbers."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        resp = self._openai.ChatCompletion.create(
            model=self.model, messages=messages, temperature=self.temperature
        )
        answer = resp["choices"][0]["message"]["content"]
        sources = [
            {"source": m["metadata"].get("source"), "page": m["metadata"].get("page")}
            for m in matches
        ]
        return {"answer": answer, "sources": sources}


def get_llm(prefer_openai=False, model="gpt-3.5-turbo", temperature=0.0):
    """return an answerer. Falls back to ExtractiveLLM when openai is not
    available or no key is set, so the offline path always works."""
    import os

    if prefer_openai and os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAIChatLLM(model=model, temperature=temperature), "openai"
        except Exception:
            pass
    return ExtractiveLLM(), "extractive"
