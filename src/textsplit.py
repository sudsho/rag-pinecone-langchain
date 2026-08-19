"""local recursive character splitter.

A dependency free stand in for langchain's RecursiveCharacterTextSplitter,
used when langchain is not installed so the offline pipeline and the chunking
tests still work. Same idea: try separators from coarse to fine, keep pieces
under chunk_size, and stitch overlap between neighbours.
"""


class SimpleRecursiveSplitter:
    def __init__(self, chunk_size=500, chunk_overlap=50, separators=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split(self, text, separators):
        if len(text) <= self.chunk_size or not separators:
            return [text]
        sep = separators[0]
        rest = separators[1:]
        parts = text.split(sep) if sep else list(text)
        pieces = []
        for part in parts:
            unit = part + sep if sep else part
            if len(unit) <= self.chunk_size:
                pieces.append(unit)
            else:
                pieces.extend(self._split(unit, rest))
        return pieces

    def split_text(self, text):
        raw = [p for p in self._split(text, self.separators) if p.strip()]
        # merge small pieces up to chunk_size, then apply overlap
        merged = []
        buf = ""
        for p in raw:
            if len(buf) + len(p) <= self.chunk_size:
                buf += p
            else:
                if buf:
                    merged.append(buf)
                buf = p
        if buf:
            merged.append(buf)

        if self.chunk_overlap <= 0 or len(merged) <= 1:
            return [m.strip() for m in merged if m.strip()]

        out = []
        for i, m in enumerate(merged):
            if i == 0:
                out.append(m)
            else:
                tail = merged[i - 1][-self.chunk_overlap:]
                out.append(tail + m)
        return [m.strip() for m in out if m.strip()]
