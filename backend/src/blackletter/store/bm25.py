from __future__ import annotations

import math
import re
from collections import Counter

from blackletter.models import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25 over clause text. No extra dependency."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._dl: list[int] = []
        self._avgdl = 0.0
        self._n = 0
        self._idf: dict[str, float] = {}

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tf = []
        self._df = Counter()
        self._dl = []
        for chunk in chunks:
            tokens = tokenize(chunk.indexed_text)
            tf = Counter(tokens)
            self._tf.append(tf)
            self._dl.append(len(tokens))
            for term in tf:
                self._df[term] += 1
        self._n = len(chunks)
        self._avgdl = (sum(self._dl) / self._n) if self._n else 0.0
        self._idf = {
            term: math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self._df.items()
        }

    def search(self, query: str, k: int = 40) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        scores = [0.0] * self._n
        q_tf = Counter(q_tokens)
        for term, qf in q_tf.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                dl = self._dl[i]
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1.0))
                scores[i] += idf * (f * (self.k1 + 1) / denom) * qf
        ranked = sorted(
            ((i, s) for i, s in enumerate(scores) if s > 0),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]
