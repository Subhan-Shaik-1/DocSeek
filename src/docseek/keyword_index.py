"""BM25 keyword search - strong on exact terms, names, codes and numbers."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was "
    "were will with what which who how why when where do does did can".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class KeywordIndex:
    def __init__(self, texts: list[str]):
        self._size = len(texts)
        tokenized = [tokenize(t) or ["<empty>"] for t in texts]
        self._bm25 = BM25Okapi(tokenized) if texts else None

    def __len__(self) -> int:
        return self._size

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if self._bm25 is None or not tokens or top_k <= 0:
            return []
        scores = self._bm25.get_scores(tokens)
        order = scores.argsort()[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
