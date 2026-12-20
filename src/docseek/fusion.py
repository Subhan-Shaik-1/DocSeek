"""Reciprocal Rank Fusion (Cormack et al., SIGIR 2009)."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge several ranked id lists: score(d) = sum over lists of 1 / (k + rank(d)).

    RRF only uses ranks, so BM25 scores and cosine similarities (different scales)
    can be combined without any score normalisation.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
