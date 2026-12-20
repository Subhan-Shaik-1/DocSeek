"""Standard information-retrieval metrics (as used by the BEIR benchmark)."""

from __future__ import annotations

import math

import numpy as np

Qrels = dict[str, dict[str, int]]  # query id -> {doc id: relevance grade}
Run = dict[str, list[str]]  # query id -> ranked doc ids


def precision_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0) / k


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    n_rel = sum(1 for g in relevant.values() if g > 0)
    if n_rel == 0:
        return 0.0
    return sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0) / n_rel


def reciprocal_rank(ranked: list[str], relevant: dict[str, int]) -> float:
    for rank, d in enumerate(ranked, start=1):
        if relevant.get(d, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    dcg = sum(relevant.get(d, 0) / math.log2(r + 1) for r, d in enumerate(ranked[:k], start=1))
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(r + 1) for r, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_run(run: Run, qrels: Qrels, ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """Average every metric over the queries that have relevance judgements."""
    qids = [q for q in qrels if q in run]
    if not qids:
        raise ValueError("run and qrels share no query ids")
    out: dict[str, list[float]] = {}
    for q in qids:
        ranked, rel = run[q], qrels[q]
        out.setdefault("MRR@10", []).append(reciprocal_rank(ranked[:10], rel))
        for k in ks:
            out.setdefault(f"nDCG@{k}", []).append(ndcg_at_k(ranked, rel, k))
            out.setdefault(f"P@{k}", []).append(precision_at_k(ranked, rel, k))
            out.setdefault(f"Recall@{k}", []).append(recall_at_k(ranked, rel, k))
    return {name: float(np.mean(vals)) for name, vals in out.items()}
