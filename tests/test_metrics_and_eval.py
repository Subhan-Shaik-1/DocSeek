import json
import math

import pytest

from docseek.evaluate import load_beir, run_benchmark, update_readme, write_report
from docseek.metrics import evaluate_run, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

REL = {"d1": 1, "d3": 1}


def test_basic_metrics():
    ranked = ["d2", "d1", "d4", "d3"]
    assert precision_at_k(ranked, REL, 2) == 0.5
    assert recall_at_k(ranked, REL, 2) == 0.5
    assert recall_at_k(ranked, REL, 4) == 1.0
    assert reciprocal_rank(ranked, REL) == 0.5


def test_ndcg_perfect_and_known_value():
    assert ndcg_at_k(["d1", "d3", "x"], REL, 3) == pytest.approx(1.0)
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["d2", "d1", "d4", "d3"], REL, 4) == pytest.approx(expected)


def test_evaluate_run_averages_queries():
    scores = evaluate_run({"q1": ["d1"], "q2": ["x"]}, {"q1": {"d1": 1}, "q2": {"d9": 1}})
    assert scores["MRR@10"] == 0.5 and scores["P@1"] == 0.5


def write_tiny_beir(folder):
    (folder / "qrels").mkdir(parents=True)
    docs = {"a": ("FAISS", "vector similarity search library"),
            "b": ("BM25", "keyword ranking function with term frequency"),
            "c": ("Chunking", "split long documents into overlapping passages")}
    with open(folder / "corpus.jsonl", "w") as f:
        for i, (t, x) in docs.items():
            f.write(json.dumps({"_id": i, "title": t, "text": x}) + "\n")
    with open(folder / "queries.jsonl", "w") as f:
        f.write(json.dumps({"_id": "1", "text": "vector similarity search"}) + "\n")
        f.write(json.dumps({"_id": "2", "text": "keyword ranking function"}) + "\n")
        f.write(json.dumps({"_id": "3", "text": "unjudged query"}) + "\n")
    (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n1\ta\t1\n2\tb\t1\n")


def test_benchmark_end_to_end(tmp_path, embedder):
    write_tiny_beir(tmp_path / "tiny")
    corpus, queries, qrels = load_beir(tmp_path / "tiny")
    assert len(corpus) == 3 and set(queries) == {"1", "2"}
    results = run_benchmark(corpus, queries, qrels, embedder)
    assert set(results) == {"hybrid", "semantic", "keyword"}
    assert results["keyword"]["nDCG@10"] == pytest.approx(1.0)
    write_report(results, "tiny", 3, 2, embedder.name, tmp_path / "out")
    assert (tmp_path / "out" / "tiny_results.md").read_text().startswith("# Retrieval results")


def test_update_readme_replaces_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("Intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\nOutro\n")
    res = {m: {"nDCG@10": v, "Recall@10": v, "MRR@10": v, "ms_per_query": 3.0}
           for m, v in [("hybrid", 0.7), ("semantic", 0.6), ("keyword", 0.5)]}
    assert update_readme(res, "scifact", 5183, 300, "org/model", readme)
    text = readme.read_text()
    assert "old" not in text and "| **hybrid** | 0.700" in text and text.endswith("Outro\n")
