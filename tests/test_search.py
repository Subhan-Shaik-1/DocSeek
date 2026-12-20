import pytest

from docseek.answer import build_prompt, extractive_answer, summarize
from docseek.fusion import reciprocal_rank_fusion
from docseek.search import DocSearch


def test_rrf_prefers_items_ranked_well_in_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert [doc for doc, _ in fused][:2] == [1, 3]
    assert {doc for doc, _ in fused} == {1, 2, 3, 4}


@pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])
def test_each_mode_finds_the_right_document(engine, mode):
    top = engine.search("similarity search over dense vectors", mode=mode, top_k=2)
    assert top[0].chunk.doc_name == "faiss.txt"
    assert [r.rank for r in top] == list(range(1, len(top) + 1))


def test_empty_query_and_bad_mode(engine):
    assert engine.search("   ") == []
    with pytest.raises(ValueError):
        engine.search("faiss", mode="magic")


def test_search_before_build_raises(embedder):
    eng = DocSearch(embedder=embedder)
    eng.add_texts(["hello world"])
    with pytest.raises(RuntimeError):
        eng.search("hello")
    with pytest.raises(ValueError):
        DocSearch(embedder=embedder).build()


def test_save_and_load_roundtrip(engine, embedder, tmp_path):
    engine.save(tmp_path / "idx")
    loaded = DocSearch.load(tmp_path / "idx", embedder)
    q = "reciprocal rank fusion"
    ids = [r.chunk.chunk_id for r in engine.search(q)]
    assert [r.chunk.chunk_id for r in loaded.search(q)] == ids


def test_extractive_answer_cites_sources(engine, embedder):
    results = engine.search("How does Reciprocal Rank Fusion merge lists?", top_k=3)
    ans = extractive_answer("How does Reciprocal Rank Fusion merge lists?", results, embedder)
    assert "[1]" in ans.text and ans.sources
    assert ans.sources[0].startswith("rrf.txt")


def test_prompt_numbers_passages(engine):
    results = engine.search("BM25", top_k=2)
    prompt = build_prompt("What is BM25?", results)
    assert "[1] (bm25.txt, p. 1)" in prompt and "Question: What is BM25?" in prompt


def test_summary_picks_distinct_sentences_in_order(engine, embedder):
    ans = summarize(engine.chunks, embedder, max_sentences=3)
    bullets = [b.strip() for b in ans.text.split("•") if b.strip()]
    assert len(bullets) == 3 and len(set(bullets)) == 3
    assert ans.method == "extractive summary" and ans.sources
