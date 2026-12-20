import pytest

from docseek.chunking import chunk_pages, chunk_text, split_sentences
from docseek.loaders import Page


def test_split_sentences_ignores_pdf_line_wraps():
    text = "This sentence is wrapped\nacross two lines. Second one!\n\nNew paragraph"
    assert split_sentences(text) == [
        "This sentence is wrapped across two lines.", "Second one!", "New paragraph"]


def test_chunks_respect_size_and_keep_whole_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_text(text, size=120, overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    assert all(c.endswith(".") for c in chunks)


def test_overlap_repeats_trailing_sentence():
    text = " ".join(f"Fact {i} is true." for i in range(20))
    chunks = chunk_text(text, size=60, overlap=20)
    first_last_sentence = chunks[0].split(". ")[-1]
    assert chunks[1].startswith(first_last_sentence.rstrip("."))


def test_very_long_sentence_is_hard_split():
    chunks = chunk_text("word " * 500, size=100, overlap=0)
    assert all(len(c) <= 100 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("hello world.", size=size, overlap=overlap)


def test_chunk_pages_keeps_page_numbers_and_ids():
    pages = [Page("a.pdf", 1, "One. Two."), Page("a.pdf", 2, "Three. Four.")]
    chunks = chunk_pages(pages, size=50, overlap=0, start_id=10)
    assert [c.page for c in chunks] == [1, 2]
    assert [c.chunk_id for c in chunks] == [10, 11]


def test_bullets_become_separate_sentences():
    text = "Skills • Python and SQL • Built a FAISS index for search"
    assert split_sentences(text) == ["Skills", "Python and SQL", "Built a FAISS index for search"]
