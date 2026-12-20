"""Generate sample_docs/retrieval_primer.pdf - a short original primer used for the demo."""

from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parent.parent / "sample_docs" / "retrieval_primer.pdf"

SECTIONS = [
    ("A Short Primer on Search and Retrieval", ""),
    ("1. Why search is hard", (
        "People rarely describe what they need with the exact words used in a document. "
        "A student may ask how to stop a model from memorising the training data, while the "
        "textbook calls the same idea regularisation. Search systems therefore have to bridge "
        "the gap between the vocabulary of the question and the vocabulary of the text. "
        "The two main families of methods attack this problem from opposite directions.")),
    ("2. Keyword search with BM25", (
        "BM25 is a ranking function from the 1990s that is still the default in many search "
        "engines. It scores a passage higher when it contains the query terms often, when those "
        "terms are rare across the whole collection, and it dampens the effect of very long "
        "passages. The parameter k1, usually around 1.2 to 2.0, controls how quickly repeated "
        "terms stop adding score, and the parameter b, usually 0.75, controls length "
        "normalisation. BM25 is fast, needs no training and is excellent for exact matches such "
        "as product codes, names, error messages and numbers. Its weakness is that it cannot "
        "match synonyms: a query about cars will not find a passage that only says automobiles.")),
    ("3. Semantic search with embeddings", (
        "Semantic search converts every passage and every query into a dense vector called an "
        "embedding, produced by a neural network such as a sentence transformer. Passages with "
        "similar meaning end up close together, so the system can match paraphrases and "
        "synonyms. Closeness is usually measured with cosine similarity. Once vectors are "
        "normalised to unit length, cosine similarity equals the inner product, which lets a "
        "library such as FAISS search millions of vectors quickly. The weakness of embeddings "
        "is the mirror image of BM25: they can miss rare exact terms, identifiers and numbers "
        "that the model never learned to represent precisely.")),
    ("4. Hybrid search and Reciprocal Rank Fusion", (
        "Hybrid search runs both methods and merges their ranked lists. The scores are on "
        "different scales, so instead of adding them directly a common trick is Reciprocal "
        "Rank Fusion, introduced by Cormack, Clarke and Buettcher in 2009. Each passage gets "
        "the sum of one divided by sixty plus its rank in every list. A passage that appears "
        "near the top of both lists wins, and no score normalisation or tuning is needed. "
        "On many benchmarks hybrid search is more robust than either method alone.")),
    ("5. Chunking long documents", (
        "Embedding models accept a limited amount of text, and an answer is usually contained "
        "in a few sentences, so long documents are split into chunks before indexing. Chunks "
        "that are too small lose context; chunks that are too large dilute the meaning and "
        "waste the reader's time. A practical default is a few hundred to a thousand "
        "characters per chunk, built from whole sentences, with a small overlap between "
        "neighbouring chunks so that an answer that crosses a boundary is still found. "
        "Keeping the page number with every chunk allows the system to cite its sources.")),
    ("6. Retrieval-augmented generation", (
        "Retrieval-augmented generation, often shortened to RAG, places the retrieved passages "
        "into the prompt of a large language model and asks it to answer only from that "
        "context, citing the passages it used. Good retrieval matters more than the choice of "
        "language model: if the right passage is not retrieved, the model cannot answer "
        "correctly and may invent an answer instead. This is why retrieval quality should be "
        "measured separately before adding generation.")),
    ("7. Measuring retrieval quality", (
        "Retrieval is evaluated with a set of test questions whose relevant passages are known. "
        "Precision at k is the share of the top k results that are relevant. Recall at k is "
        "the share of all relevant passages that appear in the top k. Mean Reciprocal Rank "
        "rewards putting the first relevant result near the top. Normalised Discounted "
        "Cumulative Gain, or nDCG, rewards relevant results more when they appear higher and "
        "is the main metric of the BEIR benchmark, a collection of public retrieval datasets "
        "such as SciFact, which pairs scientific claims with the paper abstracts that support "
        "or refute them.")),
]


def main():
    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    for title, body in SECTIONS:
        size = 18 if not body else 13
        needed = 30 + (len(body) // 85 + 2) * 15
        if y + needed > 790:
            page, y = doc.new_page(), 60
        page.insert_text((60, y), title, fontsize=size, fontname="helv")
        y += 26
        if body:
            rect = pymupdf.Rect(60, y, 535, 800)
            spare = page.insert_textbox(rect, body, fontsize=10.5, fontname="helv", lineheight=1.35)
            y = 800 - spare + 14
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT} ({doc.page_count} pages)")


if __name__ == "__main__":
    main()
