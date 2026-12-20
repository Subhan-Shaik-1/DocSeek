import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docseek.config import Settings  # noqa: E402
from docseek.embeddings import HashingEmbedder  # noqa: E402
from docseek.search import DocSearch  # noqa: E402

PASSAGES = {
    "bm25.txt": "BM25 is a keyword ranking function. It rewards rare query terms and "
                "normalises for passage length with the parameters k1 and b.",
    "faiss.txt": "FAISS is a library for fast similarity search over dense vectors. "
                 "It supports exact inner product search with IndexFlatIP.",
    "chunking.txt": "Long documents are split into overlapping chunks of whole sentences "
                    "so that each chunk keeps its page number for citations.",
    "rrf.txt": "Reciprocal Rank Fusion merges ranked lists by summing one over sixty plus "
               "the rank of each passage in every list.",
}


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=256)


@pytest.fixture
def engine(embedder):
    eng = DocSearch(Settings(), embedder)
    for name, text in PASSAGES.items():
        eng.add_bytes(text.encode(), name)
    eng.build()
    return eng
