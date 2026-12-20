"""DocSearch: the main entry point that ties loading, chunking and the indexes together."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .chunking import Chunk, chunk_pages
from .config import Settings
from .embeddings import Embedder, SentenceTransformerEmbedder
from .fusion import reciprocal_rank_fusion
from .keyword_index import KeywordIndex
from .loaders import Page, load_bytes, load_file
from .vector_index import VectorIndex

Mode = Literal["hybrid", "semantic", "keyword"]
MODES: tuple[Mode, ...] = ("hybrid", "semantic", "keyword")


@dataclass
class SearchResult:
    rank: int
    score: float
    chunk: Chunk

    @property
    def citation(self) -> str:
        return f"{self.chunk.doc_name}, p. {self.chunk.page}"


class DocSearch:
    """Index documents once, then query them in keyword, semantic or hybrid mode.

    >>> engine = DocSearch()
    >>> engine.add_file("paper.pdf")
    >>> engine.build()
    >>> engine.search("what dataset was used?", mode="hybrid")
    """

    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None):
        self.settings = settings or Settings()
        self._embedder = embedder
        self.chunks: list[Chunk] = []
        self._vector: VectorIndex | None = None
        self._keyword: KeywordIndex | None = None

    # ------------------------------------------------------------------ ingest
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:  # load the model only when first needed
            self._embedder = SentenceTransformerEmbedder(
                self.settings.embedding_model, self.settings.batch_size)
        return self._embedder

    def add_pages(self, pages: list[Page]) -> int:
        new = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap,
                          start_id=len(self.chunks))
        self.chunks.extend(new)
        self._vector = self._keyword = None  # indexes are stale until build()
        return len(new)

    def add_file(self, path: str | Path) -> int:
        return self.add_pages(load_file(path))

    def add_bytes(self, data: bytes, doc_name: str) -> int:
        return self.add_pages(load_bytes(data, doc_name))

    def add_texts(self, texts: list[str], names: list[str] | None = None) -> int:
        """Add already-clean passages, one chunk each (used for benchmarks)."""
        names = names or [f"doc-{i}" for i in range(len(texts))]
        start = len(self.chunks)
        pairs = enumerate(zip(names, texts, strict=True))
        self.chunks.extend(Chunk(start + i, n, 1, t) for i, (n, t) in pairs)
        self._vector = self._keyword = None
        return len(texts)

    def build(self) -> None:
        if not self.chunks:
            raise ValueError("no documents added - call add_file()/add_bytes() first")
        texts = [c.text for c in self.chunks]
        vectors = self.embedder.encode(texts)
        self._vector = VectorIndex(vectors.shape[1])
        self._vector.add(vectors)
        self._keyword = KeywordIndex(texts)

    @property
    def is_built(self) -> bool:
        return self._vector is not None and self._keyword is not None

    # ------------------------------------------------------------------ search
    def _ranked_ids(self, query: str, mode: Mode, depth: int) -> list[tuple[int, float]]:
        assert self._vector is not None and self._keyword is not None
        if mode == "keyword":
            return self._keyword.search(query, depth)
        semantic = self._vector.search(self.embedder.encode([query])[0], depth)
        if mode == "semantic":
            return semantic
        keyword = self._keyword.search(query, depth)
        return reciprocal_rank_fusion(
            [[i for i, _ in semantic], [i for i, _ in keyword]], k=self.settings.rrf_k)

    def search(self, query: str, mode: Mode = "hybrid",
               top_k: int | None = None) -> list[SearchResult]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.is_built:
            raise RuntimeError("index not built - call build() first")
        query = query.strip()
        if not query:
            return []
        top_k = top_k or self.settings.top_k
        depth = max(top_k * 4, 50)  # look deeper before fusing
        ranked = self._ranked_ids(query, mode, depth)[:top_k]
        return [SearchResult(r + 1, s, self.chunks[i]) for r, (i, s) in enumerate(ranked)]

    # ------------------------------------------------------------------ persistence
    def save(self, folder: str | Path) -> None:
        if not self.is_built:
            raise RuntimeError("build() before save()")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._vector.save(folder / "vectors.faiss")
        (folder / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False), encoding="utf-8")
        (folder / "meta.json").write_text(json.dumps({
            "embedding_model": self.embedder.name,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
        }, indent=2))

    @classmethod
    def load(cls, folder: str | Path, embedder: Embedder | None = None,
             settings: Settings | None = None) -> DocSearch:
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        settings = settings or Settings()
        settings.embedding_model = meta["embedding_model"]
        engine = cls(settings, embedder)
        engine.chunks = [Chunk(**c) for c in
                         json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
        engine._vector = VectorIndex.load(folder / "vectors.faiss")
        engine._keyword = KeywordIndex([c.text for c in engine.chunks])
        return engine
