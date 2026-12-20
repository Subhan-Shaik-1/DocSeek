"""Sentence-aware chunking with overlap, keeping page numbers for citations."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .loaders import Page

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_BULLET = re.compile(r"\s*[\u2022\u25cf\u25aa\u25e6\u2023\u2043\u2219]\s*")


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_name: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation and blank lines; single line breaks (PDF line
    wrapping) are treated as spaces."""
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        for item in _BULLET.split(paragraph):  # each bullet point is its own unit
            sentences.extend(s.strip() for s in _SENTENCE_END.split(item) if s.strip())
    return sentences


def _hard_split(sentence: str, size: int) -> list[str]:
    """Break a sentence longer than `size` at word boundaries."""
    words, pieces, current = sentence.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > size and current:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Pack whole sentences into chunks of at most ~`size` characters.

    Consecutive chunks share up to `overlap` characters of trailing sentences, so an
    answer that straddles a boundary is still found in one piece.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    units: list[str] = []
    for sentence in split_sentences(text):
        units.extend(_hard_split(sentence, size) if len(sentence) > size else [sentence])

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and len(" ".join(current + [unit])) > size:
            chunks.append(" ".join(current))
            carry: list[str] = []
            for sent in reversed(current):  # keep trailing sentences as overlap
                if len(" ".join([sent] + carry)) > overlap:
                    break
                carry.insert(0, sent)
            current = carry
            if current and len(" ".join(current + [unit])) > size:
                current = []
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(pages: list[Page], size: int = 800, overlap: int = 150,
                start_id: int = 0) -> list[Chunk]:
    """Chunk every page separately so each chunk maps to exactly one page."""
    chunks: list[Chunk] = []
    next_id = start_id
    for page in pages:
        for text in chunk_text(page.text, size, overlap):
            chunks.append(Chunk(next_id, page.doc_name, page.page, text))
            next_id += 1
    return chunks
