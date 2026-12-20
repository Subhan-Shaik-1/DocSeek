"""Read PDF / TXT / Markdown files into page-level text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


class DocumentError(ValueError):
    """Raised for unreadable, empty or unsupported documents."""


@dataclass(frozen=True)
class Page:
    doc_name: str
    page: int  # 1-based page number (always 1 for plain-text files)
    text: str


def clean_text(text: str) -> str:
    """Normalise whitespace and re-join words hyphenated across line breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")  # Windows / old Mac line endings
    text = text.replace("\u00ad", "")  # soft hyphens
    # icon-font glyphs (e.g. GitHub/LinkedIn icons) and stray control characters
    text = re.sub(r"[\ue000-\uf8ff\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "retrie-\nval" -> "retrieval"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # keep paragraph breaks, drop extra blank lines
    return text.strip()


def load_pdf_bytes(data: bytes, doc_name: str) -> list[Page]:
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # pymupdf raises several exception types
        raise DocumentError(f"{doc_name}: not a readable PDF ({exc})") from exc
    with doc:
        pages = [Page(doc_name, i + 1, clean_text(p.get_text())) for i, p in enumerate(doc)]
    pages = [p for p in pages if p.text]
    if not pages:
        raise DocumentError(
            f"{doc_name}: no extractable text (it may be a scanned PDF that needs OCR)"
        )
    return pages


def load_text_bytes(data: bytes, doc_name: str) -> list[Page]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    text = clean_text(text)
    if not text:
        raise DocumentError(f"{doc_name}: file is empty")
    return [Page(doc_name, 1, text)]


def load_bytes(data: bytes, doc_name: str) -> list[Page]:
    """Load an uploaded file's bytes based on its extension."""
    suffix = Path(doc_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentError(f"{doc_name}: unsupported type (use PDF, TXT or MD)")
    if suffix == ".pdf":
        return load_pdf_bytes(data, doc_name)
    return load_text_bytes(data, doc_name)


def load_file(path: str | Path) -> list[Page]:
    path = Path(path)
    if not path.is_file():
        raise DocumentError(f"{path}: file not found")
    return load_bytes(path.read_bytes(), path.name)
