import pymupdf
import pytest

from docseek.loaders import DocumentError, clean_text, load_bytes, load_file


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


def test_pdf_pages_are_numbered():
    pages = load_bytes(make_pdf(["First page text", "Second page text"]), "x.pdf")
    assert [(p.page, p.text) for p in pages] == [(1, "First page text"), (2, "Second page text")]


def test_blank_pdf_raises():
    with pytest.raises(DocumentError, match="no extractable text"):
        load_bytes(make_pdf([""]), "scan.pdf")


def test_corrupt_pdf_raises():
    with pytest.raises(DocumentError, match="not a readable PDF"):
        load_bytes(b"not a pdf", "bad.pdf")


def test_text_and_unsupported_types(tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("# Notes\nSome text", encoding="utf-8")
    assert load_file(f)[0].text == "# Notes\nSome text"
    with pytest.raises(DocumentError, match="unsupported"):
        load_bytes(b"x", "image.png")
    with pytest.raises(DocumentError, match="empty"):
        load_bytes(b"   ", "empty.txt")


def test_windows_line_endings_are_normalised():
    assert load_bytes(b"Line one\r\nLine two\r\n", "win.txt")[0].text == "Line one\nLine two"


def test_icon_font_glyphs_are_removed():
    assert clean_text("Code \uf09b link \x87 here") == "Code link here"


def test_clean_text_rejoins_hyphenation():
    assert clean_text("retrie-\nval   systems") == "retrieval systems"
