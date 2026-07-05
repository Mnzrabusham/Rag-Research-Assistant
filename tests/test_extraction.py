import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from app.extraction import EmptyExtraction, UnsupportedFileType, extract_text


def build_minimal_pdf(text: str) -> bytes:
    """Assemble a tiny single-page PDF with a real xref table, so tests
    don't need a committed binary fixture or a PDF-writing dependency."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode()
        + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(out)


def test_txt_extraction():
    assert extract_text("notes.txt", b"hello world") == "hello world"


def test_md_extraction():
    assert extract_text("README.md", "# Title\n\nBody".encode()) == "# Title\n\nBody"


def test_txt_bad_utf8_is_replaced_not_fatal():
    text = extract_text("notes.txt", b"caf\xff")
    assert text.startswith("caf")


def test_pdf_extraction():
    pdf = build_minimal_pdf("Hello RAG")
    assert "Hello RAG" in extract_text("doc.pdf", pdf)


def test_extension_is_case_insensitive():
    pdf = build_minimal_pdf("Upper case")
    assert "Upper case" in extract_text("DOC.PDF", pdf)


def test_unsupported_extension_raises():
    with pytest.raises(UnsupportedFileType):
        extract_text("sheet.xlsx", b"whatever")


def test_no_extension_raises():
    with pytest.raises(UnsupportedFileType):
        extract_text("noext", b"whatever")


def test_empty_pdf_raises_empty_extraction():
    pdf = build_minimal_pdf("")  # valid PDF, no text content
    with pytest.raises(EmptyExtraction):
        extract_text("scan.pdf", pdf)


def test_whitespace_only_txt_raises():
    with pytest.raises(EmptyExtraction):
        extract_text("blank.txt", b"   \n\n  ")
