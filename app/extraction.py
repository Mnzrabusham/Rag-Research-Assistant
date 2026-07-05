"""
File-to-text extraction for uploaded documents.

Handles PDFs via pypdf's text layer and plain text/markdown via UTF-8
decode. Scanned or image-only PDFs have no text layer and come back
empty; that is reported as an error instead of silently indexing an
empty document. OCR would slot in behind this same function.
"""
from __future__ import annotations
import io

from pypdf import PdfReader


class UnsupportedFileType(Exception):
    """The uploaded file's extension isn't one we can extract text from."""


class EmptyExtraction(Exception):
    """The file was readable but yielded no text (e.g. a scanned PDF)."""


TEXT_SUFFIXES = {".txt", ".md"}


def extract_text(filename: str, content: bytes) -> str:
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix in TEXT_SUFFIXES:
        text = content.decode("utf-8", errors="replace")
    else:
        raise UnsupportedFileType(
            f"Unsupported file type {suffix or '(none)'} — accepted: .pdf, .txt, .md"
        )

    if not text.strip():
        raise EmptyExtraction(
            "No text could be extracted. If this is a scanned PDF, it has no "
            "text layer — OCR is out of scope for this service."
        )
    return text
