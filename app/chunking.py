"""
Chunking strategy.

Splits on paragraph boundaries first, then splits any paragraph that is
too long for a single chunk using a sliding window with overlap, so a
fact near a split point still appears whole in at least one chunk.

Dependency-free by design. A structure-aware splitter (e.g. LangChain's
RecursiveCharacterTextSplitter or a layout-aware PDF parser) can replace
this without changes to the rest of the pipeline.
"""
from dataclasses import dataclass
from typing import List
import re


@dataclass
class Chunk:
    id: int
    text: str


def _split_long_paragraph(paragraph: str, max_chars: int, overlap: int) -> List[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    chunks = []
    start = 0
    while start < len(paragraph):
        end = start + max_chars
        chunks.append(paragraph[start:end])
        if end >= len(paragraph):
            break
        start = end - overlap
    return chunks


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> List[Chunk]:
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    raw_chunks: List[str] = []
    for paragraph in paragraphs:
        raw_chunks.extend(_split_long_paragraph(paragraph, max_chars, overlap))

    return [Chunk(id=i + 1, text=t) for i, t in enumerate(raw_chunks)]
