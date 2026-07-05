"""
Generation layer — turns retrieved chunks + a question into a grounded,
cited answer using the Anthropic API.

The system prompt constrains the model to the provided context, requires
inline citations, and tells it to say so when the context doesn't contain
the answer, which keeps it from filling gaps with outside knowledge.

Failures are raised as typed exceptions so the API layer can map them to
HTTP statuses (missing key -> 503, upstream errors -> 502).
"""
from __future__ import annotations
import logging
import os
from typing import List

import anthropic

from .chunking import Chunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a grounded document Q&A assistant.

Rules:
- Answer using ONLY the numbered context chunks provided below.
- Cite every factual claim inline with the matching bracketed number, e.g. [2].
- If the context does not contain enough information to answer, say so
  plainly. Do not guess or use outside knowledge.
- Be concise. Prefer direct answers over restating the question.
"""


class GenerationError(Exception):
    """Base class for generation-layer failures."""


class GenerationConfigError(GenerationError):
    """The service is misconfigured (e.g. no API key) — an operator problem."""


class GenerationUpstreamError(GenerationError):
    """The Anthropic API call failed — a transient/upstream problem."""


def build_context_block(chunks: List[Chunk]) -> str:
    return "\n\n".join(f"[{c.id}] {c.text}" for c in chunks)


def _get_client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise GenerationConfigError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env or set it "
            "in the server's environment."
        )
    return anthropic.Anthropic(api_key=api_key)


def generate_answer(question: str, chunks: List[Chunk], model: str = "claude-sonnet-5") -> str:
    if not chunks:
        return "I couldn't find anything relevant to that question in this document."

    client = _get_client()
    context = build_context_block(chunks)

    try:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            }],
        )
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
        logger.error("Anthropic API call failed: %s", exc)
        raise GenerationUpstreamError(f"Upstream model call failed: {exc}") from exc

    return "".join(block.text for block in response.content if block.type == "text")
