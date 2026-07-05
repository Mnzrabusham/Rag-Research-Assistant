"""
Runtime configuration, read once from the environment.

Everything an operator might reasonably change between environments —
model, CORS policy, storage location — lives here rather than being
hard-coded at call sites. Defaults are development-friendly; production
values come from env vars (see .env.example).
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Settings:
    model: str = field(default_factory=lambda: os.getenv("RAG_MODEL", "claude-sonnet-5"))
    # Comma-separated list; "*" is fine for local dev, tighten for real deployments.
    allowed_origins: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv("RAG_ALLOWED_ORIGINS", "*").split(",")
            if origin.strip()
        ]
    )
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("RAG_DB_PATH", "data/rag.db"))
    )
    # "hybrid" (default), "embedding", or "tfidf". tfidf is the lightweight
    # fallback that never loads torch; hybrid is the measured best (see eval/).
    retriever: str = field(
        default_factory=lambda: os.getenv("RAG_RETRIEVER", "hybrid").lower()
    )
