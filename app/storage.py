"""
Chunk storage.

Retrieval rebuilds its state from chunk text (TF-IDF is re-fit per query,
embeddings are cached lazily), so chunk text is the only thing that needs
to persist. `ChunkStore` isolates that concern.

`SqliteChunkStore` is the default: atomic writes, incremental updates,
stdlib-only, and no pickle deserialization to worry about in a public
service. `InMemoryChunkStore` keeps unit tests fast.

Connections are opened per operation, which is simple and avoids sqlite's
cross-thread connection restrictions at this scale.
"""
from __future__ import annotations
import sqlite3
from abc import ABC, abstractmethod
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from .chunking import Chunk


class ChunkStore(ABC):
    @abstractmethod
    def save(self, doc_id: str, chunks: List[Chunk]) -> None:
        """Store chunks for a document, replacing any previous version."""

    @abstractmethod
    def load(self, doc_id: str) -> List[Chunk]:
        """Return a document's chunks in id order; empty list if unknown."""

    @abstractmethod
    def list_docs(self) -> List[str]:
        """Return all known doc_ids."""


class InMemoryChunkStore(ChunkStore):
    def __init__(self):
        self._store: Dict[str, List[Chunk]] = {}

    def save(self, doc_id: str, chunks: List[Chunk]) -> None:
        self._store[doc_id] = list(chunks)

    def load(self, doc_id: str) -> List[Chunk]:
        return list(self._store.get(doc_id, []))

    def list_docs(self) -> List[str]:
        return list(self._store)


class SqliteChunkStore(ChunkStore):
    def __init__(self, db_path: Path):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # closing() everywhere: `with connect()` alone manages the
        # transaction, not the connection, and an open handle keeps the
        # file locked on Windows.
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id     TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    doc_id   TEXT NOT NULL REFERENCES documents(doc_id),
                    chunk_id INTEGER NOT NULL,
                    text     TEXT NOT NULL,
                    PRIMARY KEY (doc_id, chunk_id)
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def save(self, doc_id: str, chunks: List[Chunk]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute(
                "INSERT INTO documents (doc_id, created_at) VALUES (?, ?)",
                (doc_id, now),
            )
            conn.executemany(
                "INSERT INTO chunks (doc_id, chunk_id, text) VALUES (?, ?, ?)",
                [(doc_id, c.id, c.text) for c in chunks],
            )

    def load(self, doc_id: str) -> List[Chunk]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT chunk_id, text FROM chunks WHERE doc_id = ? ORDER BY chunk_id",
                (doc_id,),
            ).fetchall()
        return [Chunk(id=chunk_id, text=text) for chunk_id, text in rows]

    def list_docs(self) -> List[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT doc_id FROM documents ORDER BY doc_id").fetchall()
        return [doc_id for (doc_id,) in rows]
