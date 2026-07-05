import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.chunking import Chunk
from app.storage import InMemoryChunkStore, SqliteChunkStore


def make_chunks():
    return [
        Chunk(1, "The remote work stipend is four hundred dollars."),
        Chunk(2, "Core hours are ten AM to three PM local time."),
    ]


def test_inmemory_round_trip():
    store = InMemoryChunkStore()
    store.save("doc1", make_chunks())
    assert store.load("doc1") == make_chunks()
    assert store.list_docs() == ["doc1"]


def test_sqlite_round_trip(tmp_path):
    store = SqliteChunkStore(tmp_path / "rag.db")
    store.save("doc1", make_chunks())
    assert store.load("doc1") == make_chunks()
    assert store.list_docs() == ["doc1"]


def test_sqlite_survives_reopen(tmp_path):
    db = tmp_path / "rag.db"
    SqliteChunkStore(db).save("doc1", make_chunks())
    # A brand-new store instance (as after a server restart) sees the data.
    reopened = SqliteChunkStore(db)
    assert reopened.load("doc1") == make_chunks()


def test_sqlite_reingest_replaces_chunks(tmp_path):
    store = SqliteChunkStore(tmp_path / "rag.db")
    store.save("doc1", make_chunks())
    replacement = [Chunk(1, "Entirely new content.")]
    store.save("doc1", replacement)
    assert store.load("doc1") == replacement
    assert store.list_docs() == ["doc1"]


def test_sqlite_unknown_doc_returns_empty(tmp_path):
    store = SqliteChunkStore(tmp_path / "rag.db")
    assert store.load("nope") == []


def test_sqlite_creates_parent_dirs(tmp_path):
    nested = tmp_path / "deep" / "nested" / "rag.db"
    store = SqliteChunkStore(nested)
    store.save("doc1", make_chunks())
    assert nested.exists()
