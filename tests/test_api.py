import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.config import Settings
from app.main import create_app
from app.storage import InMemoryChunkStore

# tfidf keeps endpoint tests fast and torch-free; retriever choice itself
# is covered in test_retrieval.py.
TEST_SETTINGS = Settings(retriever="tfidf")

SAMPLE_DOC = """The remote work stipend is four hundred dollars for a home office.

Core hours for remote employees are ten AM to three PM local time.

Employees relocating internationally must notify HR thirty days in advance."""


@pytest.fixture()
def client(monkeypatch):
    # Fake the model call so endpoint tests run offline and deterministically.
    def fake_generate_answer(question, chunks, model="test-model"):
        return f"Answer citing [{chunks[0].id}]."

    monkeypatch.setattr(main_module, "generate_answer", fake_generate_answer)
    return TestClient(create_app(settings=TEST_SETTINGS, store=InMemoryChunkStore()))


def ingest_sample(client, doc_id="policy"):
    return client.post("/ingest", json={"doc_id": doc_id, "text": SAMPLE_DOC})


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ingest_returns_chunk_count(client):
    resp = ingest_sample(client)
    assert resp.status_code == 200
    body = resp.json()
    assert body["doc_id"] == "policy"
    assert body["chunk_count"] == 3


def test_ingest_empty_text_is_rejected(client):
    resp = client.post("/ingest", json={"doc_id": "empty", "text": "   \n\n  "})
    assert resp.status_code == 400


def test_ask_returns_grounded_answer_with_citations(client):
    ingest_sample(client)
    resp = client.post(
        "/ask",
        json={"doc_id": "policy", "question": "how much is the home office stipend"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is True
    assert body["citations"], "expected retrieved chunks as citations"
    assert "[" in body["answer"]


def test_ask_unknown_doc_is_not_grounded(client):
    resp = client.post("/ask", json={"doc_id": "nope", "question": "anything at all"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is False
    assert body["citations"] == []


def test_ingest_file_txt_upload(client):
    resp = client.post(
        "/ingest/file",
        data={"doc_id": "upload"},
        files={"file": ("notes.txt", SAMPLE_DOC.encode(), "text/plain")},
    )
    assert resp.status_code == 200
    assert resp.json() == {"doc_id": "upload", "chunk_count": 3}


def test_ingest_file_pdf_upload(client):
    from test_extraction import build_minimal_pdf

    resp = client.post(
        "/ingest/file",
        data={"doc_id": "pdfdoc"},
        files={"file": ("doc.pdf", build_minimal_pdf("The stipend is 400 dollars."), "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.json()["chunk_count"] >= 1


def test_ingest_file_unsupported_type_is_415(client):
    resp = client.post(
        "/ingest/file",
        data={"doc_id": "bad"},
        files={"file": ("sheet.xlsx", b"whatever", "application/octet-stream")},
    )
    assert resp.status_code == 415


def test_ingest_file_empty_pdf_is_400(client):
    from test_extraction import build_minimal_pdf

    resp = client.post(
        "/ingest/file",
        data={"doc_id": "scan"},
        files={"file": ("scan.pdf", build_minimal_pdf(""), "application/pdf")},
    )
    assert resp.status_code == 400


def test_ask_without_api_key_returns_503(monkeypatch):
    # Real generate_answer, but no key configured -> operator-facing 503.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = TestClient(
        create_app(settings=TEST_SETTINGS, store=InMemoryChunkStore()),
        raise_server_exceptions=False,
    )
    ingest_sample(client)
    resp = client.post(
        "/ask",
        json={"doc_id": "policy", "question": "how much is the home office stipend"},
    )
    assert resp.status_code == 503
    assert "ANTHROPIC_API_KEY" in resp.json()["detail"]
