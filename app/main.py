"""
API layer.

`create_app()` is a factory so tests can build isolated instances (fresh
settings, temp-dir storage) without touching module globals or env vars.
The module-level `app` at the bottom keeps `uvicorn app.main:app` working.
"""
from __future__ import annotations
import logging

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .chunking import chunk_text
from .config import Settings
from .extraction import EmptyExtraction, UnsupportedFileType, extract_text
from .generation import GenerationConfigError, GenerationUpstreamError, generate_answer
from .retrieval import build_retriever
from .schemas import IngestRequest, IngestResponse, AskRequest, AskResponse, RetrievedChunk
from .storage import ChunkStore, SqliteChunkStore

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, store: ChunkStore | None = None) -> FastAPI:
    settings = settings or Settings()
    store = store or SqliteChunkStore(settings.db_path)

    app = FastAPI(
        title="RAG Document Q&A API",
        description="Grounded, cited question-answering over user-supplied documents.",
        version="0.2.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = settings
    app.state.retriever = build_retriever(settings.retriever, store)

    @app.exception_handler(GenerationConfigError)
    async def config_error_handler(request: Request, exc: GenerationConfigError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(GenerationUpstreamError)
    async def upstream_error_handler(request: Request, exc: GenerationUpstreamError):
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest, request: Request):
        chunks = chunk_text(req.text)
        if not chunks:
            raise HTTPException(400, "Document produced no chunks — is it empty?")
        request.app.state.retriever.index(req.doc_id, chunks)
        logger.info("Indexed doc %r (%d chunks)", req.doc_id, len(chunks))
        return IngestResponse(doc_id=req.doc_id, chunk_count=len(chunks))

    @app.post("/ingest/file", response_model=IngestResponse)
    async def ingest_file(
        request: Request,
        doc_id: str = Form(...),
        file: UploadFile = File(...),
    ):
        content = await file.read()
        try:
            text = extract_text(file.filename or "", content)
        except UnsupportedFileType as exc:
            raise HTTPException(415, str(exc))
        except EmptyExtraction as exc:
            raise HTTPException(400, str(exc))

        chunks = chunk_text(text)
        if not chunks:
            raise HTTPException(400, "Document produced no chunks — is it empty?")
        request.app.state.retriever.index(doc_id, chunks)
        logger.info("Indexed file %r as doc %r (%d chunks)", file.filename, doc_id, len(chunks))
        return IngestResponse(doc_id=doc_id, chunk_count=len(chunks))

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request):
        results = request.app.state.retriever.query(req.doc_id, req.question, top_k=req.top_k)
        if not results:
            return AskResponse(
                answer="I couldn't find anything relevant to that question in this document.",
                citations=[],
                grounded=False,
            )

        chunks = [chunk for chunk, _ in results]
        answer = generate_answer(req.question, chunks, model=settings.model)

        citations = [
            RetrievedChunk(chunk_id=chunk.id, text=chunk.text, score=score)
            for chunk, score in results
        ]
        return AskResponse(answer=answer, citations=citations, grounded=True)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    # Serve the reference UI at / so the demo is one command:
    # uvicorn app.main:app — API and frontend on the same origin.
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

    return app


app = create_app()
