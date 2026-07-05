# RAG Document Q&A

![CI](https://github.com/Mnzrabusham/rag-research-assistant/actions/workflows/ci.yml/badge.svg)

FastAPI service for question answering over uploaded documents. Answers
are generated only from retrieved chunks and include inline citations
back to them, so every claim can be checked against the source text.

## Architecture

```
Document (pasted text, .pdf, .txt, .md)
      │
      ▼
 extraction.py   — file-to-text (pypdf for PDFs)
      │
      ▼
 chunking.py     — paragraph-aware splitter with overlap for long paragraphs
      │
      ▼
 storage.py      — SQLite chunk store; indexed documents survive restarts
      │
      ▼
 retrieval.py    — TF-IDF, dense embeddings, or hybrid RRF fusion,
      │             selected by config (see Retrieval)
      ▼
 generation.py   — Claude call, constrained to the retrieved context,
      │             with inline citations required
      ▼
   Answer + citations, returned via FastAPI (main.py)

 eval/           — labeled question set + metrics script (see Evaluation)
```

## Retrieval

Three implementations of the same `Retriever` interface, selected with
`RAG_RETRIEVER`:

- `tfidf` — scikit-learn TF-IDF + cosine similarity. No model download,
  never imports torch.
- `embedding` — sentence-transformers `all-MiniLM-L6-v2`, running
  locally. First use downloads the model (~80 MB, cached).
- `hybrid` (default) — reciprocal rank fusion of the other two.

Results on the labeled eval set, 15 answerable questions
(`python eval/run_eval.py --compare`):

| retriever   | hit-rate@1 | hit-rate@3 | MRR  |
|-------------|-----------:|-----------:|-----:|
| `tfidf`     | 0.80       | 0.87       | 0.83 |
| `embedding` | 1.00       | 1.00       | 1.00 |
| `hybrid`    | 0.93       | 1.00       | 0.97 |

TF-IDF misses questions whose wording doesn't share tokens with the
document: asking about a "401k" when the text says "401(k)", or "annual
leave" when it says "vacation". The embedding retriever handles those.
RRF fuses ranks instead of raw scores, which avoids having to normalize
between the two retrievers' incompatible score scales.

On this small corpus the embedding retriever alone slightly beats hybrid
at rank 1. Hybrid stays the default because lexical matching still wins
on exact identifiers (part numbers, error codes, names), and the eval
makes the choice cheap to revisit per corpus.

Chunk embeddings are computed on first query per document and cached in
memory. There is no vector store; at this corpus size re-encoding is
cheaper than operating one. Chunk text lives in SQLite (`data/rag.db`),
which is the only state that needs to persist — TF-IDF is re-fit per
query and embeddings are rebuilt from text.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # fill in ANTHROPIC_API_KEY
uvicorn app.main:app --reload
```

The browser demo only talks to this backend; the API key is read
server-side from the environment. Config is env-driven (see
`.env.example`): `RAG_MODEL`, `RAG_ALLOWED_ORIGINS`, `RAG_DB_PATH`,
`RAG_RETRIEVER`.

The demo UI is served at `http://localhost:8000/` and the OpenAPI docs
at `http://localhost:8000/docs`.

### Docker

```bash
docker build -t rag-doc-assistant .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=your_key_here \
  -v rag_data:/srv/data rag-doc-assistant
```

The image installs CPU-only torch and downloads the embedding model at
build time, so containers start without network access to the Hub.

## Tests

```bash
pytest tests/
```

The suite runs offline: endpoint tests fake the Claude call, and the PDF
fixture is generated in code instead of being committed as a binary. A
missing API key surfaces as HTTP 503 rather than a traceback.

## Evaluation

```bash
python eval/run_eval.py              # retrieval metrics, default retriever
python eval/run_eval.py --compare    # all three retrievers
python eval/run_eval.py --with-api   # answer/citation metrics (needs API key)
```

The dataset (`eval/dataset.json`) marks evidence by substring rather
than chunk id, so it survives changes to chunking parameters. Two
questions have no answer in the document, to check that the model
declines instead of guessing. The script exits non-zero if hit-rate@3
falls below 0.8, which is what CI runs.

## API

**`POST /ingest`**
```json
{"doc_id": "doc1", "text": "..."}
```

**`POST /ingest/file`** — multipart form: `doc_id` + `file` (`.pdf`,
`.txt`, `.md`). Scanned PDFs with no text layer return 400; unsupported
types return 415.

**`POST /ask`**
```json
{"doc_id": "doc1", "question": "...", "top_k": 3}
```
Returns the answer, the retrieved chunks with scores, and a `grounded`
flag that is `false` when retrieval found nothing relevant.

## Limitations

- No vector store; embeddings are recomputed per process
- No reranking stage
- No OCR — scanned PDFs are rejected with a clear error
- No auth, rate limiting, or per-tenant isolation
- No DOCX or layout-aware parsing (tables, columns)
