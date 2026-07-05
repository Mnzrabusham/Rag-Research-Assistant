"""
Retrieval layer. Three implementations of the `Retriever` interface;
eval/run_eval.py --compare measures them against the labeled dataset.

  TfidfRetriever      lexical baseline (scikit-learn). No model download,
                      but misses synonyms: "401k" doesn't match "401(k)".
  EmbeddingRetriever  dense retrieval via sentence-transformers, running
                      locally. Handles paraphrase; heavier dependency.
  HybridRetriever     reciprocal rank fusion over both. RRF combines
                      ranks rather than scores, so the two retrievers'
                      different score scales don't need normalizing.

Storage is delegated to a `ChunkStore` (see storage.py). Embeddings are
computed lazily and cached in memory; a vector store would only pay off
once corpora get too large to re-encode.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, List, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk
from .storage import ChunkStore, InMemoryChunkStore


class Retriever(ABC):
    @abstractmethod
    def index(self, doc_id: str, chunks: List[Chunk]) -> None: ...

    @abstractmethod
    def query(self, doc_id: str, question: str, top_k: int) -> List[tuple[Chunk, float]]: ...


class TfidfRetriever(Retriever):
    def __init__(self, store: ChunkStore | None = None):
        self._store = store or InMemoryChunkStore()

    def index(self, doc_id: str, chunks: List[Chunk]) -> None:
        self._store.save(doc_id, chunks)

    def query(self, doc_id: str, question: str, top_k: int = 3) -> List[tuple[Chunk, float]]:
        chunks = self._store.load(doc_id)
        if not chunks:
            return []

        corpus = [c.text for c in chunks] + [question]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus)

        question_vec = matrix[-1]
        chunk_vecs = matrix[:-1]
        scores = cosine_similarity(question_vec, chunk_vecs).flatten()

        ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]


class EmbeddingRetriever(Retriever):
    """Dense retrieval with a local sentence-transformers model.

    The model and torch are imported lazily so TF-IDF-only deployments
    (RAG_RETRIEVER=tfidf) never pay the import cost. Chunk embeddings are
    computed on first query per document and cached until re-index.
    """

    def __init__(self, store: ChunkStore | None = None,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._store = store or InMemoryChunkStore()
        self._model_name = model_name
        self._model = None
        self._cache: Dict[str, tuple] = {}  # doc_id -> (chunks, embedding matrix)

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def index(self, doc_id: str, chunks: List[Chunk]) -> None:
        self._store.save(doc_id, chunks)
        self._cache.pop(doc_id, None)

    def _embeddings_for(self, doc_id: str):
        cached = self._cache.get(doc_id)
        if cached is not None:
            return cached
        chunks = self._store.load(doc_id)
        if not chunks:
            return None
        matrix = self._get_model().encode(
            [c.text for c in chunks], normalize_embeddings=True
        )
        self._cache[doc_id] = (chunks, matrix)
        return self._cache[doc_id]

    def query(self, doc_id: str, question: str, top_k: int = 3) -> List[tuple[Chunk, float]]:
        entry = self._embeddings_for(doc_id)
        if entry is None:
            return []
        chunks, matrix = entry
        question_vec = self._get_model().encode([question], normalize_embeddings=True)[0]
        scores = matrix @ question_vec  # cosine similarity (normalized vectors)

        ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]


def build_retriever(kind: str, store: ChunkStore) -> Retriever:
    """Build the retriever named by config ("tfidf", "embedding", "hybrid")."""
    if kind == "tfidf":
        return TfidfRetriever(store)
    if kind == "embedding":
        return EmbeddingRetriever(store)
    if kind == "hybrid":
        return HybridRetriever([TfidfRetriever(store), EmbeddingRetriever(store)])
    raise ValueError(f"Unknown retriever {kind!r} — expected tfidf, embedding, or hybrid")


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion over multiple retrievers.

    Each candidate chunk scores sum(1 / (k + rank_i)) across the retrievers
    that returned it (rank is 1-based; k=60 is the standard constant from
    the RRF literature). Fusing ranks instead of raw scores sidesteps the
    fact that TF-IDF and embedding similarities live on different scales.
    """

    def __init__(self, retrievers: Sequence[Retriever], k: int = 60):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self._retrievers = list(retrievers)
        self._k = k

    def index(self, doc_id: str, chunks: List[Chunk]) -> None:
        for retriever in self._retrievers:
            retriever.index(doc_id, chunks)

    def query(self, doc_id: str, question: str, top_k: int = 3) -> List[tuple[Chunk, float]]:
        pool = max(top_k * 3, 10)  # wider candidate pool before fusion
        fused: Dict[int, float] = {}
        chunk_by_id: Dict[int, Chunk] = {}

        for retriever in self._retrievers:
            for rank, (chunk, _score) in enumerate(
                retriever.query(doc_id, question, top_k=pool), start=1
            ):
                fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (self._k + rank)
                chunk_by_id[chunk.id] = chunk

        ranked = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
        return [(chunk_by_id[cid], score) for cid, score in ranked[:top_k]]
