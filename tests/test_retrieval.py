import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from app.chunking import Chunk
from app.retrieval import EmbeddingRetriever, HybridRetriever, Retriever, TfidfRetriever


def make_chunks():
    return [
        Chunk(1, "The remote work stipend is four hundred dollars for a home office."),
        Chunk(2, "Core hours for remote employees are ten AM to three PM local time."),
        Chunk(3, "Employees relocating internationally must notify HR thirty days in advance."),
    ]


def test_query_returns_most_relevant_chunk_first():
    r = TfidfRetriever()
    r.index("doc1", make_chunks())
    results = r.query("doc1", "how much is the home office stipend", top_k=3)
    assert results, "expected at least one result"
    assert results[0][0].id == 1


def test_unrelated_query_can_return_empty():
    r = TfidfRetriever()
    r.index("doc1", make_chunks())
    results = r.query("doc1", "zzz unrelated nonsense query", top_k=3)
    # scores should be low/zero for a query with no vocabulary overlap
    assert all(score < 0.3 for _, score in results) or not results


def test_unknown_doc_id_returns_empty():
    r = TfidfRetriever()
    assert r.query("nonexistent", "anything", top_k=3) == []


class StubRetriever(Retriever):
    """Returns a fixed ranking — lets RRF fusion be tested without models."""

    def __init__(self, ranking):
        self.ranking = ranking

    def index(self, doc_id, chunks):
        pass

    def query(self, doc_id, question, top_k=3):
        return self.ranking[:top_k]


def test_hybrid_rrf_prefers_chunk_returned_by_both():
    a, b, c = make_chunks()
    # b appears in both rankings; a and c in only one each.
    lexical = StubRetriever([(a, 0.9), (b, 0.5)])
    dense = StubRetriever([(b, 0.8), (c, 0.7)])
    fused = HybridRetriever([lexical, dense]).query("doc1", "q", top_k=3)

    # RRF with k=60: b scores 1/61 + 1/62; a and c score 1/61 and 1/62.
    assert fused[0][0].id == b.id
    assert {chunk.id for chunk, _ in fused} == {a.id, b.id, c.id}


def test_hybrid_rrf_scores_match_formula():
    a, b, _ = make_chunks()
    only_a = StubRetriever([(a, 1.0)])
    a_then_b = StubRetriever([(a, 1.0), (b, 0.5)])
    fused = HybridRetriever([only_a, a_then_b], k=60).query("doc1", "q", top_k=2)

    scores = {chunk.id: score for chunk, score in fused}
    assert scores[a.id] == pytest.approx(1 / 61 + 1 / 61)
    assert scores[b.id] == pytest.approx(1 / 62)


def test_hybrid_index_fans_out_to_all_retrievers():
    r1, r2 = TfidfRetriever(), TfidfRetriever()
    hybrid = HybridRetriever([r1, r2])
    hybrid.index("doc1", make_chunks())
    assert r1.query("doc1", "stipend", top_k=1)
    assert r2.query("doc1", "stipend", top_k=1)


def test_embedding_retriever_handles_paraphrase_tfidf_misses():
    # "annual leave" shares no vocabulary with the vacation chunk — TF-IDF
    # misses it; the dense retriever should not.
    chunks = [
        Chunk(1, "Employees accrue 20 days of paid vacation per year."),
        Chunk(2, "The company matches retirement contributions up to 4 percent."),
        Chunk(3, "Company laptops are refreshed every 36 months."),
    ]
    query = "how much annual leave do workers get"

    tfidf_top = TfidfRetriever()
    tfidf_top.index("doc1", chunks)
    tfidf_results = tfidf_top.query("doc1", query, top_k=1)
    assert not tfidf_results or tfidf_results[0][0].id != 1

    dense = EmbeddingRetriever()
    dense.index("doc1", chunks)
    results = dense.query("doc1", query, top_k=1)
    assert results and results[0][0].id == 1


if __name__ == "__main__":
    test_query_returns_most_relevant_chunk_first()
    test_unrelated_query_can_return_empty()
    test_unknown_doc_id_returns_empty()
    print("All retrieval tests passed.")
