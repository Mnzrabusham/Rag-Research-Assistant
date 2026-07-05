"""
Retrieval & answer evaluation harness.

Offline by default: measures whether retrieval surfaces the labeled
evidence, with no API key or server required. Metrics:

  hit-rate@k  fraction of questions where >=1 of the top-k retrieved
              chunks contains an evidence substring (k=1 and k=3)
  MRR         mean reciprocal rank of the first evidence-bearing chunk

With --with-api it also calls the real generation layer and measures:

  citation precision  of the [n] ids parsed from the answer, the
                      fraction that point at evidence-bearing chunks
  keyword coverage    fraction of expected answer keywords present
                      (case-insensitive) in the generated answer
  refusal accuracy    for questions marked expect_no_answer, whether
                      the answer declines rather than hallucinating

Exits non-zero if hit-rate@3 drops below 0.8 for the evaluated retriever,
so this doubles as a regression gate in CI.

Usage (from the project root):
    python eval/run_eval.py                       # default retriever (hybrid)
    python eval/run_eval.py --retriever tfidf     # a specific retriever
    python eval/run_eval.py --compare             # all three, one table
    python eval/run_eval.py --with-api            # + answer/citation metrics
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking import chunk_text
from app.retrieval import build_retriever
from app.storage import InMemoryChunkStore

EVAL_DIR = Path(__file__).resolve().parent
DOC_ID = "eval-doc"
TOP_K = 3
HIT_RATE_GATE = 0.8
RETRIEVER_KINDS = ("tfidf", "embedding", "hybrid")

REFUSAL_MARKERS = [
    "does not contain", "doesn't contain", "no information", "not mentioned",
    "not specified", "cannot answer", "can't answer", "don't know", "do not know",
    "not enough information",
]


def evidence_rank(retrieved, evidence: list[str]) -> int | None:
    """1-based rank of the first retrieved chunk containing any evidence substring."""
    for rank, (chunk, _score) in enumerate(retrieved, start=1):
        if any(ev.lower() in chunk.text.lower() for ev in evidence):
            return rank
    return None


def make_retriever(kind: str):
    # In-memory store; eval never touches data/rag.db.
    retriever = build_retriever(kind, InMemoryChunkStore())
    return retriever


def evaluate_retriever(kind: str, chunks, answerable, verbose: bool = True):
    retriever = make_retriever(kind)
    retriever.index(DOC_ID, chunks)

    hits_at_1 = hits_at_3 = 0
    reciprocal_ranks: list[float] = []

    if verbose:
        print(f"{'rank':>4}  question")
        print("-" * 72)
    for item in answerable:
        retrieved = retriever.query(DOC_ID, item["question"], top_k=TOP_K)
        rank = evidence_rank(retrieved, item["evidence"])
        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        if verbose:
            print(f"{str(rank) if rank else 'MISS':>4}  {item['question']}")

    n = len(answerable)
    hit1, hit3, mrr = hits_at_1 / n, hits_at_3 / n, sum(reciprocal_ranks) / n
    if verbose:
        print("-" * 72)
        print(f"hit-rate@1: {hit1:.2f}   hit-rate@3: {hit3:.2f}   MRR: {mrr:.2f}   (n={n})")
    return retriever, hit1, hit3, mrr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", choices=RETRIEVER_KINDS, default="hybrid",
                        help="which retriever to evaluate (default: hybrid)")
    parser.add_argument("--compare", action="store_true",
                        help="evaluate all retrievers and print a comparison table")
    parser.add_argument("--with-api", action="store_true",
                        help="also evaluate generated answers (needs ANTHROPIC_API_KEY)")
    args = parser.parse_args()

    dataset = json.loads((EVAL_DIR / "dataset.json").read_text(encoding="utf-8"))
    doc_text = (EVAL_DIR / "sample_doc.txt").read_text(encoding="utf-8")

    chunks = chunk_text(doc_text)
    print(f"Indexed eval doc: {len(chunks)} chunks\n")

    answerable = [i for i in dataset["items"] if not i.get("expect_no_answer")]
    unanswerable = [i for i in dataset["items"] if i.get("expect_no_answer")]

    if args.compare:
        print(f"{'retriever':<12} {'hit@1':>6} {'hit@3':>6} {'MRR':>6}   (n={len(answerable)})")
        print("-" * 40)
        results = {}
        for kind in RETRIEVER_KINDS:
            _, hit1, hit3, mrr = evaluate_retriever(kind, chunks, answerable, verbose=False)
            results[kind] = hit3
            print(f"{kind:<12} {hit1:>6.2f} {hit3:>6.2f} {mrr:>6.2f}")
        gate_hit3 = results[args.retriever]
    else:
        print(f"retriever: {args.retriever}")
        retriever, _, gate_hit3, _ = evaluate_retriever(args.retriever, chunks, answerable)
        if args.with_api:
            run_api_eval(retriever, answerable, unanswerable)

    if gate_hit3 < HIT_RATE_GATE:
        print(f"\nFAIL: {args.retriever} hit-rate@3 {gate_hit3:.2f} is below the {HIT_RATE_GATE} gate")
        return 1
    return 0


def run_api_eval(retriever, answerable, unanswerable) -> None:
    from app.generation import generate_answer

    print("\n--- API-backed answer eval ---")
    cited_total = cited_correct = 0
    keywords_total = keywords_found = 0

    for item in answerable:
        retrieved = retriever.query(DOC_ID, item["question"], top_k=TOP_K)
        answer = generate_answer(item["question"], [c for c, _ in retrieved])

        evidence_ids = {
            chunk.id for chunk, _ in retrieved
            if any(ev.lower() in chunk.text.lower() for ev in item["evidence"])
        }
        cited_ids = {int(m) for m in re.findall(r"\[(\d+)\]", answer)}
        cited_total += len(cited_ids)
        cited_correct += len(cited_ids & evidence_ids)

        for kw in item.get("answer_keywords", []):
            keywords_total += 1
            if kw.lower() in answer.lower():
                keywords_found += 1

    refusals = 0
    for item in unanswerable:
        retrieved = retriever.query(DOC_ID, item["question"], top_k=TOP_K)
        answer = generate_answer(item["question"], [c for c, _ in retrieved])
        if any(marker in answer.lower() for marker in REFUSAL_MARKERS):
            refusals += 1

    precision = cited_correct / cited_total if cited_total else 0.0
    coverage = keywords_found / keywords_total if keywords_total else 0.0
    print(f"citation precision: {precision:.2f}   ({cited_correct}/{cited_total} citations point at evidence)")
    print(f"keyword coverage:   {coverage:.2f}   ({keywords_found}/{keywords_total} expected keywords present)")
    print(f"refusal accuracy:   {refusals}/{len(unanswerable)} unanswerable questions correctly declined")


if __name__ == "__main__":
    sys.exit(main())
