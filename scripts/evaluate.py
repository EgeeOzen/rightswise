"""Evaluate retrieval methods and the answering threshold on the DEV question set.

    python scripts/evaluate.py
    python scripts/evaluate.py --methods bm25            (no model download needed)
    python scripts/evaluate.py --today 2026-12-18        (fix "today" for date-aware answers)

The numbers are optimistic: the threshold is chosen on this same set. Use a separate test set
(not tuned on) for an honest estimate.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from rightswise.answering import DEFAULT_THRESHOLD, Answerer
from rightswise.chunking import build_chunks
from rightswise.evaluation import answer_metrics, check_items, load_items, retrieval_metrics
from rightswise.retrieval import BM25Retriever, DenseRetriever, FastEmbedder, HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8)
HEADER = (f"{'thr':>5} {'correct':>8} {'wrongly refused':>16} {'wrongly answered':>17} "
          f"{'refused OOS':>12} {'answered OOS':>13}")


def row(label: str, a: dict) -> str:
    return (f"{label:>5} {a['answer_correct']:8.2f} {a['wrongly_abstained']:16.2f} "
            f"{a['wrongly_answered']:17.2f} {a['abstained_when_out_of_scope']:12.2f} "
            f"{a['answered_when_out_of_scope']:13.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid"])
    parser.add_argument("--qa", default=str(ROOT / "eval" / "qa_set.jsonl"))
    parser.add_argument("--today", default=None, help="YYYY-MM-DD, default: the real date")
    args = parser.parse_args()
    today = date.fromisoformat(args.today) if args.today else None

    chunks = build_chunks(ROOT / "data" / "docs")
    items = load_items(args.qa)
    problems = check_items(items, chunks)
    if problems:
        raise SystemExit("Question set problems:\n" + "\n".join(problems))
    n_in = sum(i.in_scope for i in items)
    print(f"{len(items)} questions: {n_in} in scope, {len(items) - n_in} out of scope\n")

    retrievers = {}
    bm25 = BM25Retriever(chunks)
    retrievers["bm25"] = bm25
    if {"dense", "hybrid"} & set(args.methods):
        dense = DenseRetriever(chunks, FastEmbedder())
        retrievers["dense"] = dense
        retrievers["hybrid"] = HybridRetriever([bm25, dense])

    print(f"{'method':8} {'routing':8} {'hit@1':>6} {'hit@4':>6} {'MRR':>6}")
    for name in args.methods:
        for route in (False, True):
            m = retrieval_metrics(retrievers[name], items, route=route)
            print(f"{name:8} {'topics' if route else 'none':8} {m['hit@1']:6.2f} {m['hit@4']:6.2f} {m['mrr']:6.2f}"
                  f"   misses: {m['misses']}")

    for name in args.methods:
        print(f"\nAnswering with {name} retrieval, by score threshold (default {DEFAULT_THRESHOLD})")
        print(HEADER)
        for thr in THRESHOLDS:
            print(row(f"{thr:.2f}", answer_metrics(Answerer(retrievers[name], chunks, min_score=thr, today=today), items)))
        a = answer_metrics(Answerer(retrievers[name], chunks, today=today), items)
        print(f"  at the default: wrongly refused {a['wrong_abstain_ids']}")
        print(f"                  wrongly answered {a['wrong_answer_ids']}")
        print(f"                  answered out of scope {a['answered_out_of_scope_ids']}")
        for kind, (share, n) in a["by_kind"].items():
            print(f"                  kind {kind}: {share:.2f} correct of {n}")


if __name__ == "__main__":
    main()
