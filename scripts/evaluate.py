"""Evaluate retrieval methods and the answering threshold.

    python scripts/evaluate.py
    python scripts/evaluate.py --methods bm25            (no model download needed)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rightswise.answering import Answerer
from rightswise.chunking import build_chunks
from rightswise.evaluation import answer_metrics, check_items, load_items, retrieval_metrics
from rightswise.retrieval import BM25Retriever, DenseRetriever, FastEmbedder, HybridRetriever

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid"])
    parser.add_argument("--qa", default=str(ROOT / "eval" / "qa_set.jsonl"))
    args = parser.parse_args()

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

    print(f"{'method':8} {'hit@1':>6} {'hit@4':>6} {'MRR':>6}")
    for name in args.methods:
        m = retrieval_metrics(retrievers[name], items)
        print(f"{name:8} {m['hit@1']:6.2f} {m['hit@4']:6.2f} {m['mrr']:6.2f}   misses: {m['misses']}")

    for name in args.methods:
        print(f"\nAnswering with {name} retrieval, by coverage threshold")
        print(f"{'thr':>5} {'correct':>8} {'wrong abstain':>14} {'abstain OOS':>12}")
        for thr in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7):
            a = answer_metrics(Answerer(retrievers[name], chunks, min_coverage=thr), items)
            print(f"{thr:5.1f} {a['answer_correct']:8.2f} {a['wrongly_abstained']:14.2f} "
                  f"{a['abstained_when_out_of_scope']:12.2f}")


if __name__ == "__main__":
    main()
