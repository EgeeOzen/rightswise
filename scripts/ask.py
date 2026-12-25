"""Ask a question from the command line.

    python scripts/ask.py "How long is the Graduate visa?"
    python scripts/ask.py "What is the weather in London?" --method hybrid
"""
from __future__ import annotations

import argparse
from pathlib import Path

from datetime import date

from rightswise.answering import DEFAULT_THRESHOLD, Answerer
from rightswise.chunking import build_chunks
from rightswise.retrieval import BM25Retriever, DenseRetriever, FastEmbedder, HybridRetriever

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--min-score", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--today", default=None, help="YYYY-MM-DD, default: the real date")
    args = parser.parse_args()

    chunks = build_chunks(DOCS)
    bm25 = BM25Retriever(chunks)
    if args.method == "bm25":
        retriever = bm25
    else:
        dense = DenseRetriever(chunks, FastEmbedder())
        retriever = dense if args.method == "dense" else HybridRetriever([bm25, dense])

    today = date.fromisoformat(args.today) if args.today else None
    result = Answerer(retriever, chunks, min_score=args.min_score, today=today).answer(args.question)
    print(f"\nQ: {result.question}")
    print(f"A: {result.text}")
    print(f"(score {result.score:.2f}, {result.status})")
    for note in result.notes:
        print(f"  note: {note}")
    for s in result.sources:
        print(f"  source: {s.title} [{s.section}] {s.url} (page fetched {s.fetched})")
    for link in result.links:
        print(f"  see: {link.title} {link.url}")
    print(f"\n{result.disclaimer}")


if __name__ == "__main__":
    main()
