"""Ask a question from the command line.

    python scripts/ask.py "How long is the Graduate visa?"
    python scripts/ask.py "What is the weather in London?" --method hybrid
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rightswise.answering import Answerer
from rightswise.chunking import build_chunks
from rightswise.retrieval import BM25Retriever, DenseRetriever, FastEmbedder, HybridRetriever

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--min-coverage", type=float, default=0.6)
    args = parser.parse_args()

    chunks = build_chunks(DOCS)
    bm25 = BM25Retriever(chunks)
    if args.method == "bm25":
        retriever = bm25
    else:
        dense = DenseRetriever(chunks, FastEmbedder())
        retriever = dense if args.method == "dense" else HybridRetriever([bm25, dense])

    result = Answerer(retriever, chunks, min_coverage=args.min_coverage).answer(args.question)
    print(f"\nQ: {result.question}")
    print(f"A: {result.text}")
    print(f"(coverage {result.coverage:.2f}, {'abstained' if result.abstained else 'answered'})")
    for s in result.sources:
        print(f"  source: {s.title} [{s.section}] {s.url}")
    print(f"\n{result.disclaimer}")


if __name__ == "__main__":
    main()
