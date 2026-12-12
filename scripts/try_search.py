"""Try the retrievers from the command line.

Examples:
    python scripts/try_search.py "How long is the Graduate visa?"
    python scripts/try_search.py "How long is the Graduate visa?" --method dense -k 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rightswise.chunking import build_chunks
from rightswise.retrieval import BM25Retriever, DenseRetriever, FastEmbedder, HybridRetriever

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()

    chunks = build_chunks(DOCS)
    bm25 = BM25Retriever(chunks)
    if args.method == "bm25":
        retriever = bm25
    else:
        dense = DenseRetriever(chunks, FastEmbedder())
        retriever = dense if args.method == "dense" else HybridRetriever([bm25, dense])

    for rank, hit in enumerate(retriever.search(args.query, args.k), start=1):
        c = hit.chunk
        print(f"\n#{rank}  score={hit.score:.3f}  {c.chunk_id}  [{c.section}]")
        print(c.text[:350].replace("\n", " | "))


if __name__ == "__main__":
    main()
