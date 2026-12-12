"""Print corpus statistics and a few example chunks (a quick way to inspect the chunking step)."""
from __future__ import annotations

import collections
import sys
from pathlib import Path

from rightswise.chunking import build_chunks

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def main() -> int:
    chunks = build_chunks(DOCS)
    sizes = [len(c.text.split()) for c in chunks]
    print(f"{len(chunks)} chunks | words per chunk: min {min(sizes)}, "
          f"avg {sum(sizes) // len(sizes)}, max {max(sizes)}\n")
    for doc_id, n in collections.Counter(c.doc_id for c in chunks).most_common():
        print(f"  {doc_id:32s} {n:4d} chunks")
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    chunk = chunks[index]
    print(f"\n--- chunk {index}: {chunk.chunk_id} | section: {chunk.section} ---")
    print(chunk.text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
