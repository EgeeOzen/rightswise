from datetime import date
from pathlib import Path

import pytest

from rightswise.answering import Answerer
from rightswise.chunking import build_chunks
from rightswise.retrieval import BM25Retriever, DenseRetriever, HashingEmbedder, HybridRetriever

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"
TODAY = date(2026, 12, 18)


@pytest.fixture(scope="session")
def chunks():
    return build_chunks(DOCS)


@pytest.fixture(scope="session")
def answerer(chunks):
    """BM25 answerer with a fixed date, so date-aware answers are repeatable."""
    return Answerer(BM25Retriever(chunks), chunks, today=TODAY)


@pytest.fixture(scope="session")
def hybrid_answerer(chunks):
    """Hybrid retrieval with the offline hashing embedder (no model download in CI)."""
    retriever = HybridRetriever([BM25Retriever(chunks), DenseRetriever(chunks, HashingEmbedder())])
    return Answerer(retriever, chunks, today=TODAY)
