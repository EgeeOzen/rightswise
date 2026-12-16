"""Web app: a small JSON API plus one HTML page.

Run it with:  uvicorn rightswise.app:app
Set RIGHTSWISE_RETRIEVER=bm25 to skip the embedding model (faster start, a bit less accurate).
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answering import Answerer
from .chunking import build_chunks
from .retrieval import BM25Retriever, DenseRetriever, FastEmbedder, HybridRetriever

STATIC = Path(__file__).parent / "static"
DEFAULT_DOCS = Path(__file__).resolve().parents[2] / "data" / "docs"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=300)


class SourceOut(BaseModel):
    title: str
    section: str
    url: str


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    coverage: float
    sources: list[SourceOut]
    disclaimer: str


def build_answerer(docs: Path = DEFAULT_DOCS, retriever: str = "hybrid") -> Answerer:
    chunks = build_chunks(docs)
    bm25 = BM25Retriever(chunks)
    if retriever == "bm25":
        return Answerer(bm25, chunks)
    return Answerer(HybridRetriever([bm25, DenseRetriever(chunks, FastEmbedder())]), chunks)


def create_app(answerer: Answerer | None = None) -> FastAPI:
    """Pass an answerer in tests; otherwise it is built lazily on the first request."""
    app = FastAPI(title="Rightswise", description="Cited answers from GOV.UK visa and work-rights guidance")
    state: dict[str, Answerer] = {"answerer": answerer} if answerer else {}

    def get_answerer() -> Answerer:
        if "answerer" not in state:
            state["answerer"] = build_answerer(retriever=os.getenv("RIGHTSWISE_RETRIEVER", "hybrid"))
        return state["answerer"]

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        result = get_answerer().answer(request.question.strip())
        return AskResponse(
            question=result.question,
            answer=result.text,
            abstained=result.abstained,
            coverage=round(result.coverage, 3),
            sources=[SourceOut(title=s.title, section=s.section, url=s.url) for s in result.sources],
            disclaimer=result.disclaimer,
        )

    return app


app = create_app()
