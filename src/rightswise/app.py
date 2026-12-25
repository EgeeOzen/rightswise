"""Web app: a small JSON API plus one HTML page.

Run it with:  uvicorn rightswise.app:app
Environment variables:
  RIGHTSWISE_RETRIEVER=bm25   skip the embedding model (faster start, a bit less accurate)
  RIGHTSWISE_DATA=<folder>    where data/ (docs and known_gaps.json) is; default: the repository root
  RIGHTSWISE_SKIP_WARMUP=1    do not build the answerer at startup (it is then built on the first request)

The answerer is built once when the server starts, so the first user does not wait for it.
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answering import DISCLAIMER, Answerer
from .chunking import build_chunks
from .paths import data_dir
from .retrieval import BM25Retriever, DenseRetriever, FastEmbedder, HybridRetriever

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("rightswise")
ERROR_TEXT = "Sorry, something went wrong while looking for an answer. Please try again or rephrase the question."


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=300)


class SourceOut(BaseModel):
    title: str
    section: str
    url: str
    fetched: str = ""   # date the page was downloaded (YYYY-MM-DD)


class LinkOut(BaseModel):
    title: str
    url: str


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    status: str                      # answered | abstained | known_gap | clarify
    score: float                     # how well the chosen passage matches (API only, not shown)
    needs_clarification: bool
    notes: list[str]                 # date notes, e.g. which condition applies today
    links: list[LinkOut]             # verified GOV.UK links for known-gap messages
    sources: list[SourceOut]
    disclaimer: str
    today: str                       # the date the answer was worked out for (YYYY-MM-DD)


def build_answerer(docs: Path | None = None, retriever: str = "hybrid") -> Answerer:
    chunks = build_chunks(docs or data_dir() / "docs")
    bm25 = BM25Retriever(chunks)
    if retriever == "bm25":
        return Answerer(bm25, chunks)
    return Answerer(HybridRetriever([bm25, DenseRetriever(chunks, FastEmbedder())]), chunks)


def create_app(answerer: Answerer | None = None) -> FastAPI:
    """Pass an answerer in tests. Otherwise it is built at startup (see ``lifespan``), or on the
    first request when RIGHTSWISE_SKIP_WARMUP is set. A lock makes sure it is built only once."""
    state: dict[str, Answerer] = {"answerer": answerer} if answerer else {}
    lock = threading.Lock()

    def get_answerer() -> Answerer:
        with lock:
            if "answerer" not in state:
                state["answerer"] = build_answerer(retriever=os.getenv("RIGHTSWISE_RETRIEVER", "hybrid"))
            return state["answerer"]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not os.getenv("RIGHTSWISE_SKIP_WARMUP"):
            get_answerer()
        yield

    app = FastAPI(title="Rightswise", description="Cited answers from GOV.UK visa and work-rights guidance",
                  lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        question = request.question.strip()
        try:
            result = get_answerer().answer(question)
            return AskResponse(
                question=result.question,
                answer=result.text,
                abstained=result.abstained,
                status=result.status,
                score=round(result.score, 3),
                needs_clarification=result.needs_clarification,
                notes=result.notes,
                links=[LinkOut(title=link.title, url=link.url) for link in result.links],
                sources=[SourceOut(title=s.title, section=s.section, url=s.url, fetched=s.fetched)
                         for s in result.sources],
                disclaimer=result.disclaimer,
                today=(get_answerer().today or date.today()).isoformat(),
            )
        except Exception:      # last resort: log it and answer politely instead of an HTTP 500
            log.exception("could not answer a question")
            return AskResponse(question=question, answer=ERROR_TEXT, abstained=True, status="error", score=0.0,
                               needs_clarification=False, notes=[], links=[], sources=[], disclaimer=DISCLAIMER,
                               today=date.today().isoformat())

    return app


app = create_app()
