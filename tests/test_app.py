from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rightswise.answering import Answerer
from rightswise.app import create_app
from rightswise.chunking import build_chunks
from rightswise.retrieval import BM25Retriever

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


@pytest.fixture(scope="module")
def client():
    chunks = build_chunks(DOCS)
    return TestClient(create_app(Answerer(BM25Retriever(chunks), chunks)))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_home_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200 and "Rightswise" in response.text


def test_ask_returns_cited_answer(client):
    data = client.post("/ask", json={"question": "What is the weekly Statutory Sick Pay?"}).json()
    assert not data["abstained"]
    assert "£123.25" in data["answer"]
    assert data["sources"] and data["sources"][0]["url"].startswith("https://www.gov.uk/")
    assert "not legal advice" in data["disclaimer"]


def test_ask_abstains_when_out_of_scope(client):
    data = client.post("/ask", json={"question": "Who won the football match last night?"}).json()
    assert data["abstained"] and data["sources"] == []


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "x" * 301}, {}])
def test_ask_rejects_bad_input(client, body):
    assert client.post("/ask", json=body).status_code == 422
