import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rightswise.app import create_app
from rightswise.chunking import load_documents
from rightswise.knowngaps import DEFAULT_PATH, find_gap, load_known_gaps
from rightswise.text import normalise

GAPS = load_known_gaps()
DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def test_known_gaps_file_is_small_and_complete():
    raw = json.loads(Path(DEFAULT_PATH).read_text(encoding="utf-8"))
    assert 4 <= len(raw) <= 8
    for gap in GAPS:
        assert gap.message and gap.links
        assert all(link.url.startswith("https://www.gov.uk/") for link in gap.links)


def test_known_gap_claims_are_supported_by_the_pages():
    corpus = normalise(" ".join(d.text for d in load_documents(DOCS)))
    for gap in GAPS:
        for phrase in gap.support:
            assert normalise(phrase) in corpus, (gap.id, phrase)


@pytest.mark.parametrize("question, topics, gap_id", [
    ("How many hours can I work on a Student visa?", ["student"], "student-work-hours"),
    ("Can I get indefinite leave to remain?", [], "settlement"),
    ("Can the Graduate visa time count towards ILR?", ["graduate"], "settlement"),
    ("How do I apply for British citizenship?", [], "citizenship"),
    ("Where can I find a job with visa sponsorship?", ["skilled worker"], "sponsored-jobs"),
])
def test_known_gap_matching(question, topics, gap_id):
    assert find_gap(GAPS, question, topics).id == gap_id


def test_known_gap_does_not_hide_real_answers():
    assert find_gap(GAPS, "Can I be self-employed on a Student visa?", ["student"]) is None
    assert find_gap(GAPS, "How early can I apply for a Student visa?", ["student"]) is None
    assert find_gap(GAPS, "Do I pay the healthcare surcharge for indefinite leave?", ["healthcare surcharge"]) is None


@pytest.fixture(scope="module")
def client(answerer):
    return TestClient(create_app(answerer))


def test_api_has_fetched_date_notes_and_no_coverage(client):
    data = client.post("/ask", json={"question": "How long is the Graduate visa?"}).json()
    assert "coverage" not in data and 0 <= data["score"] <= 1
    assert data["sources"][0]["fetched"] == "2026-12-18"
    assert data["today"] == "2026-12-18" and data["notes"]
    assert data["status"] == "answered" and data["needs_clarification"] is False


def test_api_reports_known_gap_and_clarification(client):
    gap = client.post("/ask", json={"question": "How many hours can I work on a Student visa?"}).json()
    assert gap["status"] == "known_gap" and gap["abstained"] and gap["links"] and gap["sources"] == []
    ask = client.post("/ask", json={"question": "How much is the visa fee?"}).json()
    assert ask["needs_clarification"] and ask["status"] == "clarify"


def test_page_renders_with_text_content_only():
    html = (Path(__file__).resolve().parents[1] / "src" / "rightswise" / "static" / "index.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html and "coverage" not in html.lower()
    assert "page fetched" in html


def test_chunks_know_their_fetch_date(chunks):
    assert {c.fetched for c in chunks} == {"2026-12-18"}
