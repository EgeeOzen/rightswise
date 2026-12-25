from pathlib import Path

import pytest

from rightswise.answering import Answerer
from rightswise.passages import split_units
from rightswise.chunking import Document, build_chunks, make_chunks
from rightswise.evaluation import check_items, load_items, retrieval_metrics
from rightswise.retrieval import (BM25Retriever, DenseRetriever, HashingEmbedder,
                                  HybridRetriever)
from rightswise.text import content_tokens, tokenize

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def chunks():
    return build_chunks(ROOT / "data" / "docs")


def test_tokenize_keeps_numbers_together():
    assert "12,570" in tokenize("The allowance is £12,570 a year")
    assert "5.6" in tokenize("5.6 weeks of holiday")
    assert "the" not in content_tokens("the visa")


def test_chunks_are_bounded_and_nonempty(chunks):
    assert len(chunks) > 100
    assert all(0 < len(c.text.split()) <= 110 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_make_chunks_overlaps_lines():
    text = "\n".join(f"line {i} " + "word " * 30 for i in range(6))
    parts = make_chunks(Document("d", "Doc", "url", "## S\n" + text), max_words=70, overlap_words=35)
    assert len(parts) > 1
    # overlap: the last line of one chunk starts the next one
    assert parts[0].text.splitlines()[-1] in parts[1].text


def test_bm25_finds_sick_pay(chunks):
    top = BM25Retriever(chunks).search("What is the weekly Statutory Sick Pay?", 1)[0]
    assert top.chunk.doc_id == "statutory-sick-pay"


def test_hybrid_combines_two_rankings(chunks):
    hybrid = HybridRetriever([BM25Retriever(chunks), DenseRetriever(chunks, HashingEmbedder())])
    hits = hybrid.search("How long is the Graduate visa?", 4)
    assert len(hits) == 4
    assert hits[0].score >= hits[-1].score


def test_passage_keeps_list_with_its_heading():
    units = split_units(["A Graduate visa lasts for:", "2 years", "18 months", "Other text."])
    assert units[0].text.startswith("A Graduate visa lasts for:") and "18 months" in units[0].text
    assert units[1].text == "Other text."


def test_answers_with_citation_and_abstains(chunks):
    answerer = Answerer(BM25Retriever(chunks), chunks)
    ok = answerer.answer("What is the weekly Statutory Sick Pay?")
    assert not ok.abstained and "£123.25" in ok.text and ok.sources
    no = answerer.answer("Who won the football match last night?")
    assert no.abstained and not no.sources


def test_question_set_points_at_real_evidence(chunks):
    items = load_items(ROOT / "eval" / "qa_set.jsonl")
    assert check_items(items, chunks) == []
    assert any(not i.in_scope for i in items)


def test_bm25_beats_chance_on_question_set(chunks):
    items = load_items(ROOT / "eval" / "qa_set.jsonl")
    assert retrieval_metrics(BM25Retriever(chunks), items)["hit@4"] > 0.7
