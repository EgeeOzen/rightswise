"""Evaluation: measure retrieval and answering on a hand-written question set.

Question file (JSON lines):
  in-scope:     id, question, doc_id, evidence (a phrase that must be in the right chunk),
                answer_all (strings that must all appear in a correct answer)
  out-of-scope: id, question  -> the system should abstain
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .answering import Answerer
from .chunking import Chunk
from .retrieval import Retriever
from .text import normalise


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    in_scope: bool
    doc_id: str = ""
    evidence: str = ""
    answer_all: tuple[str, ...] = ()


def load_items(path: str | Path) -> list[Item]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d["answer_all"] = tuple(d.get("answer_all", ()))
            items.append(Item(**d))
    return items


def check_items(items: list[Item], chunks: list[Chunk]) -> list[str]:
    """Every in-scope item must point at real evidence in the corpus."""
    problems = []
    for it in items:
        if it.in_scope and not any(
            c.doc_id == it.doc_id and normalise(it.evidence) in normalise(c.text) for c in chunks
        ):
            problems.append(f"{it.id}: evidence not found in {it.doc_id}: {it.evidence!r}")
    return problems


def is_relevant(chunk: Chunk, item: Item) -> bool:
    return chunk.doc_id == item.doc_id and normalise(item.evidence) in normalise(chunk.text)


def retrieval_metrics(retriever: Retriever, items: list[Item], k: int = 4) -> dict:
    scoped = [i for i in items if i.in_scope]
    ranks = []
    for it in scoped:
        rank = None
        for r, hit in enumerate(retriever.search(it.question, k), start=1):
            if is_relevant(hit.chunk, it):
                rank = r
                break
        ranks.append(rank)
    n = len(scoped)
    return {
        "n": n,
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{k}": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "misses": [it.id for it, r in zip(scoped, ranks) if r is None],
    }


def answer_metrics(answerer: Answerer, items: list[Item]) -> dict:
    correct = wrong_abstain = 0
    good_abstain = false_answer = 0
    wrong, false_ids = [], []
    n_in = n_out = 0
    for it in items:
        ans = answerer.answer(it.question)
        if it.in_scope:
            n_in += 1
            if ans.abstained:
                wrong_abstain += 1
                wrong.append(it.id)
            elif all(normalise(s) in normalise(ans.text) for s in it.answer_all):
                correct += 1
            else:
                wrong.append(it.id)
        else:
            n_out += 1
            if ans.abstained:
                good_abstain += 1
            else:
                false_answer += 1
                false_ids.append(it.id)
    return {
        "answer_correct": correct / n_in,
        "wrongly_abstained": wrong_abstain / n_in,
        "abstained_when_out_of_scope": good_abstain / n_out,
        "n_in": n_in, "n_out": n_out,
        "wrong_ids": wrong, "answered_out_of_scope_ids": false_ids,
    }
