"""Answering: pick the passage that answers the question, or say "I don't know".

The default mode is *extractive*: the answer is made only of sentences copied from the
retrieved GOV.UK text, so nothing can be invented. Every answer carries its sources.
"""
from __future__ import annotations

import re
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .chunking import Chunk
from .retrieval import Hit, Retriever
from .text import content_tokens

DISCLAIMER = (
    "This is general information taken from GOV.UK pages, not legal advice. "
    "Check the linked page or an accredited adviser before you act."
)
NO_ANSWER = "I could not find this in the GOV.UK pages I have, so I would rather not guess."


@dataclass(frozen=True)
class Source:
    chunk_id: str
    title: str
    section: str
    url: str


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    coverage: float
    sources: list[Source] = field(default_factory=list)
    disclaimer: str = DISCLAIMER


def build_idf(chunks: Sequence[Chunk]) -> dict[str, float]:
    """How rare each word is across the whole corpus (rare word = more informative)."""
    doc_freq: Counter[str] = Counter()
    for c in chunks:
        doc_freq.update(set(content_tokens(c.index_text)))
    n = len(chunks)
    return {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in doc_freq.items()}


def coverage(question: str, hits: list[Hit], idf: dict[str, float]) -> float:
    """Weighted share of the question's content words found in the retrieved text.

    A word the corpus has never seen (e.g. "pasta", "weather") counts as maximally
    informative, so missing it pulls coverage down; common words such as "make" barely
    count. Low coverage means the documents do not talk about this, so we abstain."""
    wanted = set(content_tokens(question))
    if not wanted:
        return 0.0
    unknown = max(idf.values())
    weight = {t: idf.get(t, unknown) for t in wanted}
    found: set[str] = set()
    for hit in hits:
        found |= wanted & set(content_tokens(hit.chunk.index_text))
    return sum(weight[t] for t in found) / sum(weight.values())


def passage_units(chunk_text: str) -> list[str]:
    """Split a chunk into passages. A line ending in ':' is glued to the list under it,
    so 'A Graduate visa lasts for:' keeps its '2 years / 18 months / 3 years' items."""
    units: list[str] = []
    current = ""
    for line in chunk_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if current:
            current += " | " + line
            if not current.split(" | ")[-2].endswith(":") and not line.endswith(":"):
                units.append(current)
                current = ""
            continue
        if line.endswith(":"):
            current = line
        else:
            units.append(line)
    if current:
        units.append(current)
    return units


ASKS_FOR_NUMBER = re.compile(r"\b(how (much|many|long|early|old|often)|what (is|are) the)\b", re.I)


def best_passages(question: str, hits: list[Hit], idf: dict[str, float], n: int = 2) -> list[str]:
    """Rank passages of the top chunks by rare-word overlap with the question.

    Rare words count more than common ones; questions that ask for an amount or a length
    prefer passages that contain a number; passages from higher-ranked chunks win ties."""
    wanted = set(content_tokens(question))
    unknown = max(idf.values())
    wants_number = bool(ASKS_FOR_NUMBER.search(question))
    scored: list[tuple[float, int, str]] = []
    seen: set[str] = set()
    order = 0
    for rank, hit in enumerate(hits):
        for passage in passage_units(hit.chunk.text):
            if passage in seen:
                continue
            seen.add(passage)
            words = set(content_tokens(passage))
            score = sum(idf.get(t, unknown) for t in wanted & words)
            if score > 0:
                if wants_number and re.search(r"\d", passage):
                    score += 1.0
                score += 0.5 / (rank + 1)
            scored.append((score, order, passage))
            order += 1
    scored.sort(key=lambda s: (-s[0], s[1]))
    top: list[tuple[float, int, str]] = []
    for item in scored:
        # stop at weak matches: later passages must score at least 75% of the best one
        if item[0] <= 0.5 or len(top) == n or item[0] < 0.75 * scored[0][0]:
            break
        # overlapping chunks repeat text: skip a passage that is part of one already chosen
        if any(item[2] in t[2] or t[2] in item[2] for t in top):
            continue
        top.append(item)
    top.sort(key=lambda s: s[1])  # keep reading order
    return [s[2] for s in top]


class Answerer:
    def __init__(self, retriever: Retriever, chunks: Sequence[Chunk], k: int = 4,
                 min_coverage: float = 0.6) -> None:
        self.retriever = retriever
        self.idf = build_idf(chunks)
        self.k = k
        self.min_coverage = min_coverage

    def answer(self, question: str) -> Answer:
        hits = self.retriever.search(question, self.k)
        cov = coverage(question, hits, self.idf)
        sentences = best_passages(question, hits, self.idf) if hits else []
        if not hits or cov < self.min_coverage or not sentences:
            return Answer(question, NO_ANSWER, True, cov)
        seen, sources = set(), []
        for hit in hits[:3]:
            c = hit.chunk
            key = (c.title, c.section)  # one entry per page section, not per chunk
            if key not in seen and len(sources) < 2:
                seen.add(key)
                sources.append(Source(c.chunk_id, c.title, c.section, c.source))
        return Answer(question, "\n".join(sentences), False, cov, sources)
