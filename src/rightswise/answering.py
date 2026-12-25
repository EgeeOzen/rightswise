"""Answering: pick the passage that answers the question, or say "I don't know".

The default mode is *extractive*: the answer is made only of sentences copied from the
retrieved GOV.UK text, so nothing can be invented. Every answer carries its sources.

Steps for each question:
  1. fix typos and expand abbreviations (queryprep);
  2. find the topic(s) of the question and search only the matching pages (topics);
  3. a known gap ("how many hours may a student work?") gets an honest message (knowngaps);
  4. split the best sections into passages, keeping every list under its header (passages);
  5. choose the best passage; its idf-weighted word overlap with the question is the score,
     and below the threshold we abstain;
  6. add date notes: today's date and which date condition or rate period applies (dates).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Sequence

from .chunking import Chunk, section_lines
from .dates import (FULL_DATE, asked_age, asked_date, date_note, pick_period_row, row_period, slice_rate_row,
                    tax_year_note)
from .knowngaps import KnownGap, Link, find_gap, load_known_gaps
from .passages import Unit, drop_repeated_sentences, is_subheading, split_units
from .queryprep import Query, QueryPreparer, build_vocabulary
from .retrieval import Hit, Retriever
from .text import content_tokens
from .topics import CLARIFY_TEXT, detect_topics, needs_clarification, topic_docs

DISCLAIMER = (
    "This is general information taken from GOV.UK pages, not legal advice. "
    "Check the linked page or an accredited adviser before you act."
)
NO_ANSWER = "I could not find this in the GOV.UK pages I have, so I would rather not guess."

DEFAULT_THRESHOLD = 0.5
RANK_WEIGHT = 1.0
RANK_PENALTY = 0.06
SYNONYM_CREDIT = 0.8
ASKS_FOR_NUMBER = re.compile(r"\b(how (much|many|long|early|old|often)|what (is|are) the)\b", re.I)
ASKS_HOW_MUCH = re.compile(r"\bhow much\b|\b(fee|cost|price|rate|salary|allowance)s?\b", re.I)
ASKS_WHEN = re.compile(r"\bwhen\b|\bwhat date\b|\bdeadline\b|\bstart\b", re.I)
APPRENTICE = re.compile(r"\bapprentice", re.I)
OLD_SECTION = re.compile(r"previous|earlier|before \d|past", re.I)
WANTS_OLD = re.compile(r"previous|last year|earlier|prior|past|\b(19|20)\d\d\b", re.I)   # any year


@dataclass(frozen=True)
class Source:
    chunk_id: str
    title: str
    section: str
    url: str
    fetched: str = ""      # date the page was downloaded (YYYY-MM-DD)


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    score: float                       # 0..1, how well the chosen passage matches the question
    sources: list[Source] = field(default_factory=list)
    disclaimer: str = DISCLAIMER
    status: str = "answered"           # answered | abstained | known_gap | clarify
    notes: list[str] = field(default_factory=list)   # e.g. "Today is ...; this applies: ..."
    links: list[Link] = field(default_factory=list)  # verified GOV.UK links (known gaps)
    needs_clarification: bool = False
    topics: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:       # old name of ``score``
        return self.score


@dataclass
class Candidate:
    unit: Unit
    key: tuple[str, int]               # (doc_id, section number)
    rank: int                          # rank of the retrieved chunk this section came from
    score: float = 0.0


def build_idf(chunks: Sequence[Chunk]) -> dict[str, float]:
    """How rare each word is across the whole corpus (rare word = more informative)."""
    doc_freq: Counter[str] = Counter()
    for c in chunks:
        doc_freq.update(set(content_tokens(c.index_text)))
    n = len(chunks)
    return {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in doc_freq.items()}


class Answerer:
    def __init__(self, retriever: Retriever, chunks: Sequence[Chunk], k: int = 6,
                 min_score: float = DEFAULT_THRESHOLD, today: date | None = None,
                 gaps: list[KnownGap] | None = None) -> None:
        self.retriever = retriever
        self.chunks = list(chunks)
        self.idf = build_idf(chunks)
        self.unknown_weight = max(self.idf.values())
        self.k = k
        self.min_score = min_score
        self.today = today                    # None means "use the real date at question time"
        self.gaps = load_known_gaps() if gaps is None else gaps
        self.preparer = QueryPreparer(build_vocabulary(c.index_text for c in chunks))
        self.lines = section_lines(self.chunks)
        self.units = {key: split_units(lines) for key, lines in self.lines.items()}
        self.first_chunk: dict[tuple[str, int], Chunk] = {}
        for c in self.chunks:
            self.first_chunk.setdefault((c.doc_id, c.section_no), c)

    # ------------------------------------------------------------- scoring helpers
    def _weight(self, term: str) -> float:
        if term in self.idf:
            return self.idf[term]
        if term.isalpha() and len(term) <= 3:
            return 0.0                       # 'wat', 'yr': too short to trust
        return 1.0 if term.isdigit() and len(term) <= 2 else self.unknown_weight

    def _share(self, query: Query, words: set[str], context: set[str], context_credit: float = 1.0) -> float:
        """Weighted share of the question's words (or their synonyms) found in the passage
        or in its headings. 1.0 means every important word of the question is there.
        A word found only in a heading counts ``context_credit`` of its weight."""
        total = found = 0.0
        for term, alternatives in query.groups:
            w = self._weight(term)
            total += w
            if term in words:
                found += w
            elif alternatives & words:
                found += SYNONYM_CREDIT * w
            elif alternatives & context:
                found += context_credit * w
        return found / total if total else 0.0

    def _is_foreign_term(self, term: str, alternatives: set[str]) -> bool:
        """A real word (not a typo we could fix, not a short word) that the pages never use, and no
        synonym of it either. A passage cannot answer a question about it: "minimum wage as an
        intern" matched passages that only share "minimum wage" and said nothing about interns."""
        return term.isalpha() and len(term) > 3 and term not in self.idf and not any(a in self.idf for a in alternatives)

    def _score_unit(self, query: Query, question: str, cand: Candidate) -> tuple[float, float]:
        """(ranking score, share) of one passage."""
        chunk = self.first_chunk[cand.key]
        tokens = content_tokens(cand.unit.text)
        words = set(tokens)
        context = set(content_tokens(f"{chunk.title} {chunk.section} {cand.unit.context}"))
        share = self._share(query, words, context)           # used to decide whether to answer
        if share == 0 or any(self._is_foreign_term(t, a) for t, a in query.groups):
            return 0.0, 0.0
        # (1) how much of the question the passage covers, (2) small bonuses and penalties
        score = 10 * self._share(query, words, context, 0.6)
        if ASKS_HOW_MUCH.search(question):
            score += 2.5 if re.search(r"[£%]", cand.unit.text) else 0.0
        elif ASKS_FOR_NUMBER.search(question) and re.search(r"\d", cand.unit.text):
            score += 1.0
        if ASKS_WHEN.search(question) and FULL_DATE.search(cand.unit.text):
            score += 2.0
        if cand.unit.kind == "row" and row_period(cand.unit.text):
            if asked_age(question) is not None or APPRENTICE.search(question):
                score += 8.0                 # "... for a 19 year old" wants the age-banded rate row
            elif ASKS_FOR_NUMBER.search(question):
                score += 3.0
        score += RANK_WEIGHT / cand.rank     # the retriever liked this chunk
        if len(query.groups) <= 2 and cand.key[1] == 0 and cand.unit.index == 0:
            score += 3.0                     # one or two keywords ("sick pay"): the page's first sentence
        score -= 0.01 * len(cand.unit.text.split())   # between equals the shorter passage is clearer
        if ASKS_HOW_MUCH.search(question) and "£" in cand.unit.text and _is_special_case(cand.unit.context, question):
            score *= 0.6                     # "If your job is on the immigration salary list": not the usual case
        if OLD_SECTION.search(f"{chunk.section} {cand.unit.context}") and not WANTS_OLD.search(question):
            score *= 0.6
        return score, share

    # ------------------------------------------------------------- main entry
    def answer(self, question: str) -> Answer:
        today = self.today or date.today()
        topics = detect_topics(question)
        gap = find_gap(self.gaps, question, topics)
        if gap:
            return Answer(question, gap.message, True, 0.0, status="known_gap",
                          links=list(gap.links), topics=topics)
        if needs_clarification(question, topics):
            return Answer(question, CLARIFY_TEXT, True, 0.0, status="clarify",
                          needs_clarification=True, topics=topics)

        query = self.preparer.prepare(question)
        docs = topic_docs(topics) or None
        hits = self.retriever.search(query.text, self.k, docs)
        if not hits and docs:
            hits = self.retriever.search(query.text, self.k)
        candidates = self._candidates(hits)
        scored: list[tuple[Candidate, float]] = []
        for cand in candidates:
            cand.score, share = self._score_unit(query, question, cand)
            scored.append((cand, share))
        scored.sort(key=lambda s: -s[0].score)
        if not scored or scored[0][0].score <= 0.5:
            return Answer(question, NO_ANSWER, True, 0.0, status="abstained", topics=topics)

        best, share = scored[0]
        score = max(0.0, share - RANK_PENALTY * (best.rank - 1))   # a passage from a lower-ranked chunk is less sure
        if score < self.min_score:
            return Answer(question, NO_ANSWER, True, score, status="abstained", topics=topics)

        stale = [y for y in re.findall(r"\b(20\d\d)\b", question) if y not in best.unit.text and int(y) != today.year]
        if stale:      # e.g. "fee in 2025": the pages describe the current rules, not that year
            return Answer(question, NO_ANSWER + f" The pages do not mention {stale[0]}.", True, score,
                          status="abstained", topics=topics)

        chosen = [best]
        for cand, _ in scored[1:]:
            # a second passage only for questions about several pages, and only if nearly as good
            if cand.score < 0.9 * best.score:
                break
            if cand.key[0] != best.key[0] and not _overlaps(cand.unit.text, best.unit.text):
                chosen.append(cand)
                break

        notes: list[str] = []
        texts: list[str] = []
        for cand in chosen:
            text, extra = self._finish(cand, question, today)
            texts.append(text)
            notes += [n for n in extra if n and n not in notes]
        parallel = self._parallel(best)          # e.g. 'inside the UK' next to 'outside the UK'
        if parallel:
            labels = self._case_labels(best, parallel)
            texts += [u.text for _, u in parallel]
            texts = [f"{label}: {t}" if label else t for label, t in zip(labels, texts)]
        texts = drop_repeated_sentences(texts)
        sources = self._sources(chosen)
        return Answer(question, "\n".join(texts), False, score, sources, status="answered",
                      notes=notes, topics=topics)

    # ------------------------------------------------------------- pieces
    def _candidates(self, hits: list[Hit]) -> list[Candidate]:
        """Passages that overlap the retrieved chunks. A list that starts in the previous
        chunk is still found, so it comes with its header."""
        out: list[Candidate] = []
        index: dict[str, Candidate] = {}
        for rank, hit in enumerate(hits, start=1):
            c = hit.chunk
            key = (c.doc_id, c.section_no)
            first, last = c.line_start, c.line_start + len(c.text.splitlines())
            for unit in self.units.get(key, []):
                if unit.index < last and unit.end > first and unit.text not in index:
                    index[unit.text] = cand = Candidate(unit, key, rank)  # the pages repeat some sentences
                    out.append(cand)
        return out

    def _parallel(self, best: Candidate) -> list[tuple[Candidate, Unit]]:
        """Passages that repeat the opening words of the best one for another case.
        'How early can I apply?' has one answer for applying from inside the UK and another for
        outside; 'How long is the decision?' has 3 weeks outside and 8 weeks inside. All must be shown.
        A case is another sub-heading, another section of the page, or the next list under the same
        heading ('If you're applying from outside the UK ...' / '... from inside the UK ...')."""
        if best.unit.kind == "row" or not re.search(r"\d", best.unit.text):
            return []
        opening = best.unit.text.split()[:4]
        found = []
        for key, units in self.units.items():
            if key[0] != best.key[0]:
                continue
            for u in units:
                if (u is best.unit or u.kind != best.unit.kind or u.text == best.unit.text
                        or u.text.split()[:4] != opening or not re.search(r"\d", u.text)):
                    continue
                if key == best.key and abs(u.index - best.unit.index) > 8:
                    continue
                if all(u.text != f.text for _, f in found):          # the pages repeat some paragraphs
                    found.append((Candidate(u, key, best.rank), u))
        return found[:3]

    def _case_labels(self, best: Candidate, others: list[tuple[Candidate, Unit]]) -> list[str]:
        """Short labels telling the cases apart: the sub-heading, else the section title, else none
        (the passages already say it themselves)."""
        group = [best] + [c for c, _ in others]
        if len({c.unit.context for c in group}) > 1:
            return [c.unit.context for c in group]
        outer = [self._heading_above(c) for c in group]       # 'Apply outside the UK' / 'Apply inside the UK'
        if len(set(outer)) > 1:
            return outer
        if len({c.key for c in group}) > 1:
            return [self.first_chunk[c.key].section for c in group]
        return [""] * len(group)

    def _heading_above(self, cand: Candidate) -> str:
        """The sub-heading before the one the passage is under ("" if there is none)."""
        lines = self.lines[cand.key]
        i = cand.unit.index
        while i >= 0 and lines[i] != cand.unit.context:
            i -= 1
        return next((lines[k] for k in range(i - 1, -1, -1) if is_subheading(lines[k]) and len(lines[k].split()) >= 3), "")   # not buttons such as 'Start now'

    def _finish(self, cand: Candidate, question: str, today: date) -> tuple[str, list[str]]:
        """Final text of a passage plus notes about dates."""
        text, notes = cand.unit.text, []
        if cand.unit.kind == "row" and row_period(text):
            rows = [u.text for (doc, _), units in self.units.items() if doc == cand.key[0]
                    for u in units if u.kind == "row"]
            picked = pick_period_row(rows, today, question)
            if picked:
                text, note = slice_rate_row(picked[0], question), picked[1]
                notes.append(note)
        elif cand.unit.kind == "row":
            note = tax_year_note(self.lines[cand.key], today)
            notes.append(note)
        notes.append(date_note(text, today, asked_date(question)))
        return text, notes

    def _sources(self, chosen: list[Candidate]) -> list[Source]:
        sources: list[Source] = []
        for cand in chosen:
            c = self.first_chunk[cand.key]
            if all((s.title, s.section) != (c.title, c.section) for s in sources):
                sources.append(Source(c.chunk_id, c.title, c.section, c.source, c.fetched))
        return sources


def _is_special_case(heading: str, question: str) -> bool:
    """A sub-heading such as 'If your job is on the immigration salary list' introduces a special
    case. An amount of money under it (a reduced fee) is not THE answer to "how much is the fee?"
    unless the question mentions that situation."""
    if not heading.lower().startswith("if "):
        return False
    return not set(content_tokens(heading)) & set(content_tokens(question))


def _overlaps(a: str, b: str) -> bool:
    """True when one passage is part of the other (overlapping chunks repeat text)."""
    return a in b or b in a
