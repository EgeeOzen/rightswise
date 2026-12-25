"""Known gaps: questions the pages cannot fully answer, but that people do ask.

``data/known_gaps.json`` lists them. Each entry has patterns that recognise the question, an
honest message, optional ``support`` phrases (text that really is in the pages and that the
message relies on, checked by a test) and GOV.UK links that were checked to exist.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .paths import data_dir

DEFAULT_PATH = data_dir() / "known_gaps.json"      # at import time; load_known_gaps() looks again


@dataclass(frozen=True)
class Link:
    title: str
    url: str


@dataclass(frozen=True)
class KnownGap:
    id: str
    patterns: tuple[re.Pattern, ...]
    requires_topics: tuple[str, ...]      # at least one of these topics must be in the question
    unless_topics: tuple[str, ...]        # the entry is skipped if one of these topics is present
    message: str
    support: tuple[str, ...]
    links: tuple[Link, ...]

    def matches(self, question: str, topics: list[str]) -> bool:
        q = question.lower().replace("’", "'")
        if self.requires_topics and not set(self.requires_topics) & set(topics):
            return False
        if set(self.unless_topics) & set(topics):
            return False
        return any(p.search(q) for p in self.patterns)


def load_known_gaps(path: str | Path | None = None) -> list[KnownGap]:
    path = path or data_dir() / "known_gaps.json"
    if not Path(path).exists():
        return []
    gaps = []
    for d in json.loads(Path(path).read_text(encoding="utf-8")):
        gaps.append(KnownGap(
            id=d["id"],
            patterns=tuple(re.compile(p) for p in d["patterns"]),
            requires_topics=tuple(d.get("requires_topics", ())),
            unless_topics=tuple(d.get("unless_topics", ())),
            message=d["message"],
            support=tuple(d.get("support", ())),
            links=tuple(Link(**link) for link in d["links"]),
        ))
    return gaps


def find_gap(gaps: list[KnownGap], question: str, topics: list[str]) -> KnownGap | None:
    return next((g for g in gaps if g.matches(question, topics)), None)
