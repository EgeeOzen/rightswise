"""Small text helpers shared by retrieval, generation and evaluation."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or of to in on at for from by with is are was were be been being do does did
    how what when where which who whom whose why can could should would will may might must i you
    your yours my me we our they their it its this that these those as if than then there here
    about into over under any some no not get gets got have has had someone anyone doe while also just
    myself yourself himself herself ourselves themselves""".split()
)

_TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?%?|[a-z]+")


def normalise(text: str) -> str:
    """Lower-case, unify quotes and whitespace. Used for matching, not for display."""
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"').replace("\xa0", " ")
    return re.sub(r"\s+", " ", text.lower()).strip()


def stem(word: str) -> str:
    """Very light plural stripping; good enough for a small English corpus."""
    if word.isdigit() or len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Tokens keep numbers such as 12,570 / 5.6 / 90% intact (they matter in this corpus)."""
    return [stem(t) for t in _TOKEN.findall(normalise(text))]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]
