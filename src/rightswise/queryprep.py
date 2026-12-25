"""Question preparation: fix typos, expand abbreviations and group synonyms.

The result (``Query``) is used in two places: ``text`` goes to the retrievers, and
``groups`` is what the answerer checks against a passage to decide how well it answers.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Iterable

from .text import STOPWORDS, content_tokens, normalise, stem

# abbreviation -> what it stands for (as written in the GOV.UK pages)
ABBREVIATIONS = {
    "ssp": "statutory sick pay",
    "nmw": "national minimum wage",
    "nlw": "national living wage",
    "cos": "certificate of sponsorship",
    "ihs": "immigration health surcharge",
    "ni": "national insurance",
    "ilr": "indefinite leave to remain",
    "brp": "biometric residence permit",
    "yr": "year",
    "yrs": "years",
}

# word -> other words that mean the same thing in these pages (stems are applied later)
SYNONYMS = {
    "application": ["apply"], "apply": ["application"], "applying": ["apply"],
    "early": ["earliest", "earlier"], "wage": ["pay", "salary"], "pay": ["wage", "salary"], "salary": ["pay", "wage"],
    "cost": ["fee", "price"], "price": ["fee", "cost"], "fee": ["cost", "price"],
    "partner": ["wife", "husband", "spouse", "dependant"], "wife": ["partner", "dependant"],
    "husband": ["partner", "dependant"], "spouse": ["partner", "dependant"],
    "family": ["partner", "child", "dependant"], "children": ["child", "dependant"],
    "kids": ["child", "dependant"], "ill": ["sick"], "illness": ["sick"], "sickness": ["sick"],
    "holiday": ["leave"], "leave": ["holiday"], "benefits": ["public funds"],
    "job": ["work", "employment"], "employer": ["boss"],
    "maintenance": ["money", "savings"], "savings": ["money", "funds"],
    "bring": ["join", "come", "dependant"], "start": ["begin", "current"],
    "auto": ["automatic", "automatically", "enrol"], "enrolled": ["enrol", "enrolment", "automatically"],
    "hourly": ["rate", "hour"], "old": ["age", "aged"], "olds": ["age", "aged"], "stay": ["last", "remain"],
    "long": ["last", "duration"], "length": ["last"],
}

# multi-word phrases that add extra search words
PHRASES = {
    r"\bjob offer\b": "sponsor certificate of sponsorship",
    r"\bsick pay\b": "statutory sick pay",
    r"\bnational living wage\b": "minimum wage",
    r"\bmade redundant\b": "redundancy",
    r"\bwork permit\b": "visa",
}


AGE_PHRASE = re.compile(r"\baged?\s+(\d{1,2})\b|\b(\d{1,2})\s*(?:years?|yrs?)[ -]?olds?\b")


@dataclass
class Query:
    original: str
    text: str                                   # corrected + expanded text for the retrievers
    groups: list[tuple[str, frozenset[str]]] = field(default_factory=list)  # (term, alternatives)
    corrections: dict[str, str] = field(default_factory=dict)               # typo -> fixed word


def build_vocabulary(texts: Iterable[str]) -> set[str]:
    """Every (stemmed) content word that occurs in the corpus."""
    vocab: set[str] = set()
    for text in texts:
        vocab.update(content_tokens(text))
    return vocab


def _same_letters(a: str, b: str) -> bool:
    """True for a swap such as 'mcuh' / 'much'."""
    return a != b and len(a) == len(b) and sorted(a) == sorted(b) and a[0] == b[0]


def correct_word(word: str, vocab: set[str], by_letter: dict[str, list[str]]) -> str | None:
    """Closest corpus word for a misspelt one, or None. Uses difflib from the standard library."""
    word = re.sub(r"(.)\1{2,}", r"\1\1", word)             # 'feee' -> 'fee'
    if word in vocab:
        return word
    candidates = by_letter.get(word[0], [])
    for cand in candidates:
        if _same_letters(word, cand):
            return cand
    # the first letter is nearly always right, so only words starting with it are compared
    near = difflib.get_close_matches(word, candidates, n=1, cutoff=0.84)
    if not near:
        return None
    if (near[0].startswith(word) or word.startswith(near[0])) and (len(word) < 6 or abs(len(word) - len(near[0])) >= 2):
        return None             # a word that is only the start of another is a different word: 'pasta' / 'past', 'intern' / 'internet'
    return near[0]


def number_variants(token: str) -> set[str]:
    """'50270' also matches '50,270' (the pages write thousands with a comma)."""
    if token.isdigit() and len(token) >= 4:
        return {token, f"{int(token):,}"}
    return {token}


class QueryPreparer:
    def __init__(self, vocab: set[str]) -> None:
        self.vocab = vocab
        self.by_letter: dict[str, list[str]] = {}
        for w in sorted(vocab):
            if w.isalpha() and len(w) >= 4:
                self.by_letter.setdefault(w[0], []).append(w)

    def prepare(self, question: str) -> Query:
        words = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?%?|[a-z]+", normalise(question))
        fixed: list[str] = []
        corrections: dict[str, str] = {}
        for raw in words:
            if raw in ABBREVIATIONS:
                fixed.append(ABBREVIATIONS[raw])
                continue
            word = stem(raw)
            if raw.isalpha() and len(raw) >= 4 and raw not in STOPWORDS and word not in self.vocab:
                better = correct_word(raw, self.vocab, self.by_letter) or correct_word(word, self.vocab, self.by_letter)
                if better and better != word:
                    corrections[raw] = better
                    raw = better
            fixed.append(raw)
        text = " ".join(fixed)
        extra = [add for pattern, add in PHRASES.items() if re.search(pattern, text)]
        extra += [" ".join(SYNONYMS[t]) for t in content_tokens(text) if t in SYNONYMS]
        search_text = " ".join([text, *extra])
        groups: list[tuple[str, frozenset[str]]] = []
        # "for a 19 year old" / "aged 19": the number matters, the words around it do not
        scored_text = AGE_PHRASE.sub(lambda m: m.group(1) or m.group(2), text)
        for token in dict.fromkeys(content_tokens(scored_text)):          # keeps order, drops repeats
            alternatives = set(number_variants(token))
            for syn in SYNONYMS.get(token, []):
                alternatives.update(content_tokens(syn))
            groups.append((token, frozenset(alternatives)))
        return Query(question, search_text, groups, corrections)
