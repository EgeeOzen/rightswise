"""Passages: turn the lines of a page section into complete, self-explanatory units.

A GOV.UK list is stored as a header line ending in ':' followed by one short line per item.
A unit keeps the header and its items together, so an answer is never a bare bullet such as
"be self-employed" without the "You cannot:" above it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LIST_JOINER = " | "          # header | item | item ; the web page turns this into a bullet list
MAX_ITEMS = 12



@dataclass(frozen=True)
class Unit:
    text: str          # what is shown to the user
    context: str       # nearest sub-heading above it: used for scoring, not shown
    kind: str          # "paragraph", "list" or "row"
    index: int         # position of its first line inside the section
    end: int           # position after its last line


def is_row(line: str) -> bool:
    """A table row written on one line: 'Label - column: value; column: value'."""
    return (" - " in line and ":" in line and not line.endswith((".", ":"))
            and not line[:1].islower())          # lower-case lines are list items


def is_subheading(line: str) -> bool:
    """Title-like line without closing punctuation, e.g. 'How long you can stay'."""
    return (line[:1].isupper() and len(line.split()) <= 18 and not line.endswith((".", ":", ";", ",", "?", "!"))
            and not is_row(line))


def _is_item(line: str, upper_items: bool) -> bool:
    if line.endswith(":") or is_row(line):
        return False
    if not line[:1].isupper():
        return True                               # 'work in most jobs', '2 years if ...', '£937'
    return upper_items and not line.endswith(".") and len(line.split()) <= 20


def split_units(lines: list[str]) -> list[Unit]:
    """Group the lines of one section into units (lists keep their header)."""
    units: list[Unit] = []
    context = ""
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.endswith(":"):
            j = i + 1
            upper_items = j < n and lines[j][:1].isupper()
            items = []
            while j < n and _is_item(lines[j], upper_items):
                items.append(lines[j])
                j += 1
            if items:
                shown = items[:MAX_ITEMS]
                text = LIST_JOINER.join([line, *shown])
                if len(items) > MAX_ITEMS:
                    text += LIST_JOINER + f"(and {len(items) - MAX_ITEMS} more on the page)"
                units.append(Unit(text, context, "list", i, j))
                i = j
                continue
            i += 1                                  # a header with nothing under it is not an answer
        elif is_row(line):
            units.append(Unit(line, context, "row", i, i + 1))
            i += 1
        elif is_subheading(line):
            context = line
            i += 1
        elif not line[:1].isupper() and not line[:1].isdigit() and not line[:1] in "£$":
            # list items with no header line of their own: keep them under the sub-heading above
            j = i
            while j < n and _is_item(lines[j], False):
                j += 1
            if context and i > 0 and lines[i - 1] == context:
                units.append(Unit(LIST_JOINER.join([context + ":", *lines[i:j]]), context, "list", i - 1, j))
            i = j
        else:
            units.append(Unit(line, context, "paragraph", i, i + 1))
            i += 1
    return units


def sentences(text: str) -> list[str]:
    """Split a paragraph into sentences (good enough for GOV.UK prose)."""
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z£‘'\"(])", text) if s]


def drop_repeated_sentences(parts: list[str]) -> list[str]:
    """Remove sentences that already appeared in an earlier part of the answer."""
    seen: set[str] = set()
    out = []
    for part in parts:
        if LIST_JOINER in part:                 # lists are kept whole
            out.append(part)
            continue
        kept = [s for s in sentences(part) if s.lower() not in seen]
        seen.update(s.lower() for s in kept)
        if kept:
            out.append(" ".join(kept))
    return out
