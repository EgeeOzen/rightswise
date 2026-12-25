"""Dates: make answers aware of "today".

Two small jobs, both done with regular expressions and the standard library:
  1. conditions in the text ("if you apply on or before 31 December 2026") are checked
     against today's date, and a note says which one applies now;
  2. rate rows labelled with a period ("April 2026 - 21 and over: £12.71; ...") are
     chosen by period, so the answer uses the row that is in force today.
"""
from __future__ import annotations

import calendar
import re
from datetime import date

from .passages import LIST_JOINER, sentences

MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTH = "|".join(MONTHS)
FULL_DATE = re.compile(rf"\b(\d{{1,2}}) ({_MONTH}) (\d{{4}})\b", re.I)
_CONDITION = re.compile(
    rf"\b(on or before|on or after|before|after|until|by)\s+(\d{{1,2}} (?:{_MONTH}) \d{{4}})\b", re.I)
_PERIOD = re.compile(rf"^(?:from )?({_MONTH}) (\d{{4}})(?: to ({_MONTH}) (\d{{4}}))? - ", re.I)


def fmt(day: date) -> str:
    return f"{day.day} {calendar.month_name[day.month]} {day.year}"


def parse_full_date(text: str) -> date | None:
    """The first real date written as '5 January 2027'. Impossible dates ('31 February 2027',
    year 0) are skipped, never an error: the text may be whatever the user typed."""
    for m in FULL_DATE.finditer(text):
        try:
            return date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
        except ValueError:
            continue
    return None


def _holds(operator: str, limit: date, today: date) -> bool:
    return {"on or before": today <= limit, "on or after": today >= limit, "before": today < limit,
            "after": today > limit, "until": today <= limit, "by": today <= limit}[operator.lower()]


def date_note(passage: str, today: date, asked_about: date | None = None) -> str:
    """A sentence saying which date condition inside the passage applies today.

    Returns "" when the passage has no condition with a full date. If the question itself
    names a date ("I apply on 5 January 2027"), that date is used instead of today."""
    day = asked_about or today
    parts = passage.split(LIST_JOINER) if LIST_JOINER in passage else sentences(passage)
    current = []
    found = False
    for part in parts:
        conditions = _CONDITION.findall(part)
        if not conditions:
            continue
        found = True
        if all(_holds(op, limit, day) for op, d in conditions if (limit := parse_full_date(d))):
            current.append(part.rstrip("."))
    if not found:
        return ""
    when = f"For {fmt(day)}" if asked_about else f"Today is {fmt(today)}"
    if not current:
        return f"{when}: none of the dates mentioned in this answer applies."
    return f"{when}, this applies: {'; '.join(current)}."


# ------------------------------------------------------------------ rate tables
def _month_start(month: str, year: str) -> date:
    return date(int(year), MONTHS[month.lower()], 1)


def _month_end(month: str, year: str) -> date:
    m, y = MONTHS[month.lower()], int(year)
    return date(y, m, calendar.monthrange(y, m)[1])


def row_period(row: str) -> tuple[date, date | None] | None:
    """(first day, last day or None) of a row such as 'April 2025 to March 2026 - ...'."""
    m = _PERIOD.match(row.strip())
    if not m:
        return None
    start = _month_start(m.group(1), m.group(2))
    end = _month_end(m.group(3), m.group(4)) if m.group(3) else None
    return start, end


def pick_period_row(rows: list[str], today: date, question: str) -> tuple[str, str] | None:
    """Choose the row for the period the user asks about, else the one in force today.

    Returns (row, note). A row for a year named in the question wins (e.g. 'April 2027')."""
    dated = [(r, row_period(r)) for r in rows]
    dated = [(r, p) for r, p in dated if p]
    if not dated:
        return None
    named = re.findall(r"\b(20\d\d)\b", question)
    if named:
        for row, (start, end) in dated:
            if any(y in row for y in named):
                return row, _period_note(start, end, today)
    in_force = [(r, p) for r, p in dated if p[0] <= today and (p[1] is None or today <= p[1])]
    if in_force:
        row, (start, end) = max(in_force, key=lambda x: x[1][0])
        return row, _period_note(start, end, today)
    return None


def _period_note(start: date, end: date | None, today: date) -> str:
    if start > today:
        return f"These rates start on {fmt(start)}, which is after today ({fmt(today)}), so they are not in force yet."
    if end is not None and end < today:
        return f"These rates ended on {fmt(end)}; today is {fmt(today)}."
    return f"Today is {fmt(today)}; these are the rates in force now (from {fmt(start)})."


def _age_matches(label: str, age: int) -> bool:
    label = label.lower()
    if m := re.match(r"under (\d+)", label):
        return age < int(m.group(1))
    if m := re.match(r"(\d+) and over", label):
        return age >= int(m.group(1))
    if m := re.match(r"(\d+) to (\d+)", label):
        return int(m.group(1)) <= age <= int(m.group(2))
    return False


def asked_age(question: str) -> int | None:
    """Age mentioned in the question ('for a 21 year old', 'aged 19', '18 yr olds')."""
    m = re.search(r"\b(\d{2})\s*(?:-|\s)?(?:year|yr|y/o)", question, re.I) or re.search(
        r"\baged?\s+(\d{2})\b", question, re.I) or re.search(r"\b(?:i am|i'm|im)\s+(\d{2})\b", question, re.I)
    return int(m.group(1)) if m else None


def slice_rate_row(row: str, question: str) -> str:
    """Keep only the part of an age-banded row that the question is about.

    'April 2026 - 21 and over: £12.71; 18 to 20: £10.85; ...' for a 19 year old becomes
    'April 2026 - 18 to 20: £10.85'. The period label is kept. Other rows are returned as is."""
    label, _, body = row.partition(" - ")
    parts = [p.strip() for p in body.split(";")]
    if not all(re.match(r"(under \d+|\d+ and over|\d+ to \d+|apprentice)\b", p, re.I) for p in parts):
        return row
    if re.search(r"apprentice", question, re.I) and not re.search(r"complet|finish|second year|after the first", question, re.I):
        chosen = [p for p in parts if p.lower().startswith("apprentice")]
    elif (age := asked_age(question)) is not None:
        chosen = [p for p in parts if _age_matches(p, age)]
    elif m := re.search(r"under[ -](\d+)", question, re.I):
        chosen = [p for p in parts if p.lower().startswith(f"under {m.group(1)}")]
    else:
        chosen = []
    return f"{label} - {'; '.join(chosen)}" if chosen else row


_CURRENT_YEAR = re.compile(rf"current tax year is from (\d{{1,2}} (?:{_MONTH}) \d{{4}}) to (\d{{1,2}} (?:{_MONTH}) \d{{4}})", re.I)


def tax_year_note(section_lines: list[str], today: date) -> str:
    """For a rates table whose section says 'The current tax year is from X to Y'."""
    for line in section_lines:
        m = _CURRENT_YEAR.search(line)
        if m:
            start, end = parse_full_date(m.group(1)), parse_full_date(m.group(2))
            if start is None or end is None:
                return ""
            if start <= today <= end:
                return f"These are the rates for the current tax year ({fmt(start)} to {fmt(end)}); today is {fmt(today)}."
            return (f"The page lists {fmt(start)} to {fmt(end)} as the current tax year, which does not include "
                    f"today ({fmt(today)}), so the page may be out of date.")
    return ""


def asked_date(question: str) -> date | None:
    """A full date written in the question, e.g. 'I apply on 5 January 2027'."""
    return parse_full_date(question)
