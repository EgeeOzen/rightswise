"""Download a small corpus of GOV.UK guidance pages (Open Government Licence v3.0).

Usage: python scripts/fetch_docs.py
Pages are saved as plain text in data/docs/ with their source URL and fetch date.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

PAGES = [
    # Visas
    "student-visa",
    "graduate-visa",
    "skilled-worker-visa",
    # Work rights
    "income-tax-rates",
    "national-minimum-wage-rates",
    "holiday-entitlement-rights",
    "statutory-sick-pay",
    "workplace-pensions",
    "redundancy-your-rights",
    # Right to work (employee-facing)
    "prove-right-to-work",
    "evisa/view-evisa-get-share-code-prove-immigration-status",
    # Healthcare and immigration
    "healthcare-immigration-application",
    # Working for yourself and tax
    "working-for-yourself",
    "national-insurance",
    "self-assessment-tax-returns",
]
# Output file names for slugs that contain '/' (default: '/' replaced by '-').
FILENAMES = {"evisa/view-evisa-get-share-code-prove-immigration-status": "evisa-share-code"}
OUT = Path(__file__).resolve().parents[1] / "data" / "docs"


class _Text(HTMLParser):
    """HTML to plain text. Tables become one line per row ('Row label: column: value; ...')
    so that a value stays next to the heading it belongs to."""

    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "tr", "div", "br"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.rows: list[list[str]] | None = None  # set while inside a <table>
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.rows.append([])
        elif tag in {"td", "th"} and self.rows is not None:
            self.cell = []
        elif tag in self.BLOCK and self.rows is None:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.rows is not None and self.cell is not None:
            self.rows[-1].append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            self.cell = None
        elif tag == "table" and self.rows is not None:
            self.parts.append("\n" + self._table_text(self.rows) + "\n")
            self.rows = None
        elif tag in self.BLOCK and self.rows is None:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        elif self.rows is None:
            self.parts.append(data)

    @staticmethod
    def _table_text(rows: list[list[str]]) -> str:
        rows = [r for r in rows if any(r)]
        if len(rows) < 2:
            return "\n".join(" | ".join(r) for r in rows)
        header, lines = rows[0], []
        for row in rows[1:]:
            label, rest = row[0], row[1:]
            pairs = [f"{h}: {v}" if h else v for h, v in zip(header[1:], rest) if v]
            lines.append(f"{label} - " + "; ".join(pairs) if pairs else label)
        return "\n".join(lines)


def html_to_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def fetch(slug: str) -> tuple[str, str]:
    """Fetch a page. A slug 'guide/part' selects one part of a multi-part guide
    (the content API redirects such slugs to the whole guide)."""
    base, _, part_slug = slug.partition("/")
    url = f"https://www.gov.uk/api/content/{base}"
    req = urllib.request.Request(url, headers={"User-Agent": "rightswise"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    details = data.get("details", {})
    chunks: list[str] = []
    if part_slug:
        match = [p for p in details.get("parts", []) if p.get("slug") == part_slug]
        if not match:
            raise ValueError(f"part {part_slug!r} not found in guide {base!r}")
        part = match[0]
        return part["title"], html_to_text(part["body"])
    if "parts" in details:
        for part in details["parts"]:
            chunks.append(f"## {part['title']}\n{html_to_text(part['body'])}")
    elif "body" in details:
        chunks.append(html_to_text(details["body"]))
    return data.get("title", slug), "\n\n".join(chunks)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    for slug in PAGES:
        title, body = fetch(slug)
        header = (
            f"# {title}\nSource: https://www.gov.uk/{slug}\n"
            f"Licence: Open Government Licence v3.0\nFetched: {today}\n\n"
        )
        name = FILENAMES.get(slug, slug.replace("/", "-"))
        if not body.strip():
            raise ValueError(f"{slug}: empty body")
        (OUT / f"{name}.txt").write_text(header + body, encoding="utf-8")
        print(f"saved {slug}: {len(body)} chars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
