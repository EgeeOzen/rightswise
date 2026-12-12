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
]
OUT = Path(__file__).resolve().parents[1] / "data" / "docs"


class _Text(HTMLParser):
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "tr", "div", "br"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCK or tag in {"td", "th"}:
            self.parts.append(" " if tag in {"td", "th"} else "\n")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def fetch(slug: str) -> tuple[str, str]:
    url = f"https://www.gov.uk/api/content/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "rightswise"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    details = data.get("details", {})
    chunks: list[str] = []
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
        (OUT / f"{slug}.txt").write_text(header + body, encoding="utf-8")
        print(f"saved {slug}: {len(body)} chars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
