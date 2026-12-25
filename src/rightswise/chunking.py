"""Load the text corpus and split it into overlapping, line-preserving chunks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    source: str
    text: str
    fetched: str = ""  # date the page was downloaded, from the "Fetched:" header (YYYY-MM-DD)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    source: str
    text: str
    fetched: str = ""
    section_no: int = 0   # which '## ' section of the document this chunk belongs to
    line_start: int = 0   # index of the chunk's first line inside that section

    @property
    def index_text(self) -> str:
        """Text used for retrieval: the title and section help short chunks match."""
        return f"{self.title} | {self.section}\n{self.text}"


def load_documents(directory: str | Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(directory).glob("*.txt")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title, source, fetched, body_start = path.stem, "", "", 0
        for i, line in enumerate(lines):
            if line.startswith("# ") and title == path.stem:
                title = line[2:].strip()
            elif line.startswith("Source:"):
                source = line.split(":", 1)[1].strip()
            elif line.startswith("Fetched:"):
                fetched = line.split(":", 1)[1].strip()
                body_start = i + 1
                break
        docs.append(Document(path.stem, title, source, "\n".join(lines[body_start:]).strip(), fetched))
    if not docs:
        raise FileNotFoundError(f"No .txt documents found in {directory}")
    return docs


def split_sections(text: str) -> list[tuple[str, list[str]]]:
    """Split on '## ' headings; returns (heading, non-empty lines)."""
    sections: list[tuple[str, list[str]]] = []
    heading, lines = "Introduction", []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            if lines:
                sections.append((heading, lines))
            heading, lines = line[3:].strip(), []
        elif line:
            lines.append(line)
    if lines:
        sections.append((heading, lines))
    return sections


def make_chunks(doc: Document, max_words: int = 110, overlap_words: int = 25) -> list[Chunk]:
    """Greedy line packing. Whole lines are kept so tables and bullet lists stay readable."""
    chunks: list[Chunk] = []
    for section_no, (heading, lines) in enumerate(split_sections(doc.text)):
        current: list[str] = []
        count = 0
        for i, line in enumerate(lines):
            words = len(line.split())
            if current and count + words > max_words:
                chunks.append(_new_chunk(doc, heading, current, len(chunks), section_no, i - len(current)))
                current, count = _tail(current, overlap_words)
            current.append(line)
            count += words
        if current:
            chunks.append(_new_chunk(doc, heading, current, len(chunks), section_no, len(lines) - len(current)))
    return chunks


def _tail(lines: list[str], overlap_words: int) -> tuple[list[str], int]:
    kept: list[str] = []
    count = 0
    for line in reversed(lines):
        words = len(line.split())
        if count + words > overlap_words:
            break
        kept.insert(0, line)
        count += words
    return kept, count


def _new_chunk(doc: Document, heading: str, lines: list[str], n: int,
               section_no: int = 0, line_start: int = 0) -> Chunk:
    return Chunk(f"{doc.doc_id}#{n}", doc.doc_id, doc.title, heading, doc.source,
                 "\n".join(lines), doc.fetched, section_no, line_start)


def section_lines(chunks: list[Chunk]) -> dict[tuple[str, int], list[str]]:
    """Rebuild the full line list of every section from its (overlapping) chunks.

    The answerer uses this to read a passage together with the heading or list header
    that may sit in the previous chunk."""
    found: dict[tuple[str, int], dict[int, str]] = {}
    for c in chunks:
        slot = found.setdefault((c.doc_id, c.section_no), {})
        for offset, line in enumerate(c.text.splitlines()):
            slot[c.line_start + offset] = line
    return {key: [lines[i] for i in sorted(lines)] for key, lines in found.items()}


def build_chunks(directory: str | Path, **kwargs) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in load_documents(directory):
        chunks.extend(make_chunks(doc, **kwargs))
    return chunks
