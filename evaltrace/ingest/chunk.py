"""Split a 10-K's text into Items (sections), then into overlapping chunks with stable ids."""
from __future__ import annotations

import re

from ..types import Chunk

# "Item 7." / "ITEM 1A." at the start of a line begins a section
ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[a-c]?)\s*[.:\-\u2014]\s*(.{0,120})$", re.I | re.M)


def split_items(text: str) -> list[tuple[str, str, str]]:
    """Return [(item_key, heading, body)]. Text before the first Item becomes 'cover'.

    10-Ks repeat item headings in the table of contents; keep the longest body per item,
    which is the real section rather than the TOC line.
    """
    marks = list(ITEM_RE.finditer(text))
    if not marks:
        return [("full", "Full text", text)]
    out: dict[str, tuple[str, str]] = {}
    if marks[0].start() > 0:
        out["cover"] = ("Cover", text[: marks[0].start()])
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        key = f"item{m.group(1).lower()}"
        heading = f"Item {m.group(1).upper()}. {m.group(2).strip()}"
        body = text[m.end():end]
        if key not in out or len(body) > len(out[key][1]):
            out[key] = (heading, body)
    return [(k, h, b) for k, (h, b) in out.items()]


def _windows(words: list[str], size: int, overlap: int):
    step = max(size - overlap, 1)
    for start in range(0, max(len(words) - overlap, 1), step):
        yield words[start:start + size]


def chunk_document(doc_id: str, company: str, year: int | None, text: str,
                   chunk_words: int = 220, overlap_words: int = 40,
                   min_words: int = 25) -> list[Chunk]:
    chunks: list[Chunk] = []
    for key, heading, body in split_items(text):
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        words = " ".join(paras).split()
        for i, w in enumerate(_windows(words, chunk_words, overlap_words)):
            if len(w) < min_words and i > 0:
                continue
            chunks.append(Chunk(id=f"{doc_id}#{key}-{i:03d}", doc_id=doc_id, company=company,
                                year=year, section=heading, text=" ".join(w)))
    return chunks
