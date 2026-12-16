"""Structure-aware chunking that keeps heading paths and exact character offsets.

Invariant (tested): for every chunk and span, doc.text[start:end] == text.
"""

from __future__ import annotations

import re

from .models import Chunk, Document, Span
from .safety import looks_like_injection
from .text import split_sentences

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _sections(doc: Document):
    """Yield (heading_path, start, end) for each run of body lines under one heading."""
    path: list[tuple[int, str]] = []
    sec_start: int | None = None
    sec_end = 0
    offset = 0
    for line in doc.text.splitlines(keepends=True):
        stripped = line.rstrip("\n")
        m = _HEADING_RE.match(stripped)
        if m:
            if sec_start is not None:
                yield tuple(h for _, h in path), sec_start, sec_end
                sec_start = None
            level = len(m.group(1))
            path = [(lv, h) for lv, h in path if lv < level] + [(level, m.group(2))]
        elif stripped.strip():
            if sec_start is None:
                sec_start = offset + (len(stripped) - len(stripped.lstrip()))
            sec_end = offset + len(stripped.rstrip())
        offset += len(line)
    if sec_start is not None:
        yield tuple(h for _, h in path), sec_start, sec_end


def sentence_spans(doc: Document, start: int, end: int, heading_path=()) -> list[Span]:
    spans: list[Span] = []
    region = doc.text[start:end]
    # Split on blank lines / line breaks first so list items and PDF lines stay separate.
    line_off = 0
    for line in region.splitlines(keepends=True):
        for s, e in split_sentences(line.rstrip("\n"), base=start + line_off):
            text = doc.text[s:e]
            spans.append(
                Span(doc.doc_id, s, e, text, tuple(heading_path), looks_like_injection(text))
            )
        line_off += len(line)
    return spans


def chunk_document(doc: Document, max_chars: int = 600) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading_path, s, e in _sections(doc):
        spans = sentence_spans(doc, s, e, heading_path)
        group: list[Span] = []
        for sp in spans:
            if group and sp.end - group[0].start > max_chars:
                chunks.append(_mk_chunk(doc, len(chunks), heading_path, group))
                group = []
            group.append(sp)
        if group:
            chunks.append(_mk_chunk(doc, len(chunks), heading_path, group))
    return chunks


def _mk_chunk(doc: Document, n: int, heading_path, group: list[Span]) -> Chunk:
    s, e = group[0].start, group[-1].end
    return Chunk(
        chunk_id=f"{doc.doc_id}#{n}",
        doc_id=doc.doc_id,
        start=s,
        end=e,
        text=doc.text[s:e],
        heading_path=tuple(heading_path),
        spans=tuple(group),
    )
