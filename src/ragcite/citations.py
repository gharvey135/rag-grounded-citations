"""Parse a model answer into claims, each with the citation tags that follow it.

Format the model is asked to produce:

    Last call is 1:30 a.m. on Fridays [alcohol-service-v3:812-905].

A bracket may hold several tags separated by ';' or ',', or tags may be repeated:
[a:1-9; b:20-40] or [a:1-9][b:20-40]. A sentence with no tag after it is an
uncited claim. Brackets that do not contain citation tags are left as text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import split_sentences

REFUSAL_SENTINEL = "INSUFFICIENT_CONTEXT"

_TAG_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+):(\d+)\s*-\s*(\d+)\s*$")
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")


@dataclass
class ParsedClaim:
    text: str
    tags: list[tuple[str, int, int]] = field(default_factory=list)


def parse_tag_group(inner: str) -> list[tuple[str, int, int]] | None:
    parts = re.split(r"[;,]", inner)
    out = []
    for p in parts:
        m = _TAG_RE.match(p)
        if not m:
            return None
        out.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return out


def parse_answer(answer: str) -> list[ParsedClaim]:
    claims: list[ParsedClaim] = []
    cursor = 0
    pending_text = ""
    pending_tags: list[tuple[str, int, int]] = []

    def flush_text(segment: str) -> None:
        nonlocal pending_text
        pending_text += segment

    def close_claim() -> None:
        nonlocal pending_text, pending_tags
        sents = [pending_text[s:e] for s, e in split_sentences(pending_text)]
        sents = [s for s in sents if _has_words(s)]
        if sents:
            # Earlier sentences in the segment carry no tag of their own.
            for s in sents[:-1]:
                claims.append(ParsedClaim(_clean(s), []))
            claims.append(ParsedClaim(_clean(sents[-1]), pending_tags))
        elif pending_tags and claims:
            claims[-1].tags.extend(pending_tags)
        pending_text, pending_tags = "", []

    for m in _BRACKET_RE.finditer(answer):
        tags = parse_tag_group(m.group(1))
        if tags is None:
            continue
        between = answer[cursor : m.start()]
        if pending_tags and _has_words(between):
            close_claim()
        flush_text(between)
        pending_tags.extend(tags)
        cursor = m.end()
    tail = answer[cursor:]
    if pending_tags:
        # A trailing period after the tag belongs to the same claim.
        if _has_words(tail):
            close_claim()
            flush_text(tail)
            close_claim()
        else:
            close_claim()
    else:
        flush_text(tail)
        close_claim()
    return claims


def _has_words(s: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", s))


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().rstrip(".").strip() + "."


def is_refusal(answer: str) -> bool:
    return REFUSAL_SENTINEL in answer
