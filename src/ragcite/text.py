"""Tokenization and sentence splitting used by retrieval, generation and verification."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if then than of to in on at by for from with as is are was were be been
    being it its this that these those there their they them he she his her we our you your i
    do does did can could should would will shall may might must has have had not no
    what when where which who whom why how any all each every some such into over under
    about after before up out so per""".split()
)

NEGATIONS = frozenset({"not", "never", "cannot", "no", "nor", "without"})

_TOKEN_RE = re.compile(r"[a-z0-9]+(?::[0-9]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")


def stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3 and not tok.endswith("ss"):
            return tok[: -len(suf)]
    return tok


def tokens(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN_RE.findall(text.lower())]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS and stem(t) not in STOPWORDS]


def numbers(text: str) -> set[str]:
    """Numeric facts: '1:30', '500', '72'. Commas in numbers are ignored."""
    return set(re.findall(r"\d+(?::\d+)?", text.replace(",", "")))


def has_negation(text: str) -> bool:
    low = text.lower()
    # Fixed phrases that read as limits, not negations.
    for phrase in ("no later than", "no more than", "no less than", "not later than"):
        low = low.replace(phrase, " ")
    return any(t in NEGATIONS for t in re.findall(r"[a-z']+", low.replace("n't", " not")))


def split_sentences(text: str, base: int = 0) -> list[tuple[int, int]]:
    """Return (start, end) offsets of sentences in text, shifted by base. Whitespace trimmed."""
    out: list[tuple[int, int]] = []
    pos = 0
    pieces = _SENT_SPLIT_RE.split(text)
    for piece in pieces:
        idx = text.find(piece, pos)
        if idx < 0:  # pragma: no cover - defensive
            continue
        s, e = idx, idx + len(piece)
        pos = e
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((base + s, base + e))
    return out
