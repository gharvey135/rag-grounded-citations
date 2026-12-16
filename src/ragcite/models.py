"""Plain data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date


@dataclass(frozen=True)
class Document:
    doc_id: str
    policy_id: str
    title: str
    version: int
    effective_date: date
    text: str  # body text; every offset in the system points into this string
    source_path: str = ""
    owner: str = ""


@dataclass(frozen=True)
class Span:
    """A sentence-sized, citable region of a document: doc.text[start:end]."""

    doc_id: str
    start: int
    end: int
    text: str
    heading_path: tuple[str, ...] = ()
    quarantined: bool = False  # looks like an instruction aimed at an AI model

    @property
    def tag(self) -> str:
        return f"[{self.doc_id}:{self.start}-{self.end}]"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str
    heading_path: tuple[str, ...]
    spans: tuple[Span, ...]


@dataclass
class Citation:
    doc_id: str
    start: int
    end: int
    title: str = ""
    heading_path: tuple[str, ...] = ()
    effective_date: str = ""
    snippet: str = ""


@dataclass
class Claim:
    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class DroppedClaim:
    text: str
    reason: str


@dataclass
class Answer:
    question: str
    status: str  # "answered" | "refused"
    answer_text: str
    claims: list[Claim] = field(default_factory=list)
    dropped: list[DroppedClaim] = field(default_factory=list)
    closest_sources: list[Citation] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    as_of: str = ""
    raw_model_output: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
