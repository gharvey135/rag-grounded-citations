"""End-to-end: retrieve -> generate -> verify -> answer object for the UI."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from .chunking import chunk_document
from .embed import Embedder, get_embedder
from .generate import ClaudeGenerator, ExtractiveGenerator, Generator
from .ingest import load_corpus
from .models import Answer, Document, Span
from .retrieve import HybridRetriever
from .verify import Judge, Verifier

REFUSAL_TEXT = "I can't answer that from the handbook."
DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "corpus"


class HandbookQA:
    def __init__(
        self,
        docs: list[Document],
        generator: Generator | None = None,
        embedder: Embedder | None = None,
        judge: Judge | None = None,
        top_k: int = 5,
    ) -> None:
        self.docs = docs
        self.doc_by_id = {d.doc_id: d for d in docs}
        self.chunks = [c for d in docs for c in chunk_document(d)]
        self.retriever = HybridRetriever(docs, self.chunks, embedder or get_embedder())
        self.verifier = Verifier(docs, judge=judge)
        self.top_k = top_k
        self.generator = generator or default_generator(self.retriever.idf)
        self.titles = {d.doc_id: d.title for d in docs}

    @classmethod
    def from_directory(cls, path: str | Path = DEFAULT_CORPUS, **kw) -> "HandbookQA":
        return cls(load_corpus(path), **kw)

    def context_for(self, question: str, as_of: date) -> tuple[list[Span], list[Span], list[str]]:
        """Return (context spans shown to the model, quarantined spans, retrieved doc ids)."""
        hits = self.retriever.search(question, k=self.top_k, as_of=as_of)
        shown, quarantined = [], []
        for h in hits:
            for sp in h.chunk.spans:
                (quarantined if sp.quarantined else shown).append(sp)
        doc_ids = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        return shown, quarantined, doc_ids

    def ask(self, question: str, as_of: date | None = None) -> Answer:
        as_of = as_of or date.today()
        context, quarantined, doc_ids = self.context_for(question, as_of)
        raw = self.generator.generate(question, context, self.titles)
        # Quarantined spans are passed to the verifier so a citation to them is named as such.
        result = self.verifier.verify(raw, context + quarantined, as_of)
        closest = [self.verifier.to_citation(sp) for sp in context[:3]]
        base = dict(
            question=question,
            retrieved_doc_ids=doc_ids,
            as_of=as_of.isoformat(),
            raw_model_output=raw,
            dropped=result.dropped,
        )
        if result.refused_by_model or not result.kept:
            return Answer(status="refused", answer_text=REFUSAL_TEXT, closest_sources=closest, **base)
        text = " ".join(c.text for c in result.kept)
        return Answer(status="answered", answer_text=text, claims=result.kept, **base)


def default_generator(idf: dict[str, float]) -> Generator:
    choice = os.getenv("RAG_GENERATOR", "auto").lower()
    if choice == "claude" or (choice == "auto" and os.getenv("ANTHROPIC_API_KEY")):
        return ClaudeGenerator()
    return ExtractiveGenerator(idf)
