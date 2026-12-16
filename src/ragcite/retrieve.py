"""Hybrid retrieval: BM25 + dense embeddings, fused with reciprocal rank fusion.

Version filtering happens here: only chunks from the policy version in force on
`as_of` are eligible, so superseded and not-yet-effective text never reaches the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
from rank_bm25 import BM25Okapi

from .embed import Embedder, TfidfEmbedder
from .models import Chunk, Document
from .text import content_tokens
from .versioning import active_doc_ids


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int
    dense_rank: int


class HybridRetriever:
    def __init__(
        self,
        docs: list[Document],
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
    ) -> None:
        self.docs = docs
        self.doc_by_id = {d.doc_id: d for d in docs}
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        index_texts = [self._index_text(c) for c in chunks]
        self._tok = [content_tokens(t) for t in index_texts]
        self._bm25 = BM25Okapi(self._tok)
        self.embedder = embedder or TfidfEmbedder()
        self.embedder.fit(index_texts)
        self._dense = self.embedder.encode(index_texts)
        n = len(self._tok)
        df: dict[str, int] = {}
        for toks in self._tok:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}

    def _index_text(self, c: Chunk) -> str:
        title = self.doc_by_id[c.doc_id].title
        return " ".join([title, *c.heading_path, c.text])

    def search(self, query: str, k: int = 5, as_of: date | None = None) -> list[Hit]:
        as_of = as_of or date.today()
        allowed = active_doc_ids(self.docs, as_of)
        mask = np.array([c.doc_id in allowed for c in self.chunks])
        if not mask.any():
            return []
        bm = np.asarray(self._bm25.get_scores(content_tokens(query)), dtype=float)
        dn = self._dense @ self.embedder.encode([query])[0]
        bm[~mask] = -np.inf
        dn[~mask] = -np.inf
        bm_rank = _ranks(bm)
        dn_rank = _ranks(dn)
        fused = 1.0 / (self.rrf_k + bm_rank) + self.dense_weight / (self.rrf_k + dn_rank)
        fused[~mask] = -np.inf
        order = np.argsort(-fused, kind="stable")[:k]
        return [
            Hit(self.chunks[i], float(fused[i]), int(bm_rank[i]), int(dn_rank[i]))
            for i in order
            if mask[i]
        ]


def _ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks.astype(float)
