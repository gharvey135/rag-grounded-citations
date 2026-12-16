"""Pluggable dense embedders.

Default: TF-IDF vectors (scikit-learn). No model download, no API key, deterministic,
fast enough for CI. Optional: a sentence-transformers model, installed with
`pip install -e ".[st]"` and selected with RAG_EMBEDDER=st.
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised row vectors."""
        ...


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        from .text import tokens

        self._vec = TfidfVectorizer(
            tokenizer=tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2),
            sublinear_tf=True,
        )

    def fit(self, texts: list[str]) -> None:
        self._vec.fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        m = self._vec.transform(texts).toarray()
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms


class SentenceTransformerEmbedder:  # pragma: no cover - optional heavy dependency
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True))


def get_embedder(kind: str | None = None) -> Embedder:
    kind = (kind or os.getenv("RAG_EMBEDDER", "tfidf")).lower()
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind in {"st", "sentence-transformers"}:
        return SentenceTransformerEmbedder(os.getenv("RAG_ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    raise ValueError(f"unknown embedder {kind!r}")
