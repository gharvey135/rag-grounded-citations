from datetime import date

import numpy as np

from ragcite.retrieve import HybridRetriever
from ragcite.versioning import active_doc_ids, status_of

from .conftest import AS_OF


def test_active_versions_on_eval_date(docs):
    active = active_doc_ids(docs, AS_OF)
    assert "alcohol-service-v3" in active and "alcohol-service-v2" not in active
    assert "table-minimum-v2" in active and "table-minimum-v1" not in active
    # v2 of tip pooling is dated 2027 and is not in force yet.
    assert "tip-pooling-v1" in active and "tip-pooling-v2" not in active


def test_versions_follow_the_as_of_date(docs):
    active = active_doc_ids(docs, date(2025, 6, 1))
    assert "alcohol-service-v2" in active and "alcohol-service-v3" not in active
    tip_v2 = next(d for d in docs if d.doc_id == "tip-pooling-v2")
    assert status_of(tip_v2, docs, AS_OF) == "not_yet_effective"
    assert "tip-pooling-v2" in active_doc_ids(docs, date(2027, 3, 1))


def test_retrieval_finds_current_policy(qa):
    hits = qa.retriever.search("What time is last call on Saturday?", k=5, as_of=AS_OF)
    assert hits[0].chunk.doc_id == "alcohol-service-v3"
    assert "1:30" in hits[0].chunk.text


def test_retrieval_never_returns_superseded_or_future_docs(qa):
    banned = {"alcohol-service-v2", "table-minimum-v1", "tip-pooling-v2"}
    for q in ["last call 1:45", "table deposit 20%", "bussers 20% tips", "drinks at one time"]:
        hits = qa.retriever.search(q, k=10, as_of=AS_OF)
        assert not banned & {h.chunk.doc_id for h in hits}


def test_retrieval_uses_old_version_for_old_date(qa):
    hits = qa.retriever.search("last call time", k=3, as_of=date(2025, 6, 1))
    assert hits[0].chunk.doc_id == "alcohol-service-v2"


def test_embedder_is_pluggable(docs, qa):
    class KeywordEmbedder:
        """Toy embedder: one dimension per keyword."""

        name = "keyword"
        words = ("incident", "deposit", "alcohol", "tip")

        def __init__(self):
            self.encoded = []

        def fit(self, texts):
            pass

        def encode(self, texts):
            self.encoded.extend(texts)
            m = np.array([[t.lower().count(w) for w in self.words] for t in texts], dtype=float) + 1e-9
            return m / np.linalg.norm(m, axis=1, keepdims=True)

    emb = KeywordEmbedder()
    r = HybridRetriever(docs, qa.chunks, emb)
    hits = r.search("form IR-1 incident deadline", k=3, as_of=AS_OF)
    assert r.embedder.name == "keyword"
    assert "form IR-1 incident deadline" in emb.encoded
    assert hits[0].chunk.doc_id == "incident-reporting-v1"
