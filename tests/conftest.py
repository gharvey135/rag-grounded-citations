from datetime import date

import pytest

from ragcite.generate import ScriptedGenerator
from ragcite.ingest import load_corpus
from ragcite.pipeline import DEFAULT_CORPUS, HandbookQA

AS_OF = date(2026, 12, 1)


@pytest.fixture(scope="session")
def docs():
    return load_corpus(DEFAULT_CORPUS)


@pytest.fixture(scope="session")
def qa(docs):
    return HandbookQA(docs, generator=ScriptedGenerator("INSUFFICIENT_CONTEXT"))


def quote_tag(qa, doc_id: str, quote: str) -> str:
    text = qa.doc_by_id[doc_id].text
    s = text.index(quote)
    return f"[{doc_id}:{s}-{s + len(quote)}]"
