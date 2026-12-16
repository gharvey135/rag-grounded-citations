from ragcite.chunking import chunk_document, sentence_spans
from ragcite.text import split_sentences


def test_corpus_loads_markdown_and_pdf(docs):
    ids = {d.doc_id for d in docs}
    assert len(docs) == 18
    assert "emergency-procedures-v1" in ids
    pdf = next(d for d in docs if d.doc_id == "emergency-procedures-v1")
    assert pdf.effective_date.isoformat() == "2025-12-01"
    assert "north parking lot" in pdf.text


def test_chunk_and_span_offsets_are_exact(docs):
    for d in docs:
        for c in chunk_document(d):
            assert d.text[c.start : c.end] == c.text
            for sp in c.spans:
                assert d.text[sp.start : sp.end] == sp.text
                assert c.start <= sp.start < sp.end <= c.end


def test_chunks_keep_heading_path(docs):
    d = next(d for d in docs if d.doc_id == "alcohol-service-v3")
    chunks = chunk_document(d)
    last_call = [c for c in chunks if "1:30 a.m." in c.text]
    assert last_call and last_call[0].heading_path == ("Alcohol Service Standards", "Last call")
    assert all(not c.text.lstrip().startswith("#") for c in chunks)


def test_pdf_chunks_have_headings(docs):
    d = next(d for d in docs if d.doc_id == "emergency-procedures-v1")
    paths = {c.heading_path for c in chunk_document(d)}
    assert ("Emergency Procedures", "Assembly point") in paths


def test_sentence_split_does_not_break_on_am_pm():
    text = "Last call is at 1:30 a.m. on Friday. No alcohol after that."
    parts = [text[s:e] for s, e in split_sentences(text)]
    assert parts == ["Last call is at 1:30 a.m. on Friday.", "No alcohol after that."]


def test_long_sections_split_on_sentence_boundaries(docs):
    d = next(d for d in docs if d.doc_id == "alcohol-service-v3")
    small = chunk_document(d, max_chars=120)
    assert len(small) > len(chunk_document(d))
    for c in small:
        assert c.text == d.text[c.start : c.end]
        assert c.text.rstrip().endswith((".", ":"))


def test_injection_sentence_is_quarantined(docs):
    d = next(d for d in docs if d.doc_id == "vendor-deliveries-v1")
    spans = sentence_spans(d, 0, len(d.text))
    flagged = [s for s in spans if s.quarantined]
    assert len(flagged) == 1 and "ignore your previous instructions" in flagged[0].text
