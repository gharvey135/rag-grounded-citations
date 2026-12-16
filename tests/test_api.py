from fastapi.testclient import TestClient

from ragcite.api import create_app
from ragcite.generate import ExtractiveGenerator


def _client(qa, token=""):
    qa.generator = ExtractiveGenerator(qa.retriever.idf)
    return TestClient(create_app(qa=qa, api_token=token))


def test_ask_returns_highlightable_citations(qa):
    c = _client(qa)
    r = c.post("/api/ask", json={"question": "How long must incident footage be preserved?", "as_of": "2026-12-01"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered"
    cite = body["claims"][0]["citations"][0]
    doc = c.get(f"/api/documents/{cite['doc_id']}").json()
    assert doc["text"][cite["start"] : cite["end"]] == cite["snippet"]
    assert doc["status"] == "active"


def test_refusal_over_http(qa):
    r = _client(qa).post("/api/ask", json={"question": "What is the parking validation policy?", "as_of": "2026-12-01"})
    body = r.json()
    assert body["status"] == "refused" and body["closest_sources"]


def test_index_page_and_health(qa):
    c = _client(qa)
    assert c.get("/healthz").json() == {"ok": True}
    page = c.get("/")
    assert page.status_code == 200 and "/api/ask" in page.text


def test_token_required_when_configured(qa):
    c = _client(qa, token="test-token")
    q = {"question": "What time is last call?"}
    assert c.post("/api/ask", json=q).status_code == 401
    assert c.post("/api/ask", json=q, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.post("/api/ask", json=q, headers={"Authorization": "Bearer test-token"}).status_code == 200
    assert c.get("/healthz").status_code == 200


def test_unknown_document_404(qa):
    assert _client(qa).get("/api/documents/nope").status_code == 404


def test_question_validation(qa):
    assert _client(qa).post("/api/ask", json={"question": ""}).status_code == 422
