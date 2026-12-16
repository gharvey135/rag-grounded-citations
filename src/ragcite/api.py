"""FastAPI service: POST /api/ask, GET /api/documents/{doc_id}, and a static UI at /."""

from __future__ import annotations

import hmac
import os
from datetime import date
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .pipeline import DEFAULT_CORPUS, HandbookQA
from .versioning import status_of

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    as_of: date | None = None


def create_app(qa: HandbookQA | None = None, api_token: str | None = None) -> FastAPI:
    app = FastAPI(title="Handbook answers with verified citations")
    state = {"qa": qa}
    token = api_token if api_token is not None else os.getenv("RAG_API_TOKEN", "")

    def get_qa() -> HandbookQA:
        if state["qa"] is None:
            state["qa"] = HandbookQA.from_directory(os.getenv("RAG_CORPUS_DIR") or DEFAULT_CORPUS)
        return state["qa"]

    def require_token(authorization: str = Header(default="")) -> None:
        if not token:
            return
        supplied = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="missing or invalid bearer token")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.post("/api/ask", dependencies=[Depends(require_token)])
    def ask(req: AskRequest) -> dict:
        return get_qa().ask(req.question, as_of=req.as_of).to_dict()

    @app.get("/api/documents/{doc_id}", dependencies=[Depends(require_token)])
    def document(doc_id: str, as_of: date | None = None) -> dict:
        q = get_qa()
        doc = q.doc_by_id.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="unknown document")
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "version": doc.version,
            "effective_date": doc.effective_date.isoformat(),
            "status": status_of(doc, q.docs, as_of or date.today()),
            "text": doc.text,
        }

    return app


app = create_app()
