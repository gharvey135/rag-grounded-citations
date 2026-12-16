"""Load handbook documents from markdown (with front matter) and PDF."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from .models import Document

REQUIRED = ("doc_id", "policy_id", "title", "version", "effective_date")


def _parse_front_matter(raw: str, path: Path) -> tuple[dict[str, str], str]:
    if not raw.startswith("---\n"):
        raise ValueError(f"{path}: missing front matter")
    end = raw.index("\n---\n", 4)
    meta: dict[str, str] = {}
    for line in raw[4:end].splitlines():
        if line.strip():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return meta, raw[end + len("\n---\n") :]


def _make(meta: dict[str, str], body: str, path: Path) -> Document:
    missing = [k for k in REQUIRED if not meta.get(k)]
    if missing:
        raise ValueError(f"{path}: missing metadata {missing}")
    return Document(
        doc_id=meta["doc_id"],
        policy_id=meta["policy_id"],
        title=meta["title"],
        version=int(meta["version"]),
        effective_date=date.fromisoformat(meta["effective_date"]),
        text=body,
        source_path=str(path),
        owner=meta.get("owner", ""),
    )


def load_markdown(path: Path) -> Document:
    meta, body = _parse_front_matter(path.read_text(encoding="utf-8"), path)
    return _make(meta, body, path)


def load_pdf(path: Path) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    info = reader.metadata or {}
    meta = {
        "doc_id": str(info.get("/DocId", path.stem)),
        "policy_id": str(info.get("/PolicyId", path.stem)),
        "title": str(info.get("/Title", path.stem)),
        "version": str(info.get("/Version", "1")),
        "effective_date": str(info.get("/EffectiveDate", "")),
        "owner": str(info.get("/Owner", "")),
    }
    body = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)
    return _make(meta, body + "\n", path)


def load_corpus(directory: str | Path) -> list[Document]:
    directory = Path(directory)
    docs: list[Document] = []
    for path in sorted(directory.iterdir()):
        if path.suffix == ".md":
            docs.append(load_markdown(path))
        elif path.suffix == ".pdf":
            docs.append(load_pdf(path))
    ids = [d.doc_id for d in docs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate doc_id(s): {sorted(dupes)}")
    return docs
