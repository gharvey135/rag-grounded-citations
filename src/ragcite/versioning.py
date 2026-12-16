"""Pick the policy version in force on a given date.

Each policy family (policy_id) may have several versions. On any date exactly one is
in force: the one with the latest effective_date that is not in the future. Older
versions are superseded; future-dated versions are not yet effective. Neither may be
retrieved or cited.
"""

from __future__ import annotations

from datetime import date

from .models import Document


def active_doc_ids(docs: list[Document], as_of: date) -> set[str]:
    best: dict[str, Document] = {}
    for d in docs:
        if d.effective_date > as_of:
            continue
        cur = best.get(d.policy_id)
        if cur is None or (d.effective_date, d.version) > (cur.effective_date, cur.version):
            best[d.policy_id] = d
    return {d.doc_id for d in best.values()}


def status_of(doc: Document, docs: list[Document], as_of: date) -> str:
    if doc.effective_date > as_of:
        return "not_yet_effective"
    return "active" if doc.doc_id in active_doc_ids(docs, as_of) else "superseded"
