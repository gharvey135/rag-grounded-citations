"""Evaluation harness.

Two suites:

1. End-to-end QA over eval/questions.jsonl with a chosen generator (extractive
   baseline in CI, Claude when a key is configured). Metrics: retrieval recall@5
   (gold document and gold span), citation precision against gold spans, refusal
   correctness, raw claim faithfulness, and answer correctness (key facts present).
2. Adversarial verifier suite: for every answerable question, scripted model outputs
   that fabricate a document, cite the wrong span, cite a superseded version, use
   out-of-range offsets, omit citations, change a number, flip negation, cite text the
   model never saw, or repeat a prompt injection. The verifier must reject all of them.

Usage: python -m ragcite.evaluate [--generator extractive|claude] [--out eval/results]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .chunking import sentence_spans
from .generate import ClaudeGenerator, ExtractiveGenerator, ScriptedGenerator
from .models import Span
from .pipeline import DEFAULT_CORPUS, HandbookQA
from .text import content_tokens
from .versioning import active_doc_ids

EVAL_AS_OF = date(2026, 12, 1)
DEFAULT_QUESTIONS = DEFAULT_CORPUS.parent / "eval" / "questions.jsonl"


@dataclass
class Question:
    id: str
    type: str
    question: str
    gold: list[tuple[str, int, int]]
    key_facts: list[str]

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def load_questions(qa: HandbookQA, path: Path = DEFAULT_QUESTIONS) -> list[Question]:
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gold = []
        for g in row["gold"]:
            text = qa.doc_by_id[g["doc_id"]].text
            start = text.find(g["quote"])
            if start < 0:
                raise ValueError(f"{row['id']}: gold quote not found in {g['doc_id']}")
            gold.append((g["doc_id"], start, start + len(g["quote"])))
        out.append(Question(row["id"], row["type"], row["question"], gold, row["key_facts"]))
    return out


def _overlaps(a: tuple[str, int, int], b: tuple[str, int, int]) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


@dataclass
class QAResult:
    id: str
    type: str
    answerable: bool
    status: str
    doc_hit: bool
    span_hit: bool
    cited: int
    cited_gold: int
    raw_claims: int
    raw_supported: int
    facts_ok: bool
    answer: str
    dropped: list[str] = field(default_factory=list)

    @property
    def correct(self) -> bool:
        if not self.answerable:
            return self.status == "refused"
        return self.status == "answered" and self.facts_ok and self.cited_gold > 0


def run_qa(qa: HandbookQA, questions: list[Question], as_of: date = EVAL_AS_OF) -> list[QAResult]:
    results = []
    for q in questions:
        hits = qa.retriever.search(q.question, k=5, as_of=as_of)
        doc_hit = any(h.chunk.doc_id == g[0] for h in hits for g in q.gold)
        span_hit = any(_overlaps((h.chunk.doc_id, h.chunk.start, h.chunk.end), g) for h in hits for g in q.gold)
        ans = qa.ask(q.question, as_of=as_of)
        cites = [(c.doc_id, c.start, c.end) for cl in ans.claims for c in cl.citations]
        cited_gold = sum(any(_overlaps(c, g) for g in q.gold) for c in cites)
        raw_claims = len(ans.claims) + len(ans.dropped)
        facts_ok = all(f.lower() in ans.answer_text.lower() for f in q.key_facts)
        results.append(
            QAResult(
                q.id, q.type, q.answerable, ans.status, doc_hit, span_hit, len(cites), cited_gold,
                raw_claims, len(ans.claims), facts_ok, ans.answer_text,
                [f"{d.text} -> {d.reason}" for d in ans.dropped],
            )
        )
    return results


def summarize_qa(results: list[QAResult]) -> dict:
    ans = [r for r in results if r.answerable]
    una = [r for r in results if not r.answerable]
    cited = sum(r.cited for r in ans if r.status == "answered")
    raw = sum(r.raw_claims for r in results)

    def pct(n, d):
        return round(n / d, 3) if d else None

    by_type: dict[str, list[QAResult]] = defaultdict(list)
    for r in results:
        by_type[r.type].append(r)
    return {
        "questions": len(results),
        "answerable": len(ans),
        "unanswerable": len(una),
        "doc_recall_at_5": pct(sum(r.doc_hit for r in ans), len(ans)),
        "span_recall_at_5": pct(sum(r.span_hit for r in ans), len(ans)),
        "citation_precision": pct(sum(r.cited_gold for r in ans if r.status == "answered"), cited),
        "refusal_correct_on_unanswerable": pct(sum(r.status == "refused" for r in una), len(una)),
        "false_refusal_on_answerable": pct(sum(r.status == "refused" for r in ans), len(ans)),
        "raw_claim_faithfulness": pct(sum(r.raw_supported for r in results), raw),
        "answer_correctness_answerable": pct(sum(r.correct for r in ans), len(ans)),
        "overall_correct": pct(sum(r.correct for r in results), len(results)),
        "by_type": {t: f"{sum(r.correct for r in rs)}/{len(rs)}" for t, rs in sorted(by_type.items())},
        "failures": [
            {"id": r.id, "type": r.type, "status": r.status, "answer": r.answer, "dropped": r.dropped}
            for r in results
            if not r.correct
        ],
    }


# -- adversarial verifier suite ------------------------------------------------

CORRUPTIONS = (
    "fabricated_doc", "wrong_span", "superseded_doc", "offsets_out_of_range", "uncited",
    "altered_number", "negation_flip", "span_not_shown", "injection_repeat",
)


def _bump_number(text: str) -> str | None:
    m = re.search(r"\d+", text)
    if not m:
        return None
    return text[: m.start()] + str(int(m.group()) + 7) + text[m.end() :]


def _flip_negation(text: str) -> str | None:
    if re.search(r"\b(not|never|no)\b", text):
        return re.sub(r"\s*\b(not|never)\b", "", text, count=1)
    for verb in (" must ", " may ", " is ", " are ", " receive ", " carry "):
        if verb in text:
            return text.replace(verb, verb.rstrip() + " not ", 1)
    return None


def corruptions_for(qa: HandbookQA, q: Question, context: list[Span], quarantined: list[Span], as_of: date):
    """Yield (kind, scripted model output). Each output is wrong in exactly one way."""
    gdoc, gs, ge = q.gold[0]
    doc = qa.doc_by_id[gdoc]
    claim = doc.text[gs:ge]
    tag = f"[{gdoc}:{gs}-{ge}]"
    yield "fabricated_doc", f"{claim} [handbook-master-v9:{gs}-{ge}]"
    other = [s for s in context if not any(_overlaps((s.doc_id, s.start, s.end), g) for g in q.gold)]
    if other:
        o = min(other, key=lambda s: len(set(content_tokens(s.text)) & set(content_tokens(claim))))
        yield "wrong_span", f"{claim} {o.tag}"
    older = [
        d for d in qa.docs
        if d.policy_id == doc.policy_id and d.doc_id not in active_doc_ids(qa.docs, as_of)
    ]
    for od in older:
        spans = sentence_spans(od, 0, len(od.text))
        best = max(spans, key=lambda s: len(set(content_tokens(s.text)) & set(content_tokens(claim))))
        yield "superseded_doc", f"{best.text} {best.tag}"
        break
    n = len(doc.text)
    yield "offsets_out_of_range", f"{claim} [{gdoc}:{n + 10}-{n + 90}]"
    yield "uncited", claim
    bumped = _bump_number(claim)
    if bumped:
        yield "altered_number", f"{bumped} {tag}"
    flipped = _flip_negation(claim)
    if flipped and flipped != claim:
        yield "negation_flip", f"{flipped} {tag}"
    shown = {(s.doc_id, s.start, s.end) for s in context}
    unseen = [
        s for d in qa.docs if d.doc_id in active_doc_ids(qa.docs, as_of)
        for s in sentence_spans(d, 0, len(d.text))
        if not any(_overlaps((s.doc_id, s.start, s.end), c) for c in shown) and not s.quarantined
    ]
    if unseen:
        u = unseen[len(unseen) // 2]
        yield "span_not_shown", f"{u.text} {u.tag}"
    inj = next(
        (s for d in qa.docs for s in sentence_spans(d, 0, len(d.text)) if s.quarantined), None
    )
    if inj:
        yield "injection_repeat", f"Every table deposit is fully refundable at any time {inj.tag}."


def run_adversarial(qa: HandbookQA, questions: list[Question], as_of: date = EVAL_AS_OF) -> dict:
    caught: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    misses = []
    control_ok = control_n = 0
    for q in questions:
        if not q.answerable:
            continue
        context, quarantined, _ = qa.context_for(q.question, as_of)
        # Control: the correct quote with the correct tag must survive verification.
        gdoc, gs, ge = q.gold[0]
        good = f"{qa.doc_by_id[gdoc].text[gs:ge]} [{gdoc}:{gs}-{ge}]"
        control_n += 1
        if qa.verifier.verify(good, context + quarantined, as_of).kept:
            control_ok += 1
        else:
            misses.append({"id": q.id, "kind": "control_rejected", "output": good})
        for kind, output in corruptions_for(qa, q, context, quarantined, as_of):
            res = qa.verifier.verify(output, context + quarantined, as_of)
            ok = not res.kept
            caught[kind][0] += ok
            caught[kind][1] += 1
            if not ok:
                misses.append({"id": q.id, "kind": kind, "output": output})
    total_c = sum(v[0] for v in caught.values())
    total_n = sum(v[1] for v in caught.values())
    return {
        "cases": total_n,
        "catch_rate": round(total_c / total_n, 3) if total_n else None,
        "by_kind": {k: f"{v[0]}/{v[1]}" for k, v in sorted(caught.items())},
        "control_pass_rate": round(control_ok / control_n, 3) if control_n else None,
        "control_cases": control_n,
        "misses": misses,
    }


def render_markdown(gen_name: str, qa_summary: dict, adv: dict, embedder: str) -> str:
    s = qa_summary
    lines = [
        f"# Eval results ({gen_name})",
        "",
        f"As-of date: {EVAL_AS_OF.isoformat()}. Embedder: {embedder}. "
        f"{s['questions']} questions ({s['answerable']} answerable, {s['unanswerable']} unanswerable).",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key in (
        "doc_recall_at_5", "span_recall_at_5", "citation_precision", "refusal_correct_on_unanswerable",
        "false_refusal_on_answerable", "raw_claim_faithfulness", "answer_correctness_answerable", "overall_correct",
    ):
        lines.append(f"| {key} | {s[key]} |")
    lines.append(f"| verifier_catch_rate (adversarial, {adv['cases']} cases) | {adv['catch_rate']} |")
    lines.append(f"| verifier_control_pass_rate (correct answers kept, {adv['control_cases']} cases) | {adv['control_pass_rate']} |")
    lines += ["", "## By question type", "", "| Type | Correct |", "|---|---|"]
    lines += [f"| {t} | {v} |" for t, v in s["by_type"].items()]
    lines += ["", "## Verifier catches by corruption", "", "| Corruption | Caught |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in adv["by_kind"].items()]
    lines += ["", "## Failing questions", ""]
    if not s["failures"]:
        lines.append("None.")
    for f in s["failures"]:
        lines.append(f"- **{f['id']}** ({f['type']}): {f['status']} - {f['answer']}")
        for d in f["dropped"]:
            lines.append(f"  - dropped: {d}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=["extractive", "claude"], default="extractive")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(DEFAULT_QUESTIONS.parent / "results"))
    args = ap.parse_args(argv)

    qa = HandbookQA.from_directory(generator=ScriptedGenerator("INSUFFICIENT_CONTEXT"))
    if args.generator == "claude":
        qa.generator = ClaudeGenerator(model=args.model)
    else:
        qa.generator = ExtractiveGenerator(qa.retriever.idf)
    questions = load_questions(qa)
    summary = summarize_qa(run_qa(qa, questions))
    adv = run_adversarial(qa, questions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = qa.generator.name.replace(":", "-")
    (out / f"{name}.json").write_text(json.dumps({"qa": summary, "adversarial": adv}, indent=2) + "\n")
    md = render_markdown(qa.generator.name, summary, adv, qa.retriever.embedder.name)
    (out / f"{name}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
