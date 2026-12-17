"""Write every eval question with the answer it got, its citations and any dropped claims.

The eval in ragcite.evaluate reports scores; this writes what a reader can check by
eye: the question, what the system said, which passages it cited, and what the
verifier removed and why.

Usage: python scripts/export_answers.py [--generator claude|extractive] [--out eval/results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragcite.evaluate import EVAL_AS_OF, DEFAULT_QUESTIONS, load_questions
from ragcite.generate import ClaudeGenerator, ExtractiveGenerator, ScriptedGenerator
from ragcite.pipeline import HandbookQA


def _overlaps(c, g) -> bool:
    return c[0] == g[0] and c[1] < g[2] and g[1] < c[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=["extractive", "claude"], default="claude")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(DEFAULT_QUESTIONS.parent / "results"))
    args = ap.parse_args(argv)

    qa = HandbookQA.from_directory(generator=ScriptedGenerator("INSUFFICIENT_CONTEXT"))
    qa.generator = ClaudeGenerator(model=args.model) if args.generator == "claude" else ExtractiveGenerator(qa.retriever.idf)
    rows = []
    for q in load_questions(qa):
        ans = qa.ask(q.question, as_of=EVAL_AS_OF)
        cites = []
        for cl in ans.claims:
            for c in cl.citations:
                gold = any(_overlaps((c.doc_id, c.start, c.end), g) for g in q.gold)
                cites.append({"claim": cl.text, "doc": c.title or c.doc_id, "section": " > ".join(c.heading_path),
                              "effective": c.effective_date, "quote": c.snippet, "matches_gold": gold})
        facts_ok = all(f.lower() in ans.answer_text.lower() for f in q.key_facts)
        cited_gold = any(c["matches_gold"] for c in cites)
        correct = (ans.status == "refused") if not q.answerable else (ans.status == "answered" and facts_ok and cited_gold)
        rows.append({
            "id": q.id, "type": q.type, "question": q.question, "answerable": q.answerable,
            "status": ans.status, "answer": ans.answer_text, "correct": correct,
            "citations": cites, "dropped": [{"text": d.text, "reason": d.reason} for d in ans.dropped],
            "closest_sources": [c.title or c.doc_id for c in ans.closest_sources] if ans.status == "refused" else [],
        })
    name = qa.generator.name.replace(":", "-")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}-answers.json"
    path.write_text(json.dumps({"generator": qa.generator.name, "as_of": EVAL_AS_OF.isoformat(), "answers": rows}, indent=2) + "\n")
    ok = sum(r["correct"] for r in rows)
    print(f"{qa.generator.name}: {ok}/{len(rows)} correct -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
