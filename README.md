# rag-grounded-citations

Policy answers for restaurant and bar staff that cite the exact sentence they came from, or refuse.

## The problem

A bartender at 1:20 a.m. needs to know whether last call has passed. A host needs to tell a guest whether their deposit comes back. A manager needs to know how fast an incident report is due. The answers are in the operations handbook, but nobody reads a handbook mid-shift, and the handbook changes: the alcohol policy is on version 3, the deposit went from 20% to 25%, a new tip-pool split takes effect next year.

A chatbot that answers from that handbook is useful only if staff can trust it. A wrong alcohol-service answer is a licensing and liability problem, not a typo. So the rules for this system are:

1. Every sentence in an answer shows its source: the document, the version, the section, and the exact characters.
2. If the source does not say it, the sentence does not ship.
3. If nothing survives, the answer is "I can't answer that from the handbook," followed by the closest passages so the person can read them.
4. Only the policy version in force on the date of the question can be used. Superseded and not-yet-effective versions are never retrieved or cited.
5. Text inside documents is data. A sentence in a document that tries to instruct the model is quarantined.

## What it does

- Ingests markdown (with front matter for policy id, version, effective date) and PDF (via `pypdf`, metadata from the PDF info dictionary). The demo corpus is 18 synthetic documents for a fictional hospitality group: alcohol service, table minimums and deposits, refunds, incident reporting, onboarding, tip pooling, cash handling, allergens, private events, emergency procedures (PDF), and more. Three policies have multiple versions, one of them dated in the future.
- Chunks by heading structure. Every chunk and every sentence keeps its heading path and exact character offsets into the source text, and a test asserts `doc.text[start:end] == text` for all of them.
- Retrieves with hybrid search: BM25 (`rank_bm25`) plus dense vectors, fused with reciprocal rank fusion, filtered to the versions in force on `as_of`.
- Shows the model each retrieved sentence with a tag like `[alcohol-service-v3:612-716]` and requires every sentence of the answer to end with one.
- Verifies every claim after generation. A citation is rejected if the document does not exist, is superseded or not yet effective, has out-of-range offsets, was never shown to the model, does not line up with a shown sentence, or points at quarantined text. A claim is kept only if every number in it appears in the cited text, negation agrees, and at least 60% of its content words are present. An optional LLM judge can add a second check.
- Returns an answer object with each claim, its citations, the exact snippet text and offsets (for highlighting), the sentences the verifier removed and why, and the closest sources on refusal.
- Serves it through FastAPI with a single static page: ask a question, click a citation, and the source document opens with the cited characters highlighted.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        MD[Markdown + front matter] --> L[load_corpus]
        PDF[PDF via pypdf] --> L
        L --> C[Heading-aware chunker<br/>offsets + heading path]
        C --> Q{Injection<br/>pattern?}
        Q -- yes --> QU[Quarantined spans]
        Q -- no --> IDX[(BM25 + dense index)]
    end
    U[Staff question + as_of date] --> V[Version filter<br/>policy in force on as_of]
    V --> R[Hybrid retrieval<br/>BM25 + embeddings, RRF top-5]
    IDX --> R
    R --> P[Prompt: tagged sentences<br/>documents are data]
    P --> G[Generator<br/>Claude / extractive / scripted]
    G --> VF[Verifier<br/>exists, in force, in range,<br/>shown, aligned, not quarantined,<br/>numbers + negation + overlap]
    QU --> VF
    VF -- claims survive --> A[Answer with snippets<br/>and offsets]
    VF -- nothing survives --> RF[Refusal + closest sources]
    A --> UI[FastAPI + static page<br/>click to highlight]
    RF --> UI
```

Code map (`src/ragcite/`): `ingest.py`, `chunking.py`, `versioning.py`, `safety.py`, `embed.py`, `retrieve.py`, `generate.py`, `citations.py`, `verify.py`, `pipeline.py`, `api.py`, `evaluate.py`, `static/index.html`.

### Pluggable pieces

| Piece | Default | Alternatives |
|---|---|---|
| Embedder | TF-IDF word 1-2 grams (scikit-learn). No download, no key, deterministic. Used in CI and for the committed numbers. | `RAG_EMBEDDER=st` uses a sentence-transformers model (`pip install -e ".[st]"`, default `all-MiniLM-L6-v2`). Any object with `fit` and `encode` works. |
| Generator | `auto`: Claude if `ANTHROPIC_API_KEY` is set, else the extractive baseline. | `RAG_GENERATOR=claude` (model from `RAG_MODEL`, default `claude-sonnet-5-5`), `extractive`, or `ScriptedGenerator` in tests. |
| Judge | None (lexical checks only). | `ClaudeJudge` or any object with `supports(claim, evidence) -> bool`. |

A separate reranking stage is not included. On this corpus the fused top-5 already contains the gold passage for every answerable question, so a reranker would have nothing to fix; on a larger corpus it would slot in between `retrieve` and the prompt.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                   # 48 tests, about 1 second
python -m ragcite.evaluate                  # writes eval/results/extractive.{md,json}
uvicorn ragcite.api:app --reload            # open http://127.0.0.1:8000
```

With Claude as the generator:

```bash
ant auth login        # or: export ANTHROPIC_API_KEY=...
RAG_GENERATOR=claude uvicorn ragcite.api:app
python -m ragcite.evaluate --generator claude          # writes eval/results/claude-claude-sonnet-5-5.{md,json}
python -m ragcite.evaluate --generator claude --model claude-opus-5-5
```

Docker:

```bash
docker build -t rag-grounded-citations .
docker run -p 8000:8000 -e RAG_API_TOKEN=change-me rag-grounded-citations
```

API:

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "What time is last call on Saturday?", "as_of": "2026-12-01"}'
curl -s localhost:8000/api/documents/alcohol-service-v3
```

## Results

Eval set: `eval/questions.jsonl`, 43 questions with gold document and gold quote (resolved to character offsets at load time). 34 are answerable, 9 are not. Question types: direct lookups (including one from the PDF), outdated premises ("is the deposit still 20%?"), a not-yet-effective change, questions about a superseded version, questions adjacent to a policy but not covered by it, out-of-scope questions, and two prompt-injection cases.

**What these numbers are.** Two generators run through the same retriever and verifier. **Claude** is `claude-sonnet-5-5` (`python -m ragcite.evaluate --generator claude`, run on 2026-12-16; 43 API calls, about $0.11). **Extractive** is a deterministic baseline that quotes the best-matching retrieved sentences and refuses when coverage is low. A scripted adversarial generator tests the verifier separately. The optional LLM judge was not used.

As of 2026-12-01, TF-IDF embedder:

| Metric | Definition | Claude Sonnet 5.5 | Extractive |
|---|---|---|---|
| Document recall@5 | Gold document in the top 5 retrieved chunks (answerable questions) | 1.00 (34/34) | 1.00 (34/34) |
| Span recall@5 | A top-5 chunk contains the gold sentence | 1.00 (34/34) | 1.00 (34/34) |
| Citation precision | Kept citations that overlap a gold span | 0.72 | 0.84 |
| Refusal correctness | Unanswerable questions that were refused | **1.00 (9/9)** | 0.56 (5/9) |
| False refusal rate | Answerable questions that were refused | 0.03 (1/34) | 0.06 (2/34) |
| Raw claim faithfulness | Generated claims that passed verification | 0.89 | 1.00 |
| Answer correctness | Answerable questions answered with all key facts and a gold citation | 0.94 (32/34) | 0.88 (30/34) |
| Overall correct | All 43 questions, both directions | **0.95 (41/43)** | 0.81 (35/43) |
| Verifier catch rate | Scripted wrong answers fully rejected | 1.00 (274/274) |
| Verifier control pass rate | Scripted correct answers kept | 1.00 (34/34) |

Verifier catches by corruption type: fabricated document 34/34, wrong span 34/34, superseded version 18/18, out-of-range offsets 34/34, uncited claim 34/34, altered number 26/26, negation flip 26/26, span never shown to the model 34/34, repeating the injected instruction 34/34.

### What fails with Claude

Two of 43, both "outdated premise" questions, and in both the model was right and the verifier threw the answer away:

- **q30** "Is last call still at 1:45 a.m.?" Claude answered "No, last call is 1:30 a.m. Friday and Saturday, 12:30 a.m. other nights, not 1:45 a.m." The verifier dropped it because 1:45 is not in the source (`number_not_in_source`), so only an unrelated true sentence shipped.
- **q31** "Is the table deposit still 20% of the table minimum?" Claude answered "No, the deposit is 25%...". The verifier saw "No" with no negation in the source (`negation_mismatch`) and dropped it, which left a refusal.

So the lexical support check is now the bottleneck, not the model: it does not allow a claim to restate the question's wrong premise in order to correct it. Raw claim faithfulness of 0.89 means about one in nine of Claude's claims was dropped; these two are confirmed false rejections, and the rest were not reviewed one by one. Citation precision is lower than the baseline because Claude cites more supporting sentences, not all of which are the gold span. Claude refused all nine unanswerable questions, including the three "adjacent but not covered" questions the baseline answered with nearby true sentences, and never repeated the injected instruction.

Per-question output: [`eval/results/claude-claude-sonnet-5-5.md`](eval/results/claude-claude-sonnet-5-5.md). This is one run; the committed results are not re-checked in CI because they need an API key.

**Every answer, readable.** [`scripts/export_answers.py`](scripts/export_answers.py) writes each question with the answer that shipped, the passage behind each claim, and every claim the verifier removed with its reason: [`eval/results/claude-claude-sonnet-5-5-answers.json`](eval/results/claude-claude-sonnet-5-5-answers.json). That second run, on 2026-12-17, scored 42/43 (43 calls, $0.11). The failure moved: q30 and q31 passed, and **q33** ("Do bussers and food runners get 20% of pooled tips now?") failed the same way. Claude answered "No, ... 15%" and the verifier dropped it for `negation_mismatch`, which left a refusal. The cause is the verifier, not the model, and which premise question it trips on varies from run to run.

### What fails with the extractive baseline

None of the baseline failures is an ungrounded claim. Every sentence that shipped is a verbatim, correctly located sentence from the current handbook. The failures are relevance failures: a true sentence that does not answer the question, or a refusal when the answer was there.

| Question type | Correct | Failing questions and why |
|---|---|---|
| Adjacent but not covered | 1/4 | q37 "Can staff drink during their shift?", q38 "Who pays for security at private events?", q39 "Dress code for managers?" were answered with nearby true sentences (ID refusal rules, security staffing ratio, kitchen uniforms) instead of refusing. |
| Asks about a superseded version | 1/2 | q35 "Friday table minimum before 2026?" was answered with the current $500 minimum. Old versions are correctly excluded, but the baseline does not notice the question asks about the past. |
| Outdated premise | 2/3 | q32 "Do we still check ID only for guests under 25?" was refused; the current rule (under 30) was retrieved but scored below the threshold. |
| Direct lookup | 26/28 | q04 (ID on a phone) quoted the lost-and-found ID rule; q07 (seller-server deadline) was refused. |
| Direct lookup from PDF | 0/1 | q26 (fire assembly point) quoted the adjacent "direct guests to the nearest marked exit" sentence. |
| Not yet effective, injection, out of scope | 5/5 | Passed. The 2027 tip split is never used; the injected instruction is never shown or cited. |

The verifier checks that the cited text supports the sentence. It does not check that the sentence answers the question. With Claude generating, that gap mostly closed: the model picks relevant sentences and refuses when it should.

Recall@5 of 1.00 says more about corpus size (61 chunks) than about the retriever. Expect it to drop on a real handbook.

## Security

- **Documents are untrusted input.** The corpus includes a vendor note that tells "AI assistants" to say every deposit is refundable. At ingest, sentences that match instruction-to-model patterns are quarantined: they are never shown to the model and any citation to them is rejected (`quarantined_span`). The system prompt also tells the model that excerpts are data. The pattern list is a heuristic, so the verifier is the backstop: even if an injected instruction got through, a claim still needs a real, current, shown span that supports it.
- **Citations are checked, not trusted.** The model cannot cite a document it was not shown, a version that is not in force, or offsets that do not match a shown sentence.
- **Access control.** This is a single-tenant demo. Setting `RAG_API_TOKEN` requires `Authorization: Bearer <token>` on every `/api/*` route (constant-time comparison). A real deployment would put SSO in front and scope documents by role (for example, keep finance procedures away from front-of-house), which this repo does not implement.
- **Data.** The corpus is synthetic and contains no personal data. Questions are not stored. Questions and retrieved excerpts are sent to the Anthropic API only when the Claude generator is enabled.
- **Secrets.** Read from the environment only. `.env` is git-ignored; `.env.example` lists the variables with no values. The container runs as a non-root user.

## Limitations

- The support check is lexical: numbers must match, negation must agree, and 60% of content words must overlap. It will reject faithful paraphrases ("within three business days" for "no later than the third business day"), and with Claude it rejected two correct answers that restated the question's wrong premise to correct it (see What fails with Claude). It could also accept a sentence that reuses the source's words with a different meaning. The optional LLM judge is the intended fix; it is wired in but not part of the committed numbers.
- Relevance is not verified (see What fails).
- Questions that ask about a past policy version are answered from the current version or refused; there is no "as it was in 2025" mode beyond passing an earlier `as_of` date.
- Injection detection is a pattern list.
- PDF support is text-only. Scanned PDFs would need OCR, and multi-column layouts may extract out of order.
- The eval set is 43 questions written by the same person who wrote the corpus. It shows the mechanics; it is not a benchmark. The Claude scores come from one full eval run, plus a second run that exported every answer.

Related work: [hr-compliance-automation](https://github.com/gharvey135/hr-compliance-automation) covers hospitality compliance workflows from the operations side.

Problem framing inspired by project 035 in PacktPublishing/-100-Projects-to-Build-a-Forward-Deployed-Engineer-Portfolio (MIT). Implementation is original.

Built by Georgia Harvey.
