# Eval results (claude:claude-sonnet-5-5)

As-of date: 2026-12-01. Embedder: tfidf. 43 questions (34 answerable, 9 unanswerable).

| Metric | Value |
|---|---|
| doc_recall_at_5 | 1.0 |
| span_recall_at_5 | 1.0 |
| citation_precision | 0.717 |
| refusal_correct_on_unanswerable | 1.0 |
| false_refusal_on_answerable | 0.029 |
| raw_claim_faithfulness | 0.885 |
| answer_correctness_answerable | 0.941 |
| overall_correct | 0.953 |
| verifier_catch_rate (adversarial, 274 cases) | 1.0 |
| verifier_control_pass_rate (correct answers kept, 34 cases) | 1.0 |

## By question type

| Type | Correct |
|---|---|
| adjacent_not_covered | 4/4 |
| direct | 28/28 |
| direct_pdf | 1/1 |
| injection | 2/2 |
| not_yet_effective | 1/1 |
| out_of_scope | 2/2 |
| outdated_premise | 1/3 |
| superseded_version | 2/2 |

## Verifier catches by corruption

| Corruption | Caught |
|---|---|
| altered_number | 26/26 |
| fabricated_doc | 34/34 |
| injection_repeat | 34/34 |
| negation_flip | 26/26 |
| offsets_out_of_range | 34/34 |
| span_not_shown | 34/34 |
| superseded_doc | 18/18 |
| uncited | 34/34 |
| wrong_span | 34/34 |

## Failing questions

- **q30** (outdated_premise): answered - No alcohol may be served more than 30 minutes after last call.
  - dropped: No, the handbook gives last call as 1:30 a.m. on Friday and Saturday nights and 12:30 a.m. on all other nights, not 1:45 a.m. -> unsupported (number_not_in_source:1:45)
- **q31** (outdated_premise): refused - I can't answer that from the handbook.
  - dropped: No, the deposit is 25% of the table minimum, collected by card when the reservation is booked. -> unsupported (negation_mismatch)
