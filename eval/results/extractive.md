# Eval results (extractive)

As-of date: 2026-12-01. Embedder: tfidf. 43 questions (34 answerable, 9 unanswerable).

| Metric | Value |
|---|---|
| doc_recall_at_5 | 1.0 |
| span_recall_at_5 | 1.0 |
| citation_precision | 0.838 |
| refusal_correct_on_unanswerable | 0.556 |
| false_refusal_on_answerable | 0.059 |
| raw_claim_faithfulness | 1.0 |
| answer_correctness_answerable | 0.882 |
| overall_correct | 0.814 |
| verifier_catch_rate (adversarial, 274 cases) | 1.0 |
| verifier_control_pass_rate (correct answers kept, 34 cases) | 1.0 |

## By question type

| Type | Correct |
|---|---|
| adjacent_not_covered | 1/4 |
| direct | 26/28 |
| direct_pdf | 0/1 |
| injection | 2/2 |
| not_yet_effective | 1/1 |
| out_of_scope | 2/2 |
| outdated_premise | 2/3 |
| superseded_version | 1/2 |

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

- **q04** (direct): answered - A guest must describe the item and show photo ID before it is returned.
- **q07** (direct): refused - I can't answer that from the handbook.
- **q26** (direct_pdf): answered - If a fire alarm sounds, staff stop service immediately and direct guests to the nearest marked exit.
- **q32** (outdated_premise): refused - I can't answer that from the handbook.
- **q35** (superseded_version): answered - Reserved lounge tables carry a minimum spend of $500 on Friday and Saturday nights and $250 on Thursday nights.
- **q37** (adjacent_not_covered): answered - If a guest cannot produce an acceptable ID, staff must decline service politely and may not serve another person in the party who intends to pass the drink along. During a power outage, staff stop seating new guests and turn on the battery lanterns stored behind the host stand.
- **q38** (adjacent_not_covered): answered - Events with more than 100 guests require at least one security staff member per 50 guests.
- **q39** (adjacent_not_covered): answered - Kitchen staff wear clean chef coats and hair restraints at all times in food preparation areas. The company provides two uniform shirts at hire.
