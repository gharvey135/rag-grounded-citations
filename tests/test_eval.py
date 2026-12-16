"""Runs the full eval in CI. Thresholds sit just below the committed numbers so a regression fails the build."""

import pytest

from ragcite.evaluate import load_questions, run_adversarial, run_qa, summarize_qa
from ragcite.generate import ExtractiveGenerator


@pytest.fixture(scope="module")
def results(qa):
    original = qa.generator
    qa.generator = ExtractiveGenerator(qa.retriever.idf)
    try:
        qs = load_questions(qa)
        yield qs, summarize_qa(run_qa(qa, qs)), run_adversarial(qa, qs)
    finally:
        qa.generator = original


def test_eval_set_shape(results):
    qs, _, _ = results
    assert len(qs) >= 40
    types = {q.type for q in qs}
    assert {"superseded_version", "not_yet_effective", "adjacent_not_covered", "injection", "outdated_premise"} <= types
    assert sum(not q.answerable for q in qs) >= 8


def test_retrieval_recall(results):
    _, s, _ = results
    assert s["doc_recall_at_5"] >= 0.95
    assert s["span_recall_at_5"] >= 0.95


def test_verifier_catches_every_scripted_corruption(results):
    _, _, adv = results
    assert adv["catch_rate"] == 1.0, adv["misses"]
    assert adv["control_pass_rate"] == 1.0, adv["misses"]
    assert adv["cases"] >= 200


def test_end_to_end_quality_floor(results):
    _, s, _ = results
    assert s["raw_claim_faithfulness"] == 1.0
    assert s["citation_precision"] >= 0.8
    assert s["answer_correctness_answerable"] >= 0.85
    assert s["refusal_correct_on_unanswerable"] >= 0.5
