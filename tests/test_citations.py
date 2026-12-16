from ragcite.citations import is_refusal, parse_answer


def test_single_claim_single_tag():
    claims = parse_answer("Last call is 1:30 a.m. on Saturday [alcohol-service-v3:10-50].")
    assert len(claims) == 1
    assert claims[0].tags == [("alcohol-service-v3", 10, 50)]
    assert claims[0].text == "Last call is 1:30 a.m. on Saturday."


def test_tag_after_period_and_multiple_claims():
    claims = parse_answer("First fact. [a-v1:0-10] Second fact. [b-v2:5-9][c-v1:1-4]")
    assert [c.text for c in claims] == ["First fact.", "Second fact."]
    assert claims[1].tags == [("b-v2", 5, 9), ("c-v1", 1, 4)]


def test_grouped_tags_in_one_bracket():
    claims = parse_answer("Fact [a-v1:0-10; b-v1:3-8].")
    assert claims[0].tags == [("a-v1", 0, 10), ("b-v1", 3, 8)]


def test_uncited_sentences_are_their_own_claims():
    claims = parse_answer("Uncited opener. Cited fact [a-v1:0-10]. Trailing uncited claim.")
    assert [(c.text, bool(c.tags)) for c in claims] == [
        ("Uncited opener.", False),
        ("Cited fact.", True),
        ("Trailing uncited claim.", False),
    ]


def test_non_citation_brackets_are_text():
    claims = parse_answer("Use form [IR-1] for incidents [incident-reporting-v1:1-40].")
    assert claims[0].tags == [("incident-reporting-v1", 1, 40)]
    assert "[IR-1]" in claims[0].text


def test_refusal_sentinel():
    assert is_refusal("INSUFFICIENT_CONTEXT")
    assert not is_refusal("Last call is 1:30.")
