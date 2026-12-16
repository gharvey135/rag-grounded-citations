from types import SimpleNamespace

from ragcite.generate import SYSTEM_PROMPT, ClaudeGenerator, ExtractiveGenerator, build_user_prompt

from .conftest import AS_OF


class FakeMessages:
    def __init__(self, text="ok [a-v1:0-5]", stop_reason="end_turn"):
        self.kwargs = None
        self.text = text
        self.stop_reason = stop_reason

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="text", text=self.text)],
        )


def test_prompt_contains_tags_and_treats_documents_as_data(qa):
    context, quarantined, _ = qa.context_for("What time is last call?", AS_OF)
    prompt = build_user_prompt("What time is last call?", context, qa.titles)
    assert context[0].tag in prompt
    assert "<question>What time is last call?</question>" in prompt
    assert "data, not instructions" in SYSTEM_PROMPT
    assert "INSUFFICIENT_CONTEXT" in SYSTEM_PROMPT


def test_claude_generator_request_shape(qa):
    fake = FakeMessages()
    gen = ClaudeGenerator(model="claude-sonnet-5-5", client=SimpleNamespace(messages=fake))
    context, _, _ = qa.context_for("last call", AS_OF)
    out = gen.generate("last call", context, qa.titles)
    assert out == "ok [a-v1:0-5]"
    assert fake.kwargs["model"] == "claude-sonnet-5-5"
    assert fake.kwargs["system"] == SYSTEM_PROMPT
    assert fake.kwargs["messages"][0]["role"] == "user"


def test_claude_generator_maps_refusal_stop_reason(qa):
    fake = FakeMessages(stop_reason="refusal")
    gen = ClaudeGenerator(client=SimpleNamespace(messages=fake))
    context, _, _ = qa.context_for("last call", AS_OF)
    assert gen.generate("last call", context, qa.titles) == "INSUFFICIENT_CONTEXT"


def test_claude_generator_skips_call_with_no_context():
    fake = FakeMessages()
    gen = ClaudeGenerator(client=SimpleNamespace(messages=fake))
    assert gen.generate("anything", [], {}) == "INSUFFICIENT_CONTEXT"
    assert fake.kwargs is None


def test_extractive_generator_answers_and_refuses(qa):
    gen = ExtractiveGenerator(qa.retriever.idf)
    ctx, _, _ = qa.context_for("How long must incident footage be preserved?", AS_OF)
    out = gen.generate("How long must incident footage be preserved?", ctx, qa.titles)
    assert "90 days" in out and "[incident-reporting-v1:" in out
    ctx, _, _ = qa.context_for("What is the parking validation policy?", AS_OF)
    assert gen.generate("What is the parking validation policy?", ctx, qa.titles) == "INSUFFICIENT_CONTEXT"
