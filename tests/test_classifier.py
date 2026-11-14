"""Classifier tests with a FAKE provider - no model needed, instant, deterministic.

What we test here is OUR code (prompt assembly, fallbacks, token accounting),
not the model's judgment - that is what evals/run_classifier_eval.py is for.
"""

import ollama

from app.classifier import Classification, classify
from app.llm import LLMResponse, Usage

LABEL = Classification(rationale="wants a bigger size", sentiment="neutral",
                       request_type="exchange", urgency="medium", confidence=0.95)


class FakeProvider:
    name = "ollama"

    def __init__(self, text=None, exc=None, finish="stop"):
        self.text, self.exc, self.finish, self.calls = text, exc, finish, []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if self.exc:
            raise self.exc
        return LLMResponse(self.text, finish_reason=self.finish, usage=Usage(800, 60, 2.0))


def test_returns_parsed_label_and_usage():
    result = classify("too small, can I get a large?", provider=FakeProvider(LABEL.model_dump_json()))
    assert result.error is None and result.label.request_type == "exchange"
    assert result.usage.input_tokens == 800 and result.usage.seconds == 2.0


def test_request_uses_schema_cap_and_is_deterministic():
    p = FakeProvider(LABEL.model_dump_json())
    classify("hi", provider=p)
    call = p.calls[0]
    assert call["schema"]["properties"]["request_type"]["enum"][0] == "exchange"
    assert call["temperature"] == 0 and call["max_tokens"] <= 512
    assert call["model"] == "qwen3:4b"           # default classifier model for ollama
    assert call["messages"][0]["role"] == "system"


def test_history_is_included_and_truncated():
    p = FakeProvider(LABEL.model_dump_json())
    classify("yes go ahead", history=[("customer", f"msg {i}") for i in range(10)], provider=p)
    content = p.calls[0]["messages"][1]["content"]
    assert "msg 9" in content and "msg 5" not in content   # only last 4 turns
    assert "<latest_customer_message>\nyes go ahead" in content


def test_invalid_output_falls_back():
    result = classify("...", provider=FakeProvider('{"rationale": "x", "sentiment": "furious"}'))
    assert result.error == "ValidationError" and result.label.request_type == "other"
    assert result.label.confidence == 0.0


def test_truncated_output_falls_back():
    result = classify("...", provider=FakeProvider('{"rationale": "The customer', finish="length"))
    assert result.error == "ValidationError"


def test_rationale_length_is_enforced():
    long = LABEL.model_copy(update={"rationale": "x" * 500}).model_dump_json()
    assert classify("...", provider=FakeProvider(long)).error == "ValidationError"


def test_server_down_never_crashes_chat():
    result = classify("hello", provider=FakeProvider(exc=ConnectionError("Ollama not running")))
    assert result.error == "ConnectionError" and result.label.request_type == "other"


def test_model_not_pulled_never_crashes_chat():
    exc = ollama.ResponseError("model 'qwen3:4b' not found", status_code=404)
    assert classify("hello", provider=FakeProvider(exc=exc)).error == "ResponseError"
