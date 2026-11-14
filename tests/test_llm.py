"""Provider adapter tests: each adapter must translate our common format to its
API and back. Fake SDK clients record the request - no network, no keys."""

import json
from types import SimpleNamespace as NS

import pytest

from app import config
from app.llm import (
    GroqProvider,
    LLMResponse,
    OllamaProvider,
    ToolCall,
    get_provider,
    strict_json_schema,
)

TOOLS = [{"type": "function", "function": {"name": "get_order", "description": "d",
                                           "parameters": {"type": "object", "properties": {}}}}]
HISTORY = [
    {"role": "user", "content": "where is O1001?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "get_order", "arguments": '{"order_id": "O1001"}'}}]},
    {"role": "tool", "tool_call_id": "call_1", "name": "get_order", "content": '{"status": "ok"}'},
]


# ---------------------------------------------------------------- Ollama

class FakeOllama:
    def __init__(self, message):
        self.message, self.kwargs = message, None

    def chat(self, **kwargs):
        self.kwargs = kwargs
        return NS(message=self.message, prompt_eval_count=100, eval_count=20,
                  total_duration=1_500_000_000, done_reason="stop")


def test_ollama_translates_history_and_parses_tool_calls():
    fake = FakeOllama(NS(content="", tool_calls=[
        NS(function=NS(name="get_order", arguments={"order_id": "O1002"}))]))
    r = OllamaProvider(fake).chat(HISTORY, model="qwen3:4b", tools=TOOLS)
    sent = fake.kwargs["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == {"order_id": "O1001"}  # dict
    assert sent[2] == {"role": "tool", "content": '{"status": "ok"}', "tool_name": "get_order"}
    # tools attached => think on, so qwen3's reasoning goes to its own field, not the reply
    assert fake.kwargs["think"] is True and fake.kwargs["options"]["temperature"] == 0.0
    assert r.finish_reason == "tool_calls"
    assert r.tool_calls[0].name == "get_order" and r.tool_calls[0].arguments == {"order_id": "O1002"}
    assert r.usage.input_tokens == 100 and r.usage.seconds == 1.5


def test_ollama_passes_schema_as_format():
    fake = FakeOllama(NS(content='{"a": 1}', tool_calls=None))
    r = OllamaProvider(fake).chat([{"role": "user", "content": "x"}], model="m",
                                  schema={"type": "object"}, max_tokens=50)
    assert fake.kwargs["format"] == {"type": "object"}
    assert fake.kwargs["options"]["num_predict"] == 50
    assert fake.kwargs["think"] is False                      # no tools: stay fast
    assert r.text == '{"a": 1}' and r.finish_reason == "stop"


def test_ollama_strips_leaked_reasoning():
    fake = FakeOllama(NS(content="Okay, the user wants... I'll reply.\n</think>\n\nHello!",
                         tool_calls=None))
    assert OllamaProvider(fake).chat([{"role": "user", "content": "hi"}], model="m").text == "Hello!"


# ---------------------------------------------------------------- Groq

class FakeOpenAI:
    def __init__(self, message, finish="stop"):
        self.kwargs = None
        outer = self

        class Completions:
            def create(self, **kwargs):
                outer.kwargs = kwargs
                return NS(choices=[NS(message=message, finish_reason=finish)],
                          usage=NS(prompt_tokens=300, completion_tokens=40))

        self.chat = NS(completions=Completions())


def test_groq_structured_output_request():
    fake = FakeOpenAI(NS(content='{"a": "x"}', tool_calls=None))
    schema = {"type": "object", "properties": {"a": {"type": "string", "maxLength": 5}}}
    r = GroqProvider(fake).chat([{"role": "user", "content": "x"}],
                                model="openai/gpt-oss-20b", schema=schema)
    fmt = fake.kwargs["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["additionalProperties"] is False
    assert fake.kwargs["reasoning_effort"] == "low"           # gpt-oss can't fully disable
    assert fake.kwargs["extra_body"] == {"include_reasoning": False}
    assert "tools" not in fake.kwargs
    assert r.usage.input_tokens == 300 and r.text == '{"a": "x"}'


def test_groq_parses_tool_calls_with_json_string_arguments():
    msg = NS(content=None, tool_calls=[
        NS(id="call_9", function=NS(name="get_order", arguments='{"order_id": "O1001"}'))])
    fake = FakeOpenAI(msg, finish="tool_calls")
    r = GroqProvider(fake).chat(HISTORY, model="llama-3.3-70b-versatile", tools=TOOLS)
    assert fake.kwargs["messages"] is HISTORY                 # already OpenAI format
    assert fake.kwargs["tool_choice"] == "auto" and "reasoning_effort" not in fake.kwargs
    assert r.tool_calls == [ToolCall("call_9", "get_order", {"order_id": "O1001"})]
    assert r.text == ""


def test_groq_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        GroqProvider()


# ---------------------------------------------------------------- shared

def test_strict_schema_requires_all_fields_and_drops_unsupported_keywords():
    s = strict_json_schema({"type": "object", "title": "T", "properties": {
        "x": {"type": "string", "maxLength": 3},
        "n": {"type": "object", "properties": {"y": {"type": "number", "minimum": 0}}}}})
    assert s["required"] == ["x", "n"] and s["additionalProperties"] is False
    assert s["properties"]["n"]["additionalProperties"] is False
    assert "maxLength" not in s["properties"]["x"] and "title" not in s


def test_assistant_message_round_trips_tool_calls():
    msg = LLMResponse("", [ToolCall("c1", "get_order", {"order_id": "O1"})]).assistant_message()
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"order_id": "O1"}


def test_model_defaults_per_provider(monkeypatch):
    monkeypatch.delenv("SHOPASSIST_AGENT_MODEL", raising=False)
    assert config.model_for("agent", "ollama") == "qwen3:4b"
    assert config.model_for("agent", "groq") == "openai/gpt-oss-120b"
    monkeypatch.setenv("SHOPASSIST_AGENT_MODEL", "llama-3.3-70b-versatile")
    assert config.model_for("agent", "groq") == "llama-3.3-70b-versatile"


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        get_provider("skynet")
