"""LLM provider layer: one interface, swappable backends.

The rest of the app only calls `provider.chat(...)` and gets back an
`LLMResponse`. It never imports `ollama` or `openai` directly. That's the
*adapter pattern*: each provider class translates our common format to and
from its own API, so switching providers is a config change, not a rewrite.

Common message format (OpenAI-style, which most providers understand):
    {"role": "system" | "user" | "assistant", "content": "..."}
    {"role": "assistant", "content": "", "tool_calls": [{"id", "type": "function",
                                          "function": {"name", "arguments": "<json str>"}}]}
    {"role": "tool", "tool_call_id": "...", "name": "<tool name>", "content": "<json str>"}
Tools use the OpenAI function format: {"type": "function", "function": {name, description,
parameters}}.
"""

from __future__ import annotations

import copy
import json
import time
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal, Protocol, Self

import ollama
import openai

from app import config

# Errors meaning "the model call failed". Callers degrade gracefully on these.
LLM_ERRORS = (ollama.ResponseError, ollama.RequestError, ConnectionError, openai.APIError)

# For "what would this cost on a paid hosted API?" estimates (USD per 1M input, output tokens).
REFERENCE_CLOUD_PRICE = (0.15, 0.60)   # roughly a large open model on a paid tier

Reasoning = Literal["off", "low", "medium", "high"]


# ---------------------------------------------------------------- data types

@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def __iadd__(self, other: Usage) -> Self:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.seconds += other.seconds
        return self

    @property
    def est_cloud_cost_usd(self) -> float:
        inp, out = REFERENCE_CLOUD_PRICE
        return (self.input_tokens * inp + self.output_tokens * out) / 1_000_000

    def to_dict(self) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "seconds": round(self.seconds, 2),
                "est_cloud_cost_usd": round(self.est_cloud_cost_usd, 6)}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"     # "stop" | "length" (hit max_tokens) | "tool_calls"
    usage: Usage = field(default_factory=Usage)

    def assistant_message(self) -> dict:
        """This response as a message to append to the conversation history."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.text or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in self.tool_calls]
        return msg


class Provider(Protocol):
    name: str

    def chat(self, messages: list[dict], *, model: str, schema: dict | None = None,
             tools: list[dict] | None = None, max_tokens: int = 1024,
             temperature: float = 0.0, reasoning: Reasoning = "off") -> LLMResponse: ...


# ---------------------------------------------------------------- Ollama (local)

class OllamaProvider:
    name = "ollama"

    def __init__(self, client: Any = None):
        self.client = client or ollama.Client(host=config.OLLAMA_HOST)

    @staticmethod
    def _to_ollama(messages: list[dict]) -> list[dict]:
        """Ollama's native API wants tool-call arguments as dicts and tool results
        tagged with `tool_name` instead of `tool_call_id`."""
        out = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{"function": {"name": c["function"]["name"],
                                                 "arguments": json.loads(c["function"]["arguments"])}}
                                   for c in m["tool_calls"]]
            if m["role"] == "tool":
                m = {"role": "tool", "content": m["content"], "tool_name": m.get("name", "")}
            out.append(m)
        return out

    def chat(self, messages, *, model, schema=None, tools=None, max_tokens=1024,
             temperature=0.0, reasoning="off") -> LLMResponse:
        # Quirk (found live): with tools attached, qwen3 reasons even when think=False,
        # and the reasoning LEAKS into the reply text. With think=True it goes to a
        # separate `thinking` field, which we discard. So tools => think on.
        think = reasoning != "off" or bool(tools)
        r = self.client.chat(
            model=model,
            messages=self._to_ollama(messages),
            tools=tools,
            format=schema,                       # JSON schema -> constrained decoding
            think=think,                         # qwen3 thinking mode is on/off only
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        calls = [ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=c.function.name,
                          arguments=dict(c.function.arguments or {}))
                 for c in (r.message.tool_calls or [])]
        usage = Usage(r.prompt_eval_count or 0, r.eval_count or 0, (r.total_duration or 0) / 1e9)
        finish = "tool_calls" if calls else ("length" if r.done_reason == "length" else "stop")
        return LLMResponse(strip_reasoning(r.message.content or ""), calls, finish, usage)


def strip_reasoning(text: str) -> str:
    """Defence in depth: drop any leaked chain-of-thought ending in </think>."""
    return text.rsplit("</think>", 1)[-1].strip() if "</think>" in text else text


# ---------------------------------------------------------------- Groq (cloud, OpenAI-compatible)

def strict_json_schema(schema: dict) -> dict:
    """Adapt a Pydantic JSON schema to OpenAI-style strict mode: every object needs
    additionalProperties=false and all properties required. Length/range keywords
    are dropped (support isn't guaranteed); Pydantic re-validates them afterwards."""
    schema = copy.deepcopy(schema)

    def walk(node):
        if isinstance(node, dict):
            for k in ("maxLength", "minLength", "minimum", "maximum", "title", "default"):
                node.pop(k, None)
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return schema


class GroqProvider:
    name = "groq"

    def __init__(self, client: Any = None):
        if client is None:
            import os
            key = os.environ.get("GROQ_API_KEY")
            if not key:
                raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
            # max_retries: the SDK waits and retries on 429 rate limits using retry-after.
            client = openai.OpenAI(base_url=config.GROQ_BASE_URL, api_key=key, max_retries=5)
        self.client = client

    def chat(self, messages, *, model, schema=None, tools=None, max_tokens=1024,
             temperature=0.0, reasoning="off") -> LLMResponse:
        kwargs: dict[str, Any] = {}
        if schema is not None:   # Groq can't combine structured outputs with tools
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "output", "strict": True, "schema": strict_json_schema(schema)}}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if model.startswith("openai/gpt-oss"):
            # gpt-oss always reasons a little; "off" maps to the lowest effort.
            kwargs["reasoning_effort"] = "low" if reasoning == "off" else reasoning
            kwargs["extra_body"] = {"include_reasoning": False}
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=max_tokens,
            temperature=temperature, **kwargs)
        seconds = time.perf_counter() - t0
        choice = r.choices[0]
        calls = [ToolCall(id=c.id, name=c.function.name,
                          arguments=json.loads(c.function.arguments or "{}"))
                 for c in (choice.message.tool_calls or [])]
        u = getattr(r, "usage", None)
        usage = Usage(getattr(u, "prompt_tokens", 0) or 0,
                      getattr(u, "completion_tokens", 0) or 0, seconds)
        return LLMResponse(choice.message.content or "", calls, choice.finish_reason or "stop",
                           usage)


# ---------------------------------------------------------------- factory

PROVIDERS = {"ollama": OllamaProvider, "groq": GroqProvider}


@lru_cache(maxsize=4)
def get_provider(name: str | None = None) -> Provider:
    name = (name or config.PROVIDER).lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{name}'. Choose one of {list(PROVIDERS)}.")
    return PROVIDERS[name]()
