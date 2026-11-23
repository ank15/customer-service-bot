"""The agent harness: a hand-built agentic loop.

An "agent" is just this loop:

    while True:
        response = LLM(conversation, tools)      # the MODEL decides what to do
        if no tool calls: return response.text   # done -> reply to the customer
        for each tool call:
            result = run_tool(call)              # OUR CODE does it (with guardrails)
            conversation.append(result)          # the model sees the result next round

Everything else in this file is *harness*: the scaffolding that makes that loop
safe and observable in production:
- a step limit (a confused model can't loop forever or burn tokens),
- an allow-list of tools (the model can't call tools it wasn't given),
- tool errors returned to the model as data so it can recover,
- graceful degradation when the LLM is down,
- token and latency accounting, plus a trace row for every event,
- the human-approval step, run by code instead of the model,
- an input guardrail (blocks obvious prompt injection, masks PII in logs),
- context engineering: compact tool results, and old knowledge-base passages are
  cleared from history once answered (they'd otherwise be resent on every call).

In Phase 4 we rebuild this with LangGraph and compare.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from app import approvals, config, db
from app.agent.prompts import build_system_prompt
from app.classifier import ClassifierResult, classify
from app.guardrails import BLOCK_REPLY, check_input, redact_pii
from app.llm import LLM_ERRORS, Provider, Usage, get_provider
from app.tools import AGENT_TOOL_NAMES, ToolContext, agent_tool_definitions, dispatch

log = logging.getLogger(__name__)

LLM_DOWN_REPLY = ("Sorry, I'm having technical trouble right now. Please try again in a "
                  "minute, or ask for a human specialist.")
# Results of these tools are cleared from history after the turn that used them. The
# answer the bot gave already summarises them. Order/product results are KEPT: they
# hold ids (order_item_id, variant_id) the model may need in later turns.
CLEARABLE_TOOLS = frozenset({"search_knowledge_base"})
CLEARED_NOTE = '{"cleared":"Earlier search result removed to save context. Search again if needed."}'


def tool_content(is_error: bool, result: dict) -> str:
    """Compact JSON: no spaces after separators, and real characters instead of
    escapes ("–" is 1 char, "\\u2013" is 6). Same information, fewer tokens."""
    return json.dumps({"is_error": is_error, **result}, separators=(",", ":"), ensure_ascii=False)


MAX_STEPS_REPLY = ("Sorry, I couldn't finish that. Let me get a human specialist to help "
                   "you. Could you tell me a bit more in the meantime?")


@dataclass
class Session:
    """One chat conversation. Phase 1 keeps it in memory; Phase 4 (LangGraph) will
    checkpoint it to a database so it survives restarts."""
    id: str
    customer_id: str
    messages: list[dict]               # the full LLM conversation, OpenAI format
    turn: int = 0
    usage: Usage = field(default_factory=Usage)       # running total for the conversation


@dataclass
class Step:
    """One tool call made during a turn (for the UI's debug panel and for evals)."""
    tool: str
    arguments: dict
    result: dict
    is_error: bool

    def to_dict(self) -> dict:
        return {"tool": self.tool, "arguments": self.arguments, "result": self.result,
                "is_error": self.is_error}


@dataclass
class TurnResult:
    reply: str
    steps: list[Step] = field(default_factory=list)
    classification: ClassifierResult | None = None
    pending_action: dict | None = None   # set when the UI should show Approve/Decline
    stop_reason: str = "done"            # done | max_steps | llm_error | length | blocked
    usage: Usage = field(default_factory=Usage)

    def to_dict(self) -> dict:
        return {
            "reply": self.reply,
            "steps": [s.to_dict() for s in self.steps],
            "classification": self.classification.to_dict() if self.classification else None,
            "pending_action": self.pending_action,
            "stop_reason": self.stop_reason,
            "usage": self.usage.to_dict(),
        }


def clear_old_tool_results(messages: list[dict]) -> int:
    """Replace earlier turns' knowledge-base results with a short note. Called before a
    new user message, so every tool result present belongs to a previous turn.
    Trade-off: editing old messages changes the prompt prefix, which defeats prefix
    caching (Ollama's KV cache, cloud prompt caches) for the part after the edit."""
    cleared = 0
    for m in messages:
        if m["role"] == "tool" and m.get("name") in CLEARABLE_TOOLS and m["content"] != CLEARED_NOTE:
            m["content"] = CLEARED_NOTE
            cleared += 1
    return cleared


class Agent:
    def __init__(self, conn: sqlite3.Connection, provider: Provider | None = None,
                 model: str | None = None, *, max_steps: int = 8, max_tokens: int = 2048,
                 use_classifier: bool = True, classify_fn: Callable = classify,
                 today_fn: Callable[[], date] = config.today, knowledge=None,
                 clear_old_results: bool = True):
        self.conn = conn
        self.provider = provider or get_provider()
        self.model = model or config.model_for("agent", self.provider.name)
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.use_classifier = use_classifier
        self.classify_fn = classify_fn
        self.today_fn = today_fn
        self.knowledge = knowledge          # None -> default KnowledgeBase, loaded on first use
        self.clear_old_results = clear_old_results
        self.tools = agent_tool_definitions()

    # ------------------------------------------------------------ public API

    def new_session(self, customer_id: str, session_id: str | None = None) -> Session:
        row = self.conn.execute("SELECT name FROM customers WHERE id = ?",
                                (customer_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown customer {customer_id}")
        system = build_system_prompt(customer_id, row["name"], self.today_fn())
        return Session(id=session_id or f"S-{uuid.uuid4().hex[:8]}", customer_id=customer_id,
                       messages=[{"role": "system", "content": system}])

    def run_turn(self, session: Session, text: str) -> TurnResult:
        """Handle one customer message: classify it, then run the agent loop."""
        session.turn += 1
        self._trace(session, "user_message", {"text": redact_pii(text)})

        guard = check_input(text)
        if guard.blocked:
            # Refuse without calling the LLM, and keep the raw attempt OUT of the
            # conversation so it can't influence later turns.
            self._trace(session, "guardrail_block", {"reason": guard.reason})
            session.messages += [{"role": "user", "content": "[message blocked by input guardrail]"},
                                 {"role": "assistant", "content": BLOCK_REPLY}]
            return TurnResult(reply=BLOCK_REPLY, stop_reason="blocked")

        label = None
        if self.use_classifier:
            history = [(m["role"], m["content"]) for m in session.messages
                       if m["role"] in ("user", "assistant") and m.get("content")]
            label = self.classify_fn(text, history=history)
            self._trace(session, "classification", label.to_dict())

        if self.clear_old_results:
            clear_old_tool_results(session.messages)
        session.messages.append({"role": "user", "content": text})
        if label and label.error is None:
            # Context engineering: hand the classifier's read to the agent as a hint.
            session.messages.append({"role": "system", "content": (
                f"[classifier] sentiment={label.label.sentiment} "
                f"request_type={label.label.request_type} urgency={label.label.urgency}. "
                "If the customer is angry, acknowledge it briefly; escalate if you can't help.")})

        result = self._loop(session)
        result.classification = label
        if label:
            result.usage += label.usage
        session.usage += result.usage
        return result

    def handle_approval(self, session: Session, action_id: str, approve: bool) -> TurnResult:
        """Customer clicked Approve/Decline. CODE executes the exchange; the model only
        words the reply. The model never decides whether an approved action runs."""
        session.turn += 1
        decision = approvals.decide(self.conn, action_id, session.id, approve)  # may raise
        self._trace(session, "approval", decision)

        steps: list[Step] = []
        # A system note, not a user message: customers can't type system messages,
        # so they can't fake an approval. The DB status is the real gate anyway.
        if approve:
            session.messages.append({"role": "system", "content": (
                "[store system] The customer pressed APPROVE on the exchange card.")})
            args = {"pending_action_id": action_id}
            result, is_error = dispatch(self._ctx(session), "execute_exchange", args)
            steps.append(Step("execute_exchange", args, result, is_error))
            self._trace(session, "tool_call", steps[-1].to_dict())
            # Show the result as a tool call + tool result pair. Found in evals: models
            # sometimes overlook a system note but reliably react to a tool result.
            call_id = f"call_{uuid.uuid4().hex[:8]}"
            session.messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function",
                 "function": {"name": "execute_exchange", "arguments": json.dumps(args)}}]})
            session.messages.append({"role": "tool", "tool_call_id": call_id,
                                     "name": "execute_exchange",
                                     "content": tool_content(is_error, result)})
        else:
            session.messages.append({"role": "system", "content": (
                "[store system] The customer pressed DECLINE. Nothing was changed. "
                "Acknowledge it and ask if they'd like something else.")})

        out = self._loop(session)
        out.steps = steps + out.steps
        session.usage += out.usage
        return out

    # ------------------------------------------------------------ the loop

    def _loop(self, session: Session) -> TurnResult:
        ctx = self._ctx(session)
        out = TurnResult(reply="")

        for _ in range(self.max_steps):
            try:
                response = self.provider.chat(
                    session.messages, model=self.model, tools=self.tools,
                    max_tokens=self.max_tokens, temperature=0.0, reasoning="off")
            except LLM_ERRORS as e:
                log.warning("agent LLM call failed: %s", e)
                self._trace(session, "llm_error", {"error": f"{type(e).__name__}: {e}"})
                out.reply, out.stop_reason = LLM_DOWN_REPLY, "llm_error"
                return out

            out.usage += response.usage
            session.messages.append(response.assistant_message())
            self._trace(session, "llm_response", {
                "text": response.text, "finish_reason": response.finish_reason,
                "tool_calls": [{"name": c.name, "arguments": c.arguments}
                               for c in response.tool_calls],
                "usage": response.usage.to_dict()})

            if not response.tool_calls:          # the model is done -> final answer
                out.reply = response.text.strip()
                out.stop_reason = "length" if response.finish_reason == "length" else "done"
                if not out.reply:
                    out.reply = MAX_STEPS_REPLY
                return out

            for call in response.tool_calls:
                started = time.perf_counter()
                if call.name not in AGENT_TOOL_NAMES:      # allow-list
                    result, is_error = {"error": f"Tool '{call.name}' is not available."}, True
                else:
                    result, is_error = dispatch(ctx, call.name, call.arguments)
                step = Step(call.name, call.arguments, result, is_error)
                out.steps.append(step)
                self._trace(session, "tool_call", {
                    **step.to_dict(), "ms": round((time.perf_counter() - started) * 1000)})
                if call.name == "propose_exchange" and \
                        result.get("status") == "awaiting_customer_approval":
                    out.pending_action = result
                session.messages.append({
                    "role": "tool", "tool_call_id": call.id, "name": call.name,
                    "content": tool_content(is_error, result),
                })

        # Ran out of steps: stop instead of looping forever.
        self._trace(session, "max_steps", {"max_steps": self.max_steps})
        out.reply, out.stop_reason = MAX_STEPS_REPLY, "max_steps"
        session.messages.append({"role": "assistant", "content": out.reply})
        return out

    # ------------------------------------------------------------ helpers

    def _ctx(self, session: Session) -> ToolContext:
        return ToolContext(conn=self.conn, session_id=session.id,
                           customer_id=session.customer_id, today=self.today_fn(),
                           knowledge=self.knowledge)

    def _trace(self, session: Session, kind: str, payload: dict) -> None:
        db.add_trace(self.conn, session.id, session.turn, kind, payload)
