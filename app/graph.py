"""The same agent, rebuilt as a LangGraph graph. Compare with app/agent/harness.py.

    guard ──blocked──> END
      │
      v
    agent ──no tool calls──> END                 (the reply)
      │  ^   └─ card pending ──> approval ── interrupt(): waits for the human
      v  │                         │ resume(True/False): code executes or not
    tools                          └──> agent (words the result)

What LangGraph gives us vs the hand-built loop:
- The loop becomes explicit NODES and EDGES you can draw and reason about.
- State is saved by a CHECKPOINTER after every step (here in memory; SqliteSaver or
  PostgresSaver would let a conversation survive a server restart).
- Human-in-the-loop is built in: interrupt() pauses the graph and saves its state;
  Command(resume=...) continues it later, even from another request.
- recursion_limit plays the role of our max_steps.
What stays the SAME: tools, policy, approvals and the guardrail are reused unchanged.
The framework changes the control flow, not the safety rules.
"""

from __future__ import annotations

import json
import operator
import uuid
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app import approvals, config
from app.agent.harness import tool_content
from app.agent.prompts import build_system_prompt
from app.guardrails import BLOCK_REPLY, check_input
from app.llm import get_provider
from app.tools import AGENT_TOOL_NAMES, ToolContext, agent_tool_definitions, dispatch


class State(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]    # each node APPENDS to the history
    user_input: str
    pending: dict | None                             # exchange card waiting for a click
    reply: str
    blocked: bool


class ShopGraph:
    def __init__(self, conn, provider=None, model=None, knowledge=None, today_fn=config.today):
        self.conn, self.today_fn, self.knowledge = conn, today_fn, knowledge
        self.provider = provider or get_provider()
        self.model = model or config.model_for("agent", self.provider.name)
        self.customers: dict[str, str] = {}          # thread_id -> customer_id
        self.graph = self._build().compile(checkpointer=InMemorySaver())

    # ------------------------------------------------------------ nodes

    def _ctx(self, thread_id: str) -> ToolContext:
        return ToolContext(conn=self.conn, session_id=thread_id, today=self.today_fn(),
                           customer_id=self.customers[thread_id], knowledge=self.knowledge)

    def guard(self, state: State) -> dict:
        if check_input(state["user_input"]).blocked:
            return {"blocked": True, "reply": BLOCK_REPLY}
        return {"blocked": False, "messages": [{"role": "user", "content": state["user_input"]}]}

    def agent(self, state: State) -> dict:
        r = self.provider.chat(state["messages"], model=self.model, tools=agent_tool_definitions(),
                               max_tokens=2048, temperature=0.0, reasoning="off")
        out = {"messages": [r.assistant_message()]}
        if not r.tool_calls:
            out["reply"] = r.text.strip()
        return out

    def tools(self, state: State, config) -> dict:
        ctx = self._ctx(config["configurable"]["thread_id"])
        msgs, pending = [], None
        for call in state["messages"][-1]["tool_calls"]:
            name, args = call["function"]["name"], json.loads(call["function"]["arguments"] or "{}")
            if name in AGENT_TOOL_NAMES:
                result, is_error = dispatch(ctx, name, args)
            else:
                result, is_error = {"error": f"Tool '{name}' is not available."}, True
            if name == "propose_exchange" and result.get("status") == "awaiting_customer_approval":
                pending = result
            msgs.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                         "content": tool_content(is_error, result)})
        return {"messages": msgs, "pending": pending}

    def approval(self, state: State, config) -> dict:
        approve = interrupt({"card": state["pending"]})   # PAUSE here until resumed
        thread_id, action_id = config["configurable"]["thread_id"], state["pending"]["pending_action_id"]
        approvals.decide(self.conn, action_id, thread_id, bool(approve))
        if not approve:
            note = "[store system] The customer pressed DECLINE. Nothing was changed."
            return {"pending": None, "messages": [{"role": "system", "content": note}]}
        args = {"pending_action_id": action_id}
        result, is_error = dispatch(self._ctx(thread_id), "execute_exchange", args)
        # Report it as a tool call + tool result, not just a system note. Learned in
        # Phase 1 evals (and re-learned in the live test of this graph): models overlook
        # system notes but reliably react to tool results.
        call_id = f"call_{uuid.uuid4().hex[:8]}"
        return {"pending": None, "messages": [
            {"role": "system", "content": "[store system] The customer pressed APPROVE."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
             "function": {"name": "execute_exchange", "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": call_id, "name": "execute_exchange",
             "content": tool_content(is_error, result)}]}

    # ------------------------------------------------------------ wiring

    def _build(self) -> StateGraph:
        g = StateGraph(State)
        for name in ("guard", "agent", "tools", "approval"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "guard")
        g.add_conditional_edges("guard", lambda s: END if s["blocked"] else "agent")
        g.add_conditional_edges("agent", self._after_agent)
        g.add_edge("tools", "agent")
        g.add_edge("approval", "agent")
        return g

    @staticmethod
    def _after_agent(state: State) -> str:
        if state["messages"][-1].get("tool_calls"):
            return "tools"
        # The agent has explained the exchange ("please press Approve"); now wait.
        return "approval" if state.get("pending") else END

    # ------------------------------------------------------------ public API

    def new_thread(self, customer_id: str) -> str:
        thread_id = f"G-{uuid.uuid4().hex[:8]}"
        self.customers[thread_id] = customer_id
        name = self.conn.execute("SELECT name FROM customers WHERE id = ?", (customer_id,)).fetchone()["name"]
        system = build_system_prompt(customer_id, name, self.today_fn())
        self.graph.update_state(self._cfg(thread_id), {"messages": [{"role": "system", "content": system}]})
        return thread_id

    def send(self, thread_id: str, text: str) -> dict:
        return self._result(self.graph.invoke({"user_input": text, "reply": ""}, self._cfg(thread_id)))

    def decide(self, thread_id: str, approve: bool) -> dict:
        return self._result(self.graph.invoke(Command(resume=approve), self._cfg(thread_id)))

    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}  # ~ max_steps

    @staticmethod
    def _result(state: dict) -> dict:
        interrupts = state.get("__interrupt__") or []
        card = interrupts[0].value["card"] if interrupts else None
        return {"reply": state.get("reply", ""), "card": card}
