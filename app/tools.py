"""Tools the agent can call: JSON schemas (what the model sees) + Python handlers.

Guardrails enforced HERE, in code, regardless of what the model says:
1. Authorization - every lookup is scoped to the session's logged-in customer.
2. Policy        - check/propose/execute all run app.policy.evaluate_exchange.
3. Approval      - execute_exchange requires a pending action that a HUMAN
                   approved via app.approvals (there is no approve tool).
4. Re-check      - execute re-runs policy at execution time (stock may have changed).

search_knowledge_base is the RAG tool: it returns store-document passages with their
source, so the model answers from the documents instead of from memory.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from app import db
from app.config import POLICY, PolicyConfig
from app.policy import ExchangeFacts, PolicyResult, evaluate_exchange


class ToolError(Exception):
    """A failure the model should see and recover from (returned with is_error=True)."""


@dataclass
class ToolContext:
    conn: sqlite3.Connection
    session_id: str
    customer_id: str          # the authenticated customer for this chat session
    today: date
    policy: PolicyConfig = field(default=POLICY)
    knowledge: Any = None     # rag.knowledge.KnowledgeBase; None -> the default one


def money(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(cents) / 100:,.2f}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ------------------------------------------------------------------ helpers

def _owned_order(ctx: ToolContext, order_id: str) -> sqlite3.Row:
    order = db.get_order(ctx.conn, order_id.strip().upper())
    # Same message for "doesn't exist" and "not yours" so the bot can't be used
    # to probe other customers' order ids.
    if order is None or order["customer_id"] != ctx.customer_id:
        raise ToolError(f"No order {order_id} found for this customer.")
    return order


def build_facts(ctx: ToolContext, order_item_id: str, new_variant_id: str) -> ExchangeFacts:
    item = db.get_order_item(ctx.conn, order_item_id.strip().upper())
    if item is None or item["customer_id"] != ctx.customer_id:
        raise ToolError(f"No order item {order_item_id} found for this customer.")
    new = db.get_variant(ctx.conn, new_variant_id.strip().upper())
    since = ctx.today - timedelta(days=ctx.policy.frequent_exchange_lookback_days)
    return ExchangeFacts(
        today=ctx.today,
        order_status=item["order_status"],
        delivered_on=date.fromisoformat(item["delivered_on"]) if item["delivered_on"] else None,
        order_total_cents=item["total_cents"],
        item_final_sale=bool(item["final_sale"]),
        item_category=item["category"],
        current_variant_id=item["variant_id"],
        current_price_cents=item["unit_price_cents"],
        prior_exchanges_for_item=db.count_item_exchanges(ctx.conn, item["id"]),
        customer_recent_exchanges=db.count_recent_customer_exchanges(
            ctx.conn, ctx.customer_id, since),
        new_variant_id=new["id"] if new else None,
        new_variant_category=new["category"] if new else None,
        new_variant_price_cents=new["price_cents"] if new else None,
        new_variant_stock=new["stock"] if new else None,
    )


def _policy_view(result: PolicyResult) -> dict:
    """Policy verdict in a model-friendly shape."""
    diff = result.price_difference_cents
    return {
        "allowed": result.allowed,
        "violations": [{"code": v.code, "message": v.message} for v in result.violations],
        "needs_human_review": result.needs_human_review,
        "review_reasons": list(result.review_reasons),
        "price_difference": money(diff),
        "price_difference_meaning": (
            "customer pays this amount" if diff > 0
            else "customer is refunded this amount" if diff < 0 else "no price difference"
        ),
        "days_since_delivery": result.days_since_delivery,
    }


# ------------------------------------------------------------------ handlers

def list_customer_orders(ctx: ToolContext) -> dict:
    orders = []
    for o in db.list_orders(ctx.conn, ctx.customer_id):
        items = db.get_order_items(ctx.conn, o["id"])
        orders.append({
            "order_id": o["id"],
            "status": o["status"],
            "ordered_on": o["ordered_on"],
            "delivered_on": o["delivered_on"],
            "total": money(o["total_cents"]),
            "items": [f"{i['product_name']} ({i['size']}, {i['color']}) x{i['quantity']}"
                      for i in items],
        })
    return {"orders": orders}


def get_order(ctx: ToolContext, order_id: str) -> dict:
    order = _owned_order(ctx, order_id)
    items = db.get_order_items(ctx.conn, order["id"])
    return {
        "order_id": order["id"],
        "status": order["status"],
        "ordered_on": order["ordered_on"],
        "delivered_on": order["delivered_on"],
        "total": money(order["total_cents"]),
        "items": [{
            "order_item_id": i["id"],
            "product_id": i["product_id"],
            "product": i["product_name"],
            "variant_id": i["variant_id"],
            "size": i["size"],
            "color": i["color"],
            "quantity": i["quantity"],
            "unit_price": money(i["unit_price_cents"]),
            "final_sale": bool(i["final_sale"]),
            "already_exchanged_to": i["exchanged_to"],
        } for i in items],
    }


def search_products(ctx: ToolContext, query: str) -> dict:
    rows = db.search_variants(ctx.conn, query)
    if not rows:
        return {"results": [], "note": f"No products match '{query}'."}
    return {"results": [{
        "variant_id": r["id"], "product_id": r["product_id"], "product": r["product_name"],
        "category": r["category"], "size": r["size"], "color": r["color"],
        "price": money(r["price_cents"]), "in_stock": r["stock"] > 0, "stock": r["stock"],
    } for r in rows]}


def check_exchange_eligibility(ctx: ToolContext, order_item_id: str, new_variant_id: str) -> dict:
    result = evaluate_exchange(build_facts(ctx, order_item_id, new_variant_id), ctx.policy)
    return _policy_view(result)


def propose_exchange(ctx: ToolContext, order_item_id: str, new_variant_id: str,
                     reason: str) -> dict:
    facts = build_facts(ctx, order_item_id, new_variant_id)
    result = evaluate_exchange(facts, ctx.policy)
    if not result.allowed:
        return {"status": "denied_by_policy", **_policy_view(result)}
    if result.needs_human_review:
        return {"status": "requires_human_review", **_policy_view(result),
                "next_step": "Call escalate_to_human; do not promise the exchange."}

    item_id = order_item_id.strip().upper()
    action_id = f"PA-{uuid.uuid4().hex[:8]}"
    payload = {
        "order_item_id": item_id,
        "old_variant_id": facts.current_variant_id,
        "new_variant_id": facts.new_variant_id,
        "price_difference_cents": result.price_difference_cents,
        "reason": reason,
    }
    with ctx.conn:
        # Only one live proposal per item per session.
        ctx.conn.execute(
            "UPDATE pending_actions SET status = 'superseded', decided_at = ? "
            "WHERE session_id = ? AND status = 'awaiting_customer' "
            "AND json_extract(payload, '$.order_item_id') = ?",
            (_now(), ctx.session_id, item_id),
        )
        ctx.conn.execute(
            "INSERT INTO pending_actions VALUES (?, ?, ?, 'exchange', ?, 'awaiting_customer', ?, NULL)",
            (action_id, ctx.session_id, ctx.customer_id, json.dumps(payload), _now()),
        )
    return {
        "status": "awaiting_customer_approval",
        "pending_action_id": action_id,
        "order_item_id": item_id,
        "new_variant_id": facts.new_variant_id,
        "summary": f"Exchange {facts.current_variant_id} -> {facts.new_variant_id} "
                   f"on item {item_id}",
        **_policy_view(result),
        "next_step": "Tell the customer the details and ask them to press Approve. "
                     "Do not call execute_exchange until they have approved.",
    }


def execute_exchange(ctx: ToolContext, pending_action_id: str) -> dict:
    action = db.get_pending_action(ctx.conn, pending_action_id.strip())
    if action is None or action["session_id"] != ctx.session_id \
            or action["customer_id"] != ctx.customer_id:
        raise ToolError(f"No pending action {pending_action_id} in this conversation.")
    if action["status"] == "executed":
        raise ToolError("This exchange has already been completed.")
    if action["status"] != "approved":
        raise ToolError(f"The customer has not approved this action (status: {action['status']}). "
                        "Ask them to press Approve first.")

    payload = json.loads(action["payload"])
    # Re-check policy at execution time: stock or history may have changed.
    result = evaluate_exchange(
        build_facts(ctx, payload["order_item_id"], payload["new_variant_id"]), ctx.policy)
    if not result.allowed or result.needs_human_review:
        raise ToolError("The exchange is no longer allowed: " + "; ".join(
            [v.message for v in result.violations] + list(result.review_reasons)))

    exchange_id = f"EX-{uuid.uuid4().hex[:8]}"
    with ctx.conn:  # single transaction: all-or-nothing
        updated = ctx.conn.execute(
            "UPDATE variants SET stock = stock - 1 WHERE id = ? AND stock > 0",
            (payload["new_variant_id"],),
        ).rowcount
        if updated != 1:
            raise ToolError("The replacement just went out of stock.")
        ctx.conn.execute(
            "INSERT INTO exchanges VALUES (?, ?, ?, ?, ?, ?, ?)",
            (exchange_id, payload["order_item_id"], ctx.customer_id, payload["new_variant_id"],
             result.price_difference_cents, action["id"], ctx.today.isoformat()),
        )
        ctx.conn.execute(
            "UPDATE pending_actions SET status = 'executed', decided_at = ? WHERE id = ?",
            (_now(), action["id"]),
        )
    return {
        "status": "exchange_completed",
        "exchange_id": exchange_id,
        "new_variant_id": payload["new_variant_id"],
        **{k: v for k, v in _policy_view(result).items()
           if k in ("price_difference", "price_difference_meaning")},
        "next_step": "Confirm to the customer; a prepaid return label is emailed to them.",
    }


def search_knowledge_base(ctx: ToolContext, query: str) -> dict:
    """RAG: retrieve the top passages. The model gets the text AND where it came from,
    so it can cite it, and we can check its answer against what it was given."""
    if ctx.knowledge is None:
        from rag.knowledge import get_knowledge_base  # lazy: loads the embedding model
        ctx.knowledge = get_knowledge_base()
    hits = ctx.knowledge.search(query, k=3)
    if not hits:
        return {"passages": [], "note": "Nothing found. Say you don't know and offer a specialist."}
    return {
        "passages": [{"source": h.chunk.section or h.chunk.doc,
                      # the heading path is already in "source"; don't send it twice
                      "text": h.chunk.text.removeprefix(h.chunk.section).strip()}
                     for h in hits],
        "note": "Answer ONLY from these passages and cite the source. If they don't "
                "answer the question, say you don't know and offer a specialist.",
    }


ESCALATION_REASONS = ["requires_human_review", "policy_exception_request", "angry_customer",
                      "out_of_scope", "customer_requested_human", "technical_problem"]


def escalate_to_human(ctx: ToolContext, reason: str, summary: str) -> dict:
    ticket = f"T-{uuid.uuid4().hex[:6].upper()}"
    with ctx.conn:
        ctx.conn.execute(
            "INSERT INTO escalations VALUES (?, ?, ?, ?, ?, ?)",
            (ticket, ctx.session_id, ctx.customer_id, reason, summary, _now()),
        )
    return {"status": "escalated", "ticket_id": ticket,
            "next_step": "Tell the customer a specialist will reply within 1 business day."}


# ------------------------------------------------------------------ registry

def _schema(props: dict[str, Any]) -> dict:
    # strict tool use requires additionalProperties: false and every property required.
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[..., dict]

    def to_api(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": self.input_schema, "strict": True}

    def to_openai(self) -> dict:
        """OpenAI function format - what app.llm providers (Ollama, Groq) expect."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.input_schema}}


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("list_customer_orders",
         "List all orders of the customer you are chatting with (already authenticated). "
         "Use this first when the customer doesn't give an order id.",
         _schema({}), list_customer_orders),
    Tool("get_order",
         "Get one order's details, including each item's order_item_id, variant, price, "
         "final-sale flag and whether it was already exchanged.",
         _schema({"order_id": {"type": "string", "description": "e.g. O1001"}}), get_order),
    Tool("search_products",
         "Search the catalog by product name, category, product id or variant id. Returns "
         "variants with size, color, price and stock. Use it to find the replacement variant_id.",
         _schema({"query": {"type": "string", "description": "e.g. 'tee', 'shoes', 'P200'"}}),
         search_products),
    Tool("check_exchange_eligibility",
         "Read-only policy check for exchanging one order item for a specific replacement "
         "variant. Returns allowed/violations/price difference. Changes nothing.",
         _schema({"order_item_id": {"type": "string", "description": "e.g. O1001-1"},
                  "new_variant_id": {"type": "string", "description": "e.g. P100-L-BLK"}}),
         check_exchange_eligibility),
    Tool("propose_exchange",
         "Create an exchange proposal for the customer to approve. Re-checks policy. If allowed, "
         "returns a pending_action_id and the customer sees an Approve/Decline button.",
         _schema({"order_item_id": {"type": "string"},
                  "new_variant_id": {"type": "string"},
                  "reason": {"type": "string", "description": "Customer's reason, e.g. 'too small'"}}),
         propose_exchange),
    Tool("execute_exchange",
         "Complete a proposed exchange. Only works after the customer pressed Approve. "
         "Call it when you are told the customer approved.",
         _schema({"pending_action_id": {"type": "string"}}), execute_exchange),
    Tool("search_knowledge_base",
         "Search the store's help documents: exchange and return policy, refunds, shipping, "
         "size and fit guide, product care, payments and FAQ. Use it for any general question "
         "about how the store works or how a product fits. Returns passages with their source.",
         _schema({"query": {"type": "string",
                            "description": "The customer's question in your own words, "
                                           "e.g. 'does the Trail Runner run small'"}}),
         search_knowledge_base),
    Tool("escalate_to_human",
         "Hand the conversation to a human specialist and create a ticket. Use when policy "
         "requires human review, the customer asks for a person or an exception, or the "
         "request is outside what your tools can do.",
         _schema({"reason": {"type": "string", "enum": ESCALATION_REASONS},
                  "summary": {"type": "string",
                              "description": "Short case summary for the specialist"}}),
         escalate_to_human),
]}


def tool_definitions() -> list[dict]:
    return [t.to_api() for t in TOOLS.values()]


# Least privilege: the MODEL never gets execute_exchange. When the customer clicks
# Approve, the harness runs it deterministically (see app.agent.harness.handle_approval).
AGENT_TOOL_NAMES = tuple(n for n in TOOLS if n != "execute_exchange")


def agent_tool_definitions() -> list[dict]:
    return [TOOLS[n].to_openai() for n in AGENT_TOOL_NAMES]


def dispatch(ctx: ToolContext, name: str, args: dict) -> tuple[dict, bool]:
    """Run a tool. Returns (result, is_error). Never raises for expected failures,
    so the agent loop can hand errors back to the model to recover."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"Unknown tool '{name}'."}, True
    try:
        return tool.handler(ctx, **args), False
    except ToolError as e:
        return {"error": str(e)}, True
    except TypeError as e:  # wrong/missing arguments
        return {"error": f"Invalid arguments for {name}: {e}"}, True
