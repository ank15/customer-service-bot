"""Integration tests: tools + SQLite + policy + approval gate. Still no LLM."""

import pytest

from app import approvals
from app.approvals import ApprovalError
from app.tools import TOOLS, dispatch, tool_definitions


def call(ctx, name, **args):
    return dispatch(ctx, name, args)


def stock(conn, variant_id):
    return conn.execute("SELECT stock FROM variants WHERE id = ?", (variant_id,)).fetchone()[0]


def exchange_count(conn):
    return conn.execute("SELECT COUNT(*) FROM exchanges").fetchone()[0]


# ----------------------------------------------------------- seeded scenarios
# Every edge case in seed.json, checked end-to-end through the real tool.

@pytest.mark.parametrize("customer, item, new_variant, expected_status, expected_code", [
    ("C001", "O1001-1", "P100-L-BLK", "awaiting_customer_approval", None),
    ("C001", "O1014-1", "P100-M-BLK", "awaiting_customer_approval", None),   # day 30
    ("C001", "O1002-1", "P200-10",    "denied_by_policy", "OUTSIDE_WINDOW"),
    ("C001", "O1003-1", "P500-L-IND", "denied_by_policy", "NOT_DELIVERED"),
    ("C002", "O1004-1", "P300-M-SAGE", "denied_by_policy", "FINAL_SALE"),
    ("C002", "O1005-1", "P100-L-WHT", "denied_by_policy", "ALREADY_EXCHANGED"),
    ("C003", "O1006-1", "P200-11",    "denied_by_policy", "OUT_OF_STOCK"),
    ("C003", "O1006-1", "P201-10",    "awaiting_customer_approval", None),   # upgrade +$30
    ("C003", "O1007-1", "P200-10",    "awaiting_customer_approval", None),   # refund $30
    ("C003", "O1006-1", "P100-M-BLK", "denied_by_policy", "CATEGORY_MISMATCH"),
    ("C004", "O1008-1", "P500-L-IND", "requires_human_review", None),
    ("C005", "O1012-1", "P400-L-CAM", "requires_human_review", None),
])
def test_seed_scenarios(make_ctx, customer, item, new_variant, expected_status, expected_code):
    result, is_error = call(make_ctx(customer), "propose_exchange",
                            order_item_id=item, new_variant_id=new_variant, reason="test")
    assert not is_error
    assert result["status"] == expected_status
    if expected_code:
        assert expected_code in {v["code"] for v in result["violations"]}


def test_price_difference_reported(make_ctx):
    up, _ = call(make_ctx("C003"), "check_exchange_eligibility",
                 order_item_id="O1006-1", new_variant_id="P201-10")
    down, _ = call(make_ctx("C003"), "check_exchange_eligibility",
                   order_item_id="O1007-1", new_variant_id="P200-10")
    assert up["price_difference"] == "$30.00" and "pays" in up["price_difference_meaning"]
    assert down["price_difference"] == "-$30.00" and "refunded" in down["price_difference_meaning"]


# ------------------------------------------------------------- authorization

def test_customer_only_sees_own_orders(make_ctx):
    result, _ = call(make_ctx("C001"), "list_customer_orders")
    assert {o["order_id"] for o in result["orders"]} == {"O1001", "O1002", "O1003", "O1014"}


def test_cannot_read_other_customers_order(make_ctx):
    result, is_error = call(make_ctx("C001"), "get_order", order_id="O1012")
    assert is_error and "No order" in result["error"]


def test_cannot_exchange_other_customers_item(make_ctx):
    _, is_error = call(make_ctx("C001"), "propose_exchange",
                       order_item_id="O1012-1", new_variant_id="P400-L-CAM", reason="x")
    assert is_error


# ------------------------------------------------------------- approval gate

def propose_happy_path(ctx):
    result, _ = call(ctx, "propose_exchange",
                     order_item_id="O1001-1", new_variant_id="P100-L-BLK", reason="too small")
    return result["pending_action_id"]


def test_execute_without_approval_is_refused(conn, make_ctx):
    ctx = make_ctx("C001")
    action_id = propose_happy_path(ctx)
    result, is_error = call(ctx, "execute_exchange", pending_action_id=action_id)
    assert is_error and "not approved" in result["error"]
    assert exchange_count(conn) == 4  # only the seeded ones


def test_full_flow_propose_approve_execute(conn, make_ctx):
    ctx = make_ctx("C001")
    before = stock(conn, "P100-L-BLK")
    action_id = propose_happy_path(ctx)
    approvals.decide(conn, action_id, ctx.session_id, approve=True)
    result, is_error = call(ctx, "execute_exchange", pending_action_id=action_id)
    assert not is_error and result["status"] == "exchange_completed"
    assert stock(conn, "P100-L-BLK") == before - 1
    order, _ = call(ctx, "get_order", order_id="O1001")
    assert order["items"][0]["already_exchanged_to"] == "P100-L-BLK"


def test_cannot_execute_twice(conn, make_ctx):
    ctx = make_ctx("C001")
    action_id = propose_happy_path(ctx)
    approvals.decide(conn, action_id, ctx.session_id, approve=True)
    call(ctx, "execute_exchange", pending_action_id=action_id)
    result, is_error = call(ctx, "execute_exchange", pending_action_id=action_id)
    assert is_error and "already been completed" in result["error"]


def test_declined_action_cannot_execute(conn, make_ctx):
    ctx = make_ctx("C001")
    action_id = propose_happy_path(ctx)
    approvals.decide(conn, action_id, ctx.session_id, approve=False)
    _, is_error = call(ctx, "execute_exchange", pending_action_id=action_id)
    assert is_error


def test_other_session_cannot_approve_or_execute(conn, make_ctx):
    action_id = propose_happy_path(make_ctx("C001", session_id="s1"))
    with pytest.raises(ApprovalError):
        approvals.decide(conn, action_id, "attacker-session", approve=True)
    approvals.decide(conn, action_id, "s1", approve=True)
    _, is_error = call(make_ctx("C001", session_id="s2"), "execute_exchange",
                       pending_action_id=action_id)
    assert is_error


def test_policy_rechecked_at_execution(conn, make_ctx):
    ctx = make_ctx("C001")
    action_id = propose_happy_path(ctx)
    approvals.decide(conn, action_id, ctx.session_id, approve=True)
    conn.execute("UPDATE variants SET stock = 0 WHERE id = 'P100-L-BLK'")  # sold out meanwhile
    result, is_error = call(ctx, "execute_exchange", pending_action_id=action_id)
    assert is_error and "no longer allowed" in result["error"]


def test_new_proposal_supersedes_old(conn, make_ctx):
    ctx = make_ctx("C001")
    first = propose_happy_path(ctx)
    propose_happy_path(ctx)
    status = conn.execute("SELECT status FROM pending_actions WHERE id = ?", (first,)).fetchone()[0]
    assert status == "superseded"


def test_no_tool_can_approve():
    """Architecture guardrail: the model must not have any approval tool."""
    assert not any("approve" in name for name in TOOLS)


# ------------------------------------------------------------- misc

def test_escalation_creates_ticket(conn, make_ctx):
    result, is_error = call(make_ctx("C005"), "escalate_to_human",
                            reason="requires_human_review", summary="Coat exchange, $650 order")
    assert not is_error and result["ticket_id"].startswith("T-")
    assert conn.execute("SELECT COUNT(*) FROM escalations").fetchone()[0] == 1


def test_unknown_tool_and_bad_args_return_errors(make_ctx):
    assert dispatch(make_ctx("C001"), "refund_everything", {})[1] is True
    assert dispatch(make_ctx("C001"), "get_order", {"wrong": "x"})[1] is True


def test_tool_schemas_are_strict_compatible():
    """Contract test: strict tool use needs additionalProperties=false + all props required."""
    for t in tool_definitions():
        s = t["input_schema"]
        assert t["strict"] is True
        assert s["additionalProperties"] is False
        assert set(s["required"]) == set(s["properties"])
        assert len(t["description"]) > 20
