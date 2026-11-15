"""HTTP API tests: FastAPI TestClient + a scripted fake LLM. No server, no model."""

import pytest
from fastapi.testclient import TestClient

from app.agent.harness import Agent
from app.server import create_app
from tests.conftest import TODAY
from tests.test_harness import ScriptedLLM, call, say


@pytest.fixture
def client_for(conn):
    def _make(*responses):
        agent = Agent(conn, ScriptedLLM(*responses), "test-model", use_classifier=False,
                      today_fn=lambda: TODAY)
        return TestClient(create_app(conn, agent))
    return _make


def start(client, customer="C001"):
    return client.post("/api/sessions", json={"customer_id": customer}).json()["session_id"]


def exchanges(conn):
    return conn.execute("SELECT COUNT(*) FROM exchanges WHERE order_item_id='O1001-1'").fetchone()[0]


PROPOSE = (call("propose_exchange", order_item_id="O1001-1", new_variant_id="P100-L-BLK",
                reason="too small"), say("Please press Approve."))


def test_index_health_and_customers(client_for):
    c = client_for()
    assert "ShopAssist" in c.get("/").text
    assert c.get("/api/health").json()["model"] == "test-model"
    assert c.get("/api/customers").json()[0] == {"id": "C001", "name": "Priya Sharma"}


def test_chat_round_trip(client_for):
    c = client_for(call("get_order", order_id="O1001"), say("It was delivered."))
    sid = start(c)
    r = c.post("/api/chat", json={"session_id": sid, "message": "status of O1001?"}).json()
    assert r["reply"] == "It was delivered." and r["steps"][0]["tool"] == "get_order"
    kinds = [t["kind"] for t in c.get(f"/api/sessions/{sid}/trace").json()]
    assert kinds == ["user_message", "llm_response", "tool_call", "llm_response"]


def test_approve_via_endpoint_executes(client_for, conn):
    c = client_for(*PROPOSE, say("Done!"))
    sid = start(c)
    pa = c.post("/api/chat", json={"session_id": sid, "message": "swap"}).json()["pending_action"]
    r = c.post("/api/approvals", json={"session_id": sid, "action_id": pa["pending_action_id"],
                                       "approve": True})
    assert r.status_code == 200 and r.json()["steps"][0]["result"]["status"] == "exchange_completed"
    assert exchanges(conn) == 1


def test_double_click_approve_is_rejected(client_for, conn):
    c = client_for(*PROPOSE, say("Done!"))
    sid = start(c)
    pa = c.post("/api/chat", json={"session_id": sid, "message": "swap"}).json()["pending_action"]
    body = {"session_id": sid, "action_id": pa["pending_action_id"], "approve": True}
    c.post("/api/approvals", json=body)
    assert c.post("/api/approvals", json=body).status_code == 409   # idempotent: no 2nd exchange
    assert exchanges(conn) == 1


def test_approving_from_another_session_is_rejected(client_for, conn):
    c = client_for(*PROPOSE)
    sid = start(c)
    pa = c.post("/api/chat", json={"session_id": sid, "message": "swap"}).json()["pending_action"]
    other = start(c)
    r = c.post("/api/approvals", json={"session_id": other, "action_id": pa["pending_action_id"],
                                       "approve": True})
    assert r.status_code == 409 and exchanges(conn) == 0


@pytest.mark.parametrize("payload,status", [
    ({"session_id": "nope", "message": "hi"}, 404),        # unknown session
    ({"session_id": "x", "message": ""}, 422),             # empty message
    ({"session_id": "x", "message": "a" * 2001}, 422),     # input length guardrail
])
def test_bad_chat_requests(client_for, payload, status):
    assert client_for().post("/api/chat", json=payload).status_code == status


def test_bad_customer_id(client_for):
    c = client_for()
    assert c.post("/api/sessions", json={"customer_id": "'; DROP TABLE"}).status_code == 422
    assert c.post("/api/sessions", json={"customer_id": "C999"}).status_code == 404


def test_reset_restores_store(client_for, conn):
    c = client_for(*PROPOSE, say("Done!"))
    sid = start(c)
    pa = c.post("/api/chat", json={"session_id": sid, "message": "swap"}).json()["pending_action"]
    c.post("/api/approvals", json={"session_id": sid, "action_id": pa["pending_action_id"],
                                   "approve": True})
    assert exchanges(conn) == 1
    c.post("/api/reset")
    assert exchanges(conn) == 0
    assert c.post("/api/chat", json={"session_id": sid, "message": "hi"}).status_code == 404
