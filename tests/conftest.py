from datetime import date

import pytest

from app import db
from app.tools import ToolContext

TODAY = date(2026, 11, 13)  # fixed clock -> reproducible tests


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "test.db")
    db.init_db(c, today=TODAY)
    yield c
    c.close()


@pytest.fixture
def make_ctx(conn):
    def _make(customer_id: str, session_id: str = "s1") -> ToolContext:
        return ToolContext(conn=conn, session_id=session_id, customer_id=customer_id, today=TODAY)
    return _make


@pytest.fixture
def make_agent(conn):
    """Agent with a scripted fake LLM: make_agent(say("hi"), call("get_order", ...))."""
    from app.agent.harness import Agent
    from tests.test_harness import ScriptedLLM

    def _make(*responses, **kw):
        llm = ScriptedLLM(*responses)
        kw.setdefault("use_classifier", False)
        return Agent(conn, llm, "test-model", today_fn=lambda: TODAY, **kw), llm
    return _make
