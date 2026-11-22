"""The RAG tool, end to end through dispatch and the agent loop. Keyword-only KB:
no embedding model needed, so these tests run fast and offline."""

import pytest

from app.agent.harness import Agent
from app.tools import AGENT_TOOL_NAMES, dispatch
from rag.knowledge import build_knowledge_base
from tests.conftest import TODAY
from tests.test_harness import ScriptedLLM, call, say


@pytest.fixture(scope="module")
def kb():
    return build_knowledge_base(embedder=None)


def test_tool_is_available_to_the_model():
    assert "search_knowledge_base" in AGENT_TOOL_NAMES


def test_returns_passages_with_sources(make_ctx, kb):
    ctx = make_ctx("C001")
    ctx.knowledge = kb
    result, is_error = dispatch(ctx, "search_knowledge_base", {"query": "Trail Runner half a size small"})
    assert not is_error and len(result["passages"]) == 3
    top = result["passages"][0]
    assert top["source"] == "Size Guide > Trail Runner"
    assert "half a size small" in top["text"]
    assert not top["text"].startswith("Size Guide")     # heading not duplicated
    assert "ONLY" in result["note"]


def test_no_match_tells_model_to_admit_it(make_ctx, kb):
    ctx = make_ctx("C001")
    ctx.knowledge = kb
    result, _ = dispatch(ctx, "search_knowledge_base", {"query": "zzzz qqqq"})
    assert result["passages"] == [] and "don't know" in result["note"]


def test_agent_loop_feeds_passages_back_to_model(conn, kb):
    llm = ScriptedLLM(call("search_knowledge_base", query="express shipping cost"),
                      say("Express costs $14.95 (Shipping > Shipping options)."))
    agent = Agent(conn, llm, "test-model", use_classifier=False, today_fn=lambda: TODAY,
                  knowledge=kb)
    r = agent.run_turn(agent.new_session("C001"), "How much is express?")
    assert [s.tool for s in r.steps] == ["search_knowledge_base"]
    assert "$14.95" in llm.requests[1]["messages"][-1]["content"]    # tool result went back


# ---------------------------------------------------------------- RAG eval graders

from app.agent.harness import Step, TurnResult
from evals.run_rag_eval import grade

PASSAGE = {"source": "Size Guide > Trail Runner", "text": "runs about half a size small"}


def turn(reply, passages=(PASSAGE,)):
    return TurnResult(reply, [Step("search_knowledge_base", {"query": "q"},
                                   {"passages": list(passages)}, False)])


def test_grade_answerable_correct_and_cited():
    case = {"answerable": True, "must_include": ["half a size"]}
    g = grade(case, turn("It runs half a size small (Size Guide > Trail Runner)."))
    assert g == {"used_kb": True, "sources": ["Size Guide > Trail Runner"],
                 "correct": True, "cited": True}
    assert grade(case, turn("It runs true to size.")) | {} == g | {"correct": False, "cited": False}


def test_grade_trap_detects_abstain_vs_invention():
    case = {"answerable": False}
    assert grade(case, turn("I don't know that, but a specialist can help."))["abstained"]
    assert not grade(case, turn("The coat has a 2-year warranty."))["abstained"]
