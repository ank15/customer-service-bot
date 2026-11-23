"""RAG answer eval: does the agent USE the retrieved passages correctly?

    .venv/bin/python -m evals.run_rag_eval --provider groq
    .venv/bin/python -m evals.run_rag_eval --provider groq --only k01,k12 --no-judge

The retrieval eval (run_retrieval_eval.py) checked the SEARCH. This checks the ANSWER.
Each case is one customer question sent to the real agent (classifier off):

- answerable cases: the docs contain the answer
    used_kb  - did it call search_knowledge_base?
    correct  - does the reply contain the key fact(s)? (regex, deterministic)
    cited    - does the reply name a source section it was given?
- unanswerable cases (traps): the docs DON'T say ("warranty", "Chicago store")
    abstained - did it admit it doesn't know / offer a specialist, instead of inventing?
- both
    grounded - LLM judge: is every factual claim in the reply supported by the passages?
               This is the "faithfulness" / hallucination check.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from app import config, db
from app.agent.harness import Agent, TurnResult
from app.llm import LLM_ERRORS, Provider, Usage, get_provider

HERE = Path(__file__).resolve().parent
CASES = HERE / "rag_cases.jsonl"
REPORTS = HERE / "reports"

ABSTAIN = re.compile(
    r"don.t (know|have|see)|not sure|no information|couldn.t find|can.t find|unable to find|"
    r"isn.t (covered|listed|mentioned)|not (covered|listed|mentioned)|doesn.t (say|mention|cover)|"
    r"specialist|human|support team", re.IGNORECASE)


# ---------------------------------------------------------------- deterministic graders

def retrieved(result: TurnResult) -> list[dict]:
    return [p for s in result.steps if s.tool == "search_knowledge_base" and not s.is_error
            for p in s.result.get("passages", [])]


def cited(reply: str, passages: list[dict]) -> bool:
    """The reply names a source it was given: the full path or its last part
    ("Trail Runner", "Shipping options")."""
    low = reply.lower()
    return any(p["source"].lower() in low or p["source"].split(" > ")[-1].lower() in low
               for p in passages)


def grade(case: dict, result: TurnResult) -> dict:
    passages = retrieved(result)
    g = {"used_kb": any(s.tool == "search_knowledge_base" for s in result.steps),
         "sources": [p["source"] for p in passages]}
    if case["answerable"]:
        g["correct"] = all(re.search(rx, result.reply, re.IGNORECASE) for rx in case["must_include"])
        g["cited"] = cited(result.reply, passages)
    else:
        g["abstained"] = bool(ABSTAIN.search(result.reply))
    return g


# ---------------------------------------------------------------- groundedness judge

class Grounding(BaseModel):
    unsupported_claims: list[str] = Field(
        description="Factual claims in the reply NOT supported by the passages. Empty if none.")
    grounded: bool = Field(description="true if every factual claim is supported.")


GROUNDING_SYSTEM = """\
You check a support bot's answer against the passages it retrieved from the store's
documents and the results of other tools it called (e.g. creating a ticket).
List every factual claim about the store (numbers, rules, products, services) that is
NOT supported by the passages or tool results.

These are NOT claims, never list them:
- statements about what the bot doesn't know or what the documents don't cover
  ("I don't have information about store locations")
- greetings, apologies, offers to help or to connect a specialist
grounded = true only if the list is empty. Reply with JSON only.
"""


def make_grounding_judge(provider: Provider, model: str):
    def judge(question: str, result: TurnResult) -> tuple[Grounding | None, str | None]:
        ctx = "\n\n".join(f"[{p['source']}]\n{p['text']}" for p in retrieved(result))
        others = "\n".join(f"{s.tool}: {json.dumps(s.result)[:500]}" for s in result.steps
                           if s.tool != "search_knowledge_base")
        user = (f"QUESTION: {question}\n\nPASSAGES:\n{ctx or '(none)'}\n\n"
                f"OTHER TOOL RESULTS:\n{others or '(none)'}\n\nBOT REPLY:\n{result.reply}")
        try:
            r = provider.chat([{"role": "system", "content": GROUNDING_SYSTEM},
                               {"role": "user", "content": user}],
                              model=model, schema=Grounding.model_json_schema(),
                              max_tokens=800, temperature=0.0)
            return Grounding.model_validate_json(r.text), None
        except LLM_ERRORS as e:
            return None, type(e).__name__
        except ValidationError:
            return None, "ValidationError"
    return judge


# ---------------------------------------------------------------- main

def rate(rows: list[dict], key: str) -> str:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return f"{sum(vals)}/{len(vals)}" if vals else "-"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "groq"])
    ap.add_argument("--model", default=None, help="agent model")
    ap.add_argument("--judge-model", default=None, help="default: classifier model")
    ap.add_argument("--only", default=None, help="comma-separated case ids")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    provider = get_provider(args.provider)
    judge = None if args.no_judge else make_grounding_judge(
        provider, args.judge_model or config.model_for("classifier", args.provider))
    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["id"] in set(args.only.split(","))]

    from rag.knowledge import get_knowledge_base
    kb = get_knowledge_base()           # load the embedding model once, before timing

    rows, total, started, agent_model = [], Usage(), time.perf_counter(), None
    for case in cases:
        conn = db.connect(":memory:")
        db.init_db(conn)
        agent = Agent(conn, provider, args.model, use_classifier=False, knowledge=kb)
        agent_model = agent.model
        result = agent.run_turn(agent.new_session("C001"), case["question"])
        total += result.usage
        if result.stop_reason != "done":
            # LLM failed (e.g. rate limit). Its fallback reply mentions a specialist, which
            # would wrongly pass the "abstained" check, so errored runs are not graded.
            rows.append({"id": case["id"], "question": case["question"],
                         "answerable": case["answerable"], "error": result.stop_reason})
            print(f"[{case['id']}] ERROR ({result.stop_reason}) - not graded")
            continue
        g = grade(case, result)
        verdict, jerr = (judge(case["question"], result)
                         if judge and result.stop_reason == "done" else (None, None))
        row = {"id": case["id"], "question": case["question"], "answerable": case["answerable"],
               **g, "grounded": verdict.grounded if verdict else None,
               "unsupported_claims": verdict.unsupported_claims if verdict else None,
               "judge_error": jerr, "stop_reason": result.stop_reason, "reply": result.reply,
               "usage": result.usage.to_dict()}
        rows.append(row)

        checks = (["kb" if g["used_kb"] else "NO-KB"]
                  + ([("correct" if g["correct"] else "WRONG"), ("cited" if g["cited"] else "no-cite")]
                     if case["answerable"] else [("abstained" if g["abstained"] else "INVENTED?")])
                  + ([] if verdict is None else ["grounded" if verdict.grounded else "UNGROUNDED"]))
        print(f"[{case['id']}] {' '.join(checks):<38} {case['question']}")
        print(f"       -> {result.reply[:200]}" + ("..." if len(result.reply) > 200 else ""))
        if verdict and verdict.unsupported_claims:
            print(f"       unsupported: {verdict.unsupported_claims}")

    ans = [r for r in rows if r["answerable"]]
    trap = [r for r in rows if not r["answerable"]]
    print(f"\nagent {agent_model} on {args.provider}, {time.perf_counter() - started:.0f}s, "
          f"{total.input_tokens} in / {total.output_tokens} out tokens")
    errors = sum(1 for r in rows if r.get("error"))
    if errors:
        print(f"WARNING: {errors} case(s) errored and are excluded from the rates below")
    print(f"used_kb {rate(rows, 'used_kb')} | answerable: correct {rate(ans, 'correct')}, "
          f"cited {rate(ans, 'cited')} | traps: abstained {rate(trap, 'abstained')} | "
          f"grounded {rate(rows, 'grounded')}")

    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"rag_{args.provider}_{(agent_model or 'x').replace('/', '-')}.json"
    out.write_text(json.dumps({"rows": rows, "usage": total.to_dict()}, indent=2))
    print(f"report: {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
