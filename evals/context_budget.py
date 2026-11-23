"""Where do the input tokens go? Measured with the real API, not estimated.

    .venv/bin/python -m evals.context_budget --provider groq
    .venv/bin/python -m evals.context_budget --provider groq --skip-ablation --keep-tool-results

A. Ablation: send the same tiny request with and without each part (system prompt,
   each tool schema) and read the exact input token count the API reports.
   The difference = that part's cost, paid on EVERY LLM call.
B. Growth: a scripted 4-turn conversation through the real agent. Prints the input
   tokens of every LLM call, then what the final context is made of.

Key formula:  input tokens per turn ~= (fixed overhead + history so far) x LLM calls in the turn
The agent loop resends everything on every step, so history and calls multiply.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date

from app import config, db
from app.agent.harness import Agent
from app.agent.prompts import build_system_prompt
from app.llm import Provider, get_provider
from app.tools import AGENT_TOOL_NAMES, agent_tool_definitions

PROBE = {"role": "user", "content": "Reply with just OK."}

CONVERSATION = [
    "Do the Trail Runners run small?",
    "What did I order in O1001?",
    "Could I exchange the tee in that order for a Large in black?",
    "And how long do I have to send the old one back?",
]


class Recorder:
    """Wraps a provider and records the size of every request. Characters sent are
    deterministic (we control them); reported tokens can be noisy (see phase2.md)."""

    def __init__(self, provider: Provider):
        self.provider, self.name, self.sent = provider, provider.name, []

    def chat(self, messages, **kw):
        self.sent.append(len(json.dumps(messages, ensure_ascii=False))
                         + len(json.dumps(kw.get("tools") or [], ensure_ascii=False)))
        return self.provider.chat(messages, **kw)


def input_tokens(provider: Provider, model: str, messages: list[dict], tools=None) -> int:
    return provider.chat(messages, model=model, tools=tools, max_tokens=64).usage.input_tokens


def ablation(provider: Provider, model: str) -> None:
    system = {"role": "system", "content": build_system_prompt("C001", "Priya Sharma", date.today())}
    tools = agent_tool_definitions()
    base = input_tokens(provider, model, [PROBE])
    with_sys = input_tokens(provider, model, [system, PROBE])
    full = input_tokens(provider, model, [system, PROBE], tools)

    print("A. Fixed overhead, paid on EVERY LLM call")
    print(f"   {'system prompt':<30}{with_sys - base:>6} tokens   ({len(system['content'])} chars)")
    print(f"   {'all tool schemas':<30}{full - with_sys:>6} tokens")
    for i, name in enumerate(AGENT_TOOL_NAMES):
        without = input_tokens(provider, model, [system, PROBE], tools[:i] + tools[i + 1:])
        print(f"     {name:<28}{full - without:>6}")
    print(f"   {'total fixed overhead':<30}{full - base:>6} tokens\n")


def growth(provider: Provider, model: str | None, **agent_kw) -> None:
    conn = db.connect(":memory:")
    db.init_db(conn)
    rec = Recorder(provider)
    agent = Agent(conn, rec, model, use_classifier=False, **agent_kw)
    s = agent.new_session("C001")
    print(f"B. Growth over a conversation ({agent.model}, {agent_kw or 'defaults'})")
    total_in = 0
    for text in CONVERSATION:
        before = len(rec.sent)
        r = agent.run_turn(s, text)
        calls = [json.loads(row["payload"]) for row in db.get_traces(conn, s.id)
                 if row["turn"] == s.turn and row["kind"] == "llm_response"]
        per_call = [c["usage"]["input_tokens"] for c in calls]
        tools = [t["name"] for c in calls for t in c["tool_calls"]]
        total_in += sum(per_call)
        print(f"   turn {s.turn}: calls {per_call} = {sum(per_call):>6} tokens   "
              f"chars sent {rec.sent[before:]}   tools {tools}")
        print(f"           {text!r} -> {r.reply[:200]!r}")
    print(f"   total: {total_in} input tokens (reported), {sum(rec.sent)} chars sent "
          f"in {len(rec.sent)} calls")

    chars = defaultdict(int)
    for m in s.messages:
        role = m["role"] if m["role"] != "tool" else f"tool:{m.get('name')}"
        chars[role] += len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or ""))
    print("   final context by part (chars, ~4 chars per token):")
    for role, n in sorted(chars.items(), key=lambda kv: -kv[1]):
        print(f"     {role:<34}{n:>6}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "groq"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--keep-tool-results", action="store_true",
                    help="turn off clearing of old knowledge-base results (for comparison)")
    args = ap.parse_args()
    provider = get_provider(args.provider)
    model = args.model or config.model_for("agent", args.provider)
    if not args.skip_ablation:
        ablation(provider, model)
    growth(provider, model, **({"clear_old_results": False} if args.keep_tool_results else {}))


if __name__ == "__main__":
    main()
