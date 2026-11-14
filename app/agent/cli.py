"""Chat with the agent in the terminal (until the web UI exists).

    .venv/bin/python -m app.agent.cli --customer C001
    .venv/bin/python -m app.agent.cli --customer C002 --provider groq --debug

When the agent proposes an exchange you're asked to approve it: that stands in
for the Approve/Decline button of the web UI.
"""

from __future__ import annotations

import argparse
import json

from app import config, db
from app.agent.harness import Agent, TurnResult
from app.llm import get_provider

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"


def show(result: TurnResult, debug: bool) -> None:
    c = result.classification
    if c:
        lab = c.label
        print(f"{DIM}  [{lab.sentiment} | {lab.request_type} | urgency {lab.urgency}]{RESET}")
    for s in result.steps:
        mark = "x" if s.is_error else "->"
        print(f"{DIM}  {mark} {s.tool}({json.dumps(s.arguments)}){RESET}")
        if debug:
            print(f"{DIM}     {json.dumps(s.result)[:300]}{RESET}")
    u = result.usage
    print(f"{DIM}  [{u.input_tokens} in / {u.output_tokens} out tokens, {u.seconds:.1f}s, "
          f"stop={result.stop_reason}]{RESET}")
    print(f"{BOLD}ShopAssist:{RESET} {result.reply}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--customer", default="C001", help="C001..C005 (see app/data/seed.json)")
    ap.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "groq"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-classifier", action="store_true", help="faster: skip sentiment")
    ap.add_argument("--debug", action="store_true", help="show tool results")
    args = ap.parse_args()

    conn = db.connect()
    db.init_db(conn)   # fresh mock store every run
    agent = Agent(conn, get_provider(args.provider), args.model,
                  use_classifier=not args.no_classifier)
    session = agent.new_session(args.customer)
    name = conn.execute("SELECT name FROM customers WHERE id = ?", (args.customer,)).fetchone()[0]
    print(f"Simulated login: you are {BOLD}{name} ({args.customer}){RESET}. In a real store the "
          "website login decides this, never the chat.\n"
          f"Model: {args.provider}/{agent.model}. Ctrl+C or 'quit' to exit.\n")

    while True:
        try:
            text = input(f"{BOLD}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit"):
            break
        if not text:
            continue
        result = agent.run_turn(session, text)
        show(result, args.debug)
        while result.pending_action:
            p = result.pending_action
            ans = input(f"{BOLD}[Approve exchange: {p['summary']}, "
                        f"{p['price_difference']} ({p['price_difference_meaning']})? y/n]{RESET} ")
            result = agent.handle_approval(session, p["pending_action_id"],
                                           ans.strip().lower().startswith("y"))
            show(result, args.debug)

    u = session.usage
    print(f"\nSession total: {u.input_tokens} in / {u.output_tokens} out tokens, "
          f"{u.seconds:.1f}s, would cost ~${u.est_cloud_cost_usd:.4f} on a paid API.")


if __name__ == "__main__":
    main()
