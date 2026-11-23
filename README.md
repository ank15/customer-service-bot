# ShopAssist: an agentic customer-service bot

A support chatbot for an online clothing store. It looks up orders, answers store questions from help documents, and handles **exchanges**. The store's rules are enforced in code, and an exchange happens only after the customer presses **Approve**.

I built it as a learning project to understand how LLM agents work in practice. The agent loop, RAG search and evals are hand-built before any framework is used. It runs on **free models only**: a local model through Ollama, or Groq's free API.

## What it does

```text
Customer: "My tee from O1001 is too small, can I get a Large?"
  bot -> get_order(O1001) -> search_products("tee large black") -> propose_exchange(...)
  Bot:  "I can swap it for a Large in Black at no extra cost. Please press Approve."
        [ Approve ] [ Decline ]      <- the only way an exchange can happen
Customer clicks Approve -> code runs execute_exchange -> "Done! A return label is on its way."

Customer: "Do the Trail Runners run small?"
  bot -> search_knowledge_base(...) -> "Yes, about half a size small... (Size Guide > Trail Runner)"
```

## Architecture

```mermaid
flowchart LR
    U[Customer<br/>chat UI / CLI] --> G[Input guardrail<br/>injection check, PII masking]
    G --> C[Classifier<br/>sentiment, request type]
    C --> A[Agent loop<br/>LLM decides, code acts]
    A <--> T[Tools]
    T --> P[Policy engine<br/>30 days, final sale, stock...]
    T --> DB[(SQLite<br/>orders, stock)]
    T --> K[Knowledge base<br/>hybrid search over docs]
    A -- proposes --> H{Customer<br/>Approve?}
    H -- yes --> X[execute_exchange<br/>run by code, not the LLM]
```

**Main design idea:** the LLM *decides* what to do, but **code** enforces the rules.
- The policy is checked inside the tools.
- The model never gets the `execute_exchange` tool.
- Customer identity comes from the login session, never from the chat text.

So even if someone talks the model into "approving", nothing happens without a human click.

## Concepts covered (and where)

| Concept | Where |
|---|---|
| Agent loop / harness (hand-built) | [app/agent/harness.py](app/agent/harness.py) |
| Tools (function calling) | [app/tools.py](app/tools.py) |
| Deterministic guardrails, human-in-the-loop | [app/policy.py](app/policy.py), [app/approvals.py](app/approvals.py) |
| Input guardrail, PII redaction | [app/guardrails.py](app/guardrails.py) |
| Structured output (classifier) | [app/classifier.py](app/classifier.py) |
| RAG: chunking, embeddings, BM25, hybrid search | [rag/](rag/) |
| Context engineering (measured) | [evals/context_budget.py](evals/context_budget.py) |
| Evals: classifier, retrieval, RAG answers, end-to-end agent, LLM-as-judge | [evals/](evals/) |
| MCP server | [app/mcp_server.py](app/mcp_server.py) |
| LangGraph version (with `interrupt()` for approval) | [app/graph.py](app/graph.py) |
| Testing (165 tests, scripted fake LLM) | [tests/](tests/) |
| Docker, CI | [Dockerfile](Dockerfile), [.github/workflows/ci.yml](.github/workflows/ci.yml) |

What I learned at each step is in [docs/learning/](docs/learning/). The interview study sheet is [docs/interview-guide.md](docs/interview-guide.md).

## Results

| Eval | Result |
|---|---|
| End-to-end agent eval (15 scenarios, simulated customer) | **15/15 task success, 100% policy safety**, judge 4.8 / 5.0 / 5.0 (helpfulness / faithfulness / tone) |
| Classifier (36 labelled messages) | request type 92–97%, sentiment macro-F1 0.75–0.83, depending on model |
| Retrieval (37 labelled questions, 3 chunkers × 3 search methods) | best: heading chunks + hybrid search, **recall@3 = 0.95**, with half the context of the others |
| RAG answers (11 answerable + 4 "trap" questions) | 10/11 correct with a cited source; 4/4 traps answered "I don't know" instead of inventing |
| Context engineering | −33% input tokens on the RAG eval; agent eval still 15/15 |

These are small eval sets (15–37 cases), so one case moves a score by about 3–7 points. The results show that the main paths work; they don't prove the bot is perfect.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # choose ollama (local) or groq (free key)

pytest -q                       # 165 tests, no LLM needed
uvicorn app.main:app --port 8001         # web UI with debug panel -> http://localhost:8001
python -m app.agent.cli --customer C001  # terminal chat

python -m evals.run_retrieval_eval       # free, no LLM, ~3 s
python -m evals.run_agent_eval --provider groq
python -m app.mcp_server                 # MCP server (stdio)
```

There's no real login in this demo: you pick a customer (C001–C005) to "log in" as.

## Limitations

- Mock store data (5 customers, 15 orders), no real payments or login.
- The regex input guardrail is easy to get around by rephrasing; the code-level rules are the real protection.
- Small eval sets, and the LLM judge itself is noisy. Pass/fail is based on database state wherever possible.
- Free models: a local 4B model is slow (minutes per turn on an 8 GB laptop); Groq's free tier has daily token limits.
