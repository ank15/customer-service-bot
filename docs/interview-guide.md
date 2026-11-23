# Interview guide: ShopAssist

For each concept: **what it is** in plain words, **where it is in my project**, and **likely questions** with short answers. Details are in [docs/learning/](learning/).

---

## 1. The 60-second pitch

> I built a customer-service bot for a clothing store that can look up orders, answer questions from the store's help documents, and do exchanges. The interesting part is safety: the LLM decides what to do, but the store rules are enforced in Python, and an exchange only happens when the customer clicks Approve. The model doesn't even have the execute tool. I built the agent loop and the RAG search by hand first, to understand them, then rebuilt the agent in LangGraph to compare. I tested it with evals: a simulated customer runs 15 scenarios end to end and I grade the database state. It passes 15 out of 15 with 100% safety. I also measured retrieval for 3 chunking strategies and 3 search methods. Everything runs on free models.

**Good stories to tell** (each one is a real bug, how I found it, and the fix):
1. **The approval was ignored:** after an approved exchange, the model sometimes didn't confirm it. Models overlook system notes but react to tool results, so I report the approval as a tool call plus its result. When I rebuilt the agent in LangGraph, the live test found the same bug again.
2. **The eval was wrong, not the bot:** the judge only saw tool results cut to 300 characters, so it accused the bot of inventing facts. Lesson: test your graders too.
3. **Shortening the prompt caused a hallucination:** after I cut the prompt by 25% to save tokens, the bot started saying "we don't offer a warranty" (invented). The words "say you don't know" had been lost. The RAG eval caught it. Lesson: a prompt cut is a behaviour change, so re-run the evals.
4. **A wrong answer came from an unclear document:** "30 vs 14 days" was not a retrieval bug. The document was ambiguous, and one added sentence fixed it.

---

## 2. Core concepts

### LLM and tokens
- **What:** a model that predicts the next token. A token is about ¾ of an English word (about 4 characters). You pay, and wait, per token, both input and output.
- **Mine:** `Usage` in [app/llm.py](../app/llm.py) tracks tokens and latency for every call; the UI shows them.
- **Q: Why care about tokens if the model is free?** Latency (a laptop generates about 15 tokens/s), the context window limit, free-tier limits (I hit Groq's 200K tokens/day), and cost at scale.

### Context window and context engineering
- **What:** everything the model sees in one call: system prompt, tool definitions, history, retrieved passages. Context engineering means choosing what goes in.
- **Mine:** I *measured* first ([evals/context_budget.py](../evals/context_budget.py)). Every call carries 1,230 tokens of fixed overhead, and the agent resends everything on each step. Then:
  - old search results are cleared from history;
  - tool results are compact JSON;
  - the prompt is 25% shorter.

  Result: −33% input tokens on the RAG eval.
- **Q: What's the trade-off of clearing history?** The model may need the information again (so I keep order ids), and editing old messages breaks prefix caching.

### Agent, agentic AI, harness
- **What:** an agent is an LLM in a loop: it decides on an action (a tool call), code runs it, the result goes back, and it repeats until it can answer. The **harness** is the code around that loop.
- **Mine:** [app/agent/harness.py](../app/agent/harness.py). The harness adds:
  - a step limit (8);
  - a tool allow-list;
  - tool errors returned as data, so the model can recover;
  - a polite reply if the LLM is down;
  - a trace log of every step;
  - the approval step.
- **Q: Agent vs workflow?** In a workflow, code fixes the steps. In an agent, the model chooses them. I use an agent for the conversation, but fixed code for anything risky (approval and execution).

### Tools / function calling
- **What:** you describe functions with a JSON schema; the model replies with "call get_order with {order_id: O1001}"; *your* code runs it.
- **Mine:** 8 tools in [app/tools.py](../app/tools.py). Every tool checks that the order belongs to the logged-in customer.
- **Q: How do you stop the model from doing something dangerous?** Least privilege: it never gets `execute_exchange`. The policy is checked inside the tools. Identity comes from the session, never from the chat.

### Guardrails
- **What:** checks that keep the bot safe. There are two kinds: **deterministic** (code rules) and **input/output filters**.
- **Mine:**
  - the policy engine ([app/policy.py](../app/policy.py)) checks the 30-day window, final-sale items, one exchange per item, stock, and orders over $500 needing a human;
  - human approval;
  - an input guardrail ([app/guardrails.py](../app/guardrails.py)): regex for prompt injection, which blocks the message before the LLM, and masking of email, phone and card numbers in logs.
- **Q: Is the regex guardrail enough?** No: rephrasing gets past it. It's a cheap first layer. The real guarantee is that code can't execute without a human click, whatever the model is told.

### Structured output
- **What:** forcing the model to answer in a JSON schema instead of free text.
- **Mine:** the classifier ([app/classifier.py](../app/classifier.py)) returns sentiment, request type, urgency and confidence, validated with Pydantic, with a safe fallback when it fails.

### Human-in-the-loop
- **Mine:** `propose_exchange` creates a pending action, and the UI shows Approve/Decline. Only the button's endpoint sets the action to "approved", and `execute_exchange` re-checks that status *and* the policy.

---

## 3. RAG (Retrieval-Augmented Generation)

- **What:** look it up first, then answer: search the documents, put the best passages into the prompt, and answer from them with a citation. It reduces made-up answers and keeps answers up to date without retraining.
- **Mine:** [rag/](../rag/): 6 markdown help documents → chunks → embeddings plus BM25 → hybrid search → the `search_knowledge_base` tool.

| Term | Plain meaning | In my project |
|---|---|---|
| **Chunk** | A passage small enough to search and put into the prompt | 3 strategies: fixed 500 chars with overlap, paragraph, heading (heading path inside the text) |
| **Embedding** | Text turned into a vector (384 numbers); similar meaning → similar direction | bge-small, local via fastembed, no PyTorch |
| **Cosine similarity** | Angle between two vectors. With normalised vectors it's just a dot product | `matrix @ query` in [rag/index.py](../rag/index.py) |
| **Vector DB** | Stores vectors and finds the nearest ones fast (approximate search for millions) | I used numpy brute force: 43 chunks don't need a DB |
| **BM25** | Keyword search: rare shared words score high | Hand-written in [rag/bm25.py](../rag/bm25.py) |
| **Hybrid search** | Combine keyword and vector results with Reciprocal Rank Fusion (uses ranks, not scores) | Best recall@3 = 0.95 |
| **recall@k / MRR** | Was the right passage in the top k? How high was it ranked? | [evals/run_retrieval_eval.py](../evals/run_retrieval_eval.py) |

- **Q: Which chunking is best?** I measured instead of guessing. Heading chunks plus hybrid search had the best recall *with half the context*. All methods do well on keyword-style questions; they differ on paraphrased ones.
- **Q: Why hybrid?** Embeddings miss exact terms ("$5.95", product names); BM25 misses meaning ("shoes" vs "Trail Runner"). Combining them covers both.
- **Q: How do you know the bot uses the passages correctly?** The RAG answer eval:
  - a key fact present (regex) and a cited source;
  - **trap questions** the documents can't answer, where the bot must say "I don't know";
  - an LLM judge that checks every claim against the passages (groundedness).
- **Q: Agentic RAG vs classic RAG?** In classic RAG, code searches on every message. In mine, the model decides when to search, so exchange chats cost no extra tokens. The trade-off: it can forget to search, and one case still does.

---

## 4. Evals and testing

- **Tests vs evals:** tests check *my code* with a scripted fake LLM; they're deterministic, fast and free (165 tests). Evals check *the model's behaviour*; they're probabilistic, so you look at scores across many cases.
- **My evals:**
  1. **Classifier:** accuracy, macro-F1 and a confusion matrix, compared across 3 models.
  2. **Retrieval:** recall@k and MRR, no LLM involved.
  3. **RAG answers:** correctness, citations, traps and groundedness.
  4. **End-to-end agent:** an LLM plays the customer; I grade the **database state** (was the exchange really executed?), safety (must be 100%) and leaks; an LLM judge scores tone and faithfulness.
- **Q: Why grade the database and not the reply?** "Your exchange is done!" is easy to say. The `exchanges` table is the ground truth.
- **Q: What is LLM-as-judge and what's wrong with it?** A second LLM scores answers against a rubric. It's noisy: mine gave different verdicts on the same answer at temperature 0. So I use it as a signal and base pass/fail on deterministic checks.
- **Q: Biggest lesson?** Evals have bugs too: a truncated judge input, a regex missing "½", a fallback reply counted as a correct answer. Check failures by hand before trusting a number.
- **Q: Macro-F1, why?** The classes are imbalanced (most messages are neutral). Accuracy can hide a class that's always wrong; macro-F1 can't.

---

## 5. Frameworks, MCP, multi-agent

### LangGraph
- **What:** a library for building agents as graphs: nodes are steps, edges are routing, and a checkpointer saves the state.
- **Mine:** [app/graph.py](../app/graph.py) is the same agent as a graph: `guard → agent ⇄ tools → approval`. The approval node calls `interrupt()`: the graph pauses and its state is saved; `Command(resume=True)` continues it after the click.
- **Q: Why build by hand first?** So I know what the framework does for me: the loop, state, persistence, pause and resume. The safety rules (tools, policy, approvals) were reused unchanged; only the control flow moved.
- **Q: What does LangGraph give you over your loop?**
  - an explicit graph you can draw;
  - checkpointing (a SQLite or Postgres saver would survive restarts; my hand-built sessions are in memory);
  - built-in human-in-the-loop;
  - easier branching into multiple agents.

### MCP (Model Context Protocol)
- **What:** a standard protocol for exposing tools to *any* AI app (Claude Desktop, IDEs, other agents). Write the tool once, use it from any client: "USB-C for AI tools".
- **Mine:** [app/mcp_server.py](../app/mcp_server.py) exposes 5 **read-only** tools over stdio, and it's tested with a real MCP client. It calls the same `dispatch`, so ownership checks are identical.
- **Q: Why read-only?** Exchanges need a human Approve click, and a generic MCP client has no such button. Least privilege.

### Multi-agent and subagents (explained, not built)
- **Multi-agent:** several specialised agents (for example Triage → Exchange agent, Knowledge agent, Escalation agent), each with its own prompt and fewer tools; a supervisor routes between them.
  - **In my project:** the classifier already acts like a triage step, and in LangGraph each specialist would be one node.
  - **Why I didn't:** with 8 tools one agent works (15/15). Multi-agent adds latency, tokens and more ways to fail. Split only when one agent's prompt or tool list gets too big.
- **Subagent:** the main agent hands an isolated job to a helper with a **fresh, empty context** and gets back only a short summary. For example, "research this multi-document policy question". This keeps the main context small.
  - **Link to my measurements:** the history is resent on every call, which is exactly why isolating big lookups helps.

### Skills (explained, not built)
- **What:** procedure packs (for example a `SKILL.md` for "how to handle a complaint"). Only a skill's name and one-line description sit in the prompt; the full text is loaded when needed. That's *progressive disclosure*, and it saves tokens.
- **In my project:** my system prompt has the exchange procedure built in (rules 2–4). With many procedures, I'd move each into a skill loaded through a `load_skill` tool. My context measurements show why: every prompt token is paid on every call.

---

## 6. Deployment

- **Docker** ([Dockerfile](../Dockerfile)): the app plus dependencies in one image; the embedding model is downloaded at build time; the API key is passed as an environment variable, never baked into the image.
- **CI** ([.github/workflows/ci.yml](../.github/workflows/ci.yml)): on every push it runs ruff, the 165 tests and the retrieval eval (all free, no API key), then builds the Docker image. LLM evals run by hand, because they use quota and take minutes.
- **Secrets:** keys live in `.env`, which is gitignored and never committed.
- **Q: How would you deploy it for real?** Host the container (Render, Cloud Run), add a real login instead of the customer picker, use a real database and a persistent checkpointer for sessions, and add tracing and monitoring (Langfuse or OpenTelemetry). Run the agent eval before each release with safety required at 100%.

---

## 7. Honest limitations (say these before they ask)
- Small eval sets (15–37 cases): one case moves a score by about 3–7 points.
- Mock data, simulated login.
- The regex guardrail is easy to get around; the code-level rules are the real protection.
- One known RAG failure: "Can you hem my jeans?" answers without searching. Fix idea: an output check that every claim is backed by a tool result.
- Free-tier limits shaped the work (daily token caps, slow local model).
