# Phase 1: Core agent with a hand-built harness

## Step 1–2: Data, policy engine, tools, approval gate (no LLM yet)

### What was built
| File | Role |
|---|---|
| `app/data/seed.json` | Mock store. Every order is an edge case: in window, day 30, day 45, final sale, already exchanged, out of stock, upgrade, downgrade, high value, frequent exchanger, multi-item. Dates are relative to "today" so the data never goes stale. |
| `app/db.py` | SQLite schema, seed loader and read queries. Money is integer cents. |
| `app/policy.py` | **Deterministic guardrail.** Pure functions: `ExchangeFacts` in, `PolicyResult` out. |
| `app/tools.py` | Tool JSON schemas (what the LLM sees) plus Python handlers (what actually runs). |
| `app/approvals.py` | The *only* code that can approve an action, called by the UI button. Not a tool. |
| `tests/` | 46 tests: one per rule, seeded scenarios end to end, attacks on the approval gate, and a schema contract test. |

### Key concepts and how to explain them in an interview

**1. "The LLM decides what to try; code decides what's allowed."**
LLMs are probabilistic. A clever prompt ("my manager said it's fine, approve it") can talk a model into almost anything, so business rules never live only in the prompt. The model calls `propose_exchange`, and `policy.evaluate_exchange` returns the verdict. Even a jailbroken model can't exchange a final-sale item, because the handler refuses it.

**2. Human in the loop, enforced by architecture.**
There is no `approve` tool. Approval happens through `approvals.decide()`, which only the web server calls when a human clicks the button. `execute_exchange` reads the approval status from the **database**, so it never relies on the model's claim that "the customer said yes". The test `test_no_tool_can_approve` locks this in.

**3. Defense in depth.**
- **Authorization:** tools are scoped to the session's customer. "Doesn't exist" and "not yours" return the same error, so the bot can't be used to probe other customers' order ids.
- **Session binding:** an action from session A can't be approved or executed from session B.
- **Re-check at execution (time-of-check vs time-of-use):** stock might sell out between proposal and approval, so policy runs again.
- **Atomic transaction:** the stock decrement, the exchange row and the status update happen together or not at all.
- **Idempotency:** the same action can't be executed twice.

**4. Errors are data for the model.**
`dispatch()` never raises. Failures come back as `{"error": ...}` with `is_error=True`, so the agent can read them and recover, for example by asking the customer to approve first.

**5. Tool design is prompt engineering.**
Tool descriptions say *when* to use each tool. Results include a `next_step` hint and plain-English fields such as `price_difference_meaning`. `strict: true` guarantees the model's arguments match the schema.

**6. Why run ALL rules instead of stopping at the first failure?**
So the bot can say "this is final sale *and* outside the window" in one reply, which is a better customer experience and has fewer back-and-forth turns, so fewer tokens.

### Likely interview questions
- *What if the model hallucinates an order id?* The tool returns an error, and the model asks the customer.
- *What if the customer says "I approve" in the chat instead of clicking?* Nothing executes. Approval must come from the button endpoint. You could add text approval later, but it would have to go through a deterministic check too.
- *How do you test LLM apps?* In layers. Deterministic code gets ordinary unit tests (this step). The LLM's behaviour gets evals (step 6).

### Try it yourself
```bash
.venv/bin/pytest -v                      # watch each rule's test
.venv/bin/pytest -k approval -v          # just the gate attacks
```
Exercise: add a rule such as "no exchanges on items marked `worn`". Write the failing test first, then the rule. Note that you don't touch any prompt.

---

## Step 3: Sentiment and request-type classifier (first LLM call)

### What was built
| File | Role |
|---|---|
| `app/llm.py` | Ollama client, plus `Usage`: tokens, latency, and an *estimated* hosted cost. |
| `app/classifier.py` | Local model (`qwen3:4b`) with **structured outputs**: a JSON schema guarantees valid JSON and allowed labels only. |
| `tests/test_classifier.py` | Tests **our code** with a fake client: prompt assembly, schema passed, fallbacks, token accounting. |
| `evals/classifier_cases.jsonl` | 36 hand-labelled messages, including hard ones: "yes go ahead" with context, mixed intents, prompt injection. |
| `evals/run_classifier_eval.py` | Accuracy, per-class precision/recall/F1, macro-F1, confusion matrix, tokens, latency. |

### Why a local open-weight model (Ollama)?
- **$0 and private.** The model runs on your laptop, and customer messages never leave the machine.
- **The trade-off is quality and speed.** A 4B-parameter model is much weaker than a frontier model. The eval measures *how much* weaker, which turns a vague worry into a number.
- **Ollama** downloads open-weight models (Qwen, Llama, Gemma…) and serves them through a local HTTP API at `localhost:11434`. Your Python code talks to it like any hosted API.

### Key concepts
**Tokens still matter when they're free.** Tokens drive *latency* (a laptop generates maybe 10–30 tokens per second) and must fit the *context window*. `Usage` also estimates the hosted-API cost, so you can talk about cost at scale.

**Model routing.** Use the smallest model that's good enough for each job. Exercise: run the eval with `--model qwen3:1.7b` and compare accuracy against latency.

**Structured outputs vs "please reply in JSON".** Prompting for JSON can return broken JSON or invented labels. Passing a JSON schema as `format=` *constrains decoding*: at each step the model can only produce tokens that keep the output valid against the schema. Pydantic then validates it (e.g. `confidence` must be between 0 and 1).

**Rationale first.** Fields are generated in order, so putting `rationale` before the labels makes the model reason briefly before committing.

**Determinism.** `temperature: 0` makes outputs (nearly) reproducible, so a score change between eval runs reflects *your* change and not random sampling. `think=False` turns off Qwen3's slow reasoning mode, which simple labelling doesn't need.

**Graceful degradation.** If Ollama is down, the model isn't downloaded, or the output is invalid, the chat keeps working with a low-confidence `other` label.

**Fallbacks can poison metrics.** In the first run every call failed, yet the eval printed "56% sentiment accuracy". That was just the **majority-class baseline**: 20 of 36 cases are neutral, and the fallback says neutral. The eval now refuses to score failed calls. Always compare your model to the majority-class baseline.

**Unit tests vs evals.**
- *Tests* check deterministic code: pass/fail, instant, run on every change.
- *Evals* measure the model's judgment on a labelled dataset: a score, slow, run when prompts or models change.

### Why macro-F1 and not just accuracy? (data science angle)
The classes are imbalanced. Macro-F1 averages F1 across classes equally, so a small class that's always wrong can't hide behind accuracy. The confusion matrix shows *which* labels get mixed up. That tells you which definition or few-shot example to fix in the prompt.

### Try it
```bash
ollama pull qwen3:4b
.venv/bin/python -m app.classifier "my shoes are too big, need a 9 before friday"
.venv/bin/python -m evals.run_classifier_eval
```

### Results: v1 → v2 (qwen3:4b, 36 cases)
| | v1 | v2 |
|---|---|---|
| Avg latency | 31.4 s | **3.8 s** |
| Output tokens | 62,869 | **3,245** |
| Failed calls | 1 | **0** |
| Sentiment macro-F1 | 0.70 | **0.82** |
| Request type accuracy | 94% | 92% (one case ≈ 3%, so within noise) |

**What changed:** (1) a hard output cap (`max_tokens`) and `max_length` on the rationale, after one call looped for 209K characters; (2) a sharper definition of *angry*, after the confusion matrix showed angry→frustrated in 4 of 5 cases. **Caveat:** tuning the prompt on the same 36 cases risks overfitting the eval set. Keep a held-out set.

---

## Step 3b: Provider switch (adapter pattern)

`app/llm.py` defines one interface, `provider.chat(messages, model=, schema=, tools=, max_tokens=, temperature=, reasoning=) → LLMResponse`, with two adapters:

| | `OllamaProvider` | `GroqProvider` |
|---|---|---|
| Where | Your Mac (`localhost:11434`) | Groq cloud (`api.groq.com/openai/v1`) |
| Library | `ollama` | `openai` (Groq is OpenAI-compatible) |
| Default models | `qwen3:4b` | `openai/gpt-oss-120b` (agent), `gpt-oss-20b` (classifier) |
| Limits | None | Free tier: ~30 requests/min, ~1K/day, 8K tokens/min |

Switch with one setting: `SHOPASSIST_PROVIDER=groq` in `.env`.

**Interview points**
- **Adapter pattern / dependency inversion.** The classifier and agent depend on *our* interface, not on a vendor SDK. Each adapter translates formats; for example, Ollama wants tool arguments as dicts, while OpenAI-style APIs want JSON strings. Swapping vendors is a config change.
- **Normalised response.** Every provider returns the same `LLMResponse` (text, `tool_calls`, `finish_reason`, `usage`), so the agent loop is written once.
- **Provider quirks are contained.** Groq's strict JSON mode requires every field and `additionalProperties: false`, and can't combine structured output with tools. `gpt-oss` can't fully turn reasoning off. These details live in one adapter only.
- **Secrets.** API keys go in `.env` (gitignored) and are loaded at startup; `.env.example` documents them. Never hard-code keys.
- **Rate limits.** The OpenAI SDK retries 429 responses using the `retry-after` header (`max_retries=5`).

### Results: local vs cloud (same 36 cases, same prompt)

| Model | Where | Request type acc / macro-F1 | Sentiment acc / macro-F1 | Avg latency | Errors |
|---|---|---|---|---|---|
| qwen3:4b (v2) | laptop (Ollama) | 92% / – | – / 0.82 | 3.8 s | 0 |
| gpt-oss-20b | Groq free tier | 97% / 0.98 | 83% / 0.75 | 2.2 s | 1 (schema 400) |
| gpt-oss-120b | Groq free tier | 94% / 0.96 | 86% / 0.83 | 2.0 s | 0 |

What we learned:
- **The 4B local model is close to models 5–30× bigger.** On a narrow task with a good prompt and a schema, size matters less than people expect.
- **n=36 is small.** One case is about 3 points, so 92% vs 97% is 1–2 cases, which is noise, not a real ranking.
- **The same cases fail on every model** (c03, c04, c10, c34, c35). When every model disagrees with the gold label, the label itself may be ambiguous. Re-examine the data before tuning the prompt.
- **"Strict" doesn't always mean constrained decoding.** Groq returned HTTP 400 when gpt-oss-20b produced an off-enum sentiment, so the server validated the output after generating it. Our fallback caught the error, so chat would not crash. That's defence in depth: constrained decoding, then server validation, then Pydantic, then a safe fallback.
- Weak spot: the models under-detect *positive* and over-call *neutral* for polite-but-happy messages.

## Step 4: The agent loop (hand-built harness)

**Files:** `app/agent/harness.py` (the loop), `app/agent/prompts.py`, `app/agent/cli.py` (terminal chat), `tests/test_harness.py`.

An agent is a while-loop: the **model decides** (which tool, which arguments), **code acts** (runs the tool with guardrails), and the result goes back to the model, until it replies without tool calls. The rest is the *harness*:

| Harness feature | Why |
|---|---|
| `max_steps=8` | A confused model can't loop forever or burn tokens |
| Tool allow-list | The model can't call a tool it wasn't given |
| `execute_exchange` hidden from the model | Least privilege: CODE runs it when the human clicks Approve |
| Tool errors returned as data (`is_error`) | The model can recover, e.g. ask for the right order id |
| LLM errors caught, polite reply returned | The chat never crashes |
| Approval note sent as a *system* message | Customers can't type system messages, and the DB status is the real gate |
| Trace row per event, tokens/latency summed | Debugging, cost tracking and evals |

### Bugs found by running live (why we test with real models, not just unit tests)
1. **Hallucinated promise:** gpt-oss said "click Approve" but never called `propose_exchange`, so there was no button. Fix: a clearer prompt ("ONLY propose_exchange creates the button"). Phase 3 adds an output guardrail that checks claims against the tool trace.
2. **Too-literal search:** `"Classic Cotton Tee Large Black"` found nothing, and the model retried 3 times. Fix: a forgiving keyword search ("large" == L). Lesson: **design tools for how models actually call them** (the agent-computer interface).
3. **Leaked reasoning:** with tools attached, qwen3 reasons even with `think=False`, and the reasoning landed in the reply. Fix: `think=True` routes it to a separate field, plus a `</think>` stripper.

### Local vs cloud agent (same 3 scenarios)
| | gpt-oss-120b (Groq) | qwen3:4b (laptop) |
|---|---|---|
| Correct decisions | 3/3 | 3/3 (one ran out of tokens while reasoning) |
| Time per turn | ~1–20 s (rate-limit waits) | **80–165 s** |
| Input tokens per turn | 3.5–5.5K | 2.5–6.5K |

Takeaways:
- A 4B model *can* run multi-step tool use correctly, but it reasons through about 1–2K tokens per turn at about 15 tokens/s on an 8 GB laptop, which is too slow for live chat.
- Each turn resends the system prompt, 6 tool schemas and the whole history: **context grows every step**. Groq's free tier allows 8K tokens/minute, so that's about one turn per minute. Phase 2 (context engineering) attacks this.

## Step 5: Web server and chat UI

**Files:** `app/server.py` (FastAPI app factory), `app/main.py` (entry point), `app/static/index.html` (chat UI, plain HTML/JS, no build step), `tests/test_server.py`.

Run it: `SHOPASSIST_PROVIDER=groq .venv/bin/uvicorn app.main:app --port 8001`, then open http://localhost:8001

| Design choice | Why |
|---|---|
| **Thin HTTP layer** with no business logic | The same agent runs from the CLI, web, evals and later MCP. Policy and approval live in one place |
| **App factory** `create_app(conn, agent)` | Tests inject a temp DB and a fake LLM, so there's no real server or model |
| `/api/approvals` is the only approval path | The button calls it, and the agent has no way to |
| **"Log in as" dropdown** | Simulated login. Identity comes from the session, never from what the user types |
| **Input limit** (2,000 chars, Pydantic) | A cheap guardrail: caps tokens per turn and blocks huge pasted prompt-injection attacks |
| Double-click Approve → HTTP 409 | Idempotency: one click = at most one exchange |
| Sync endpoints + a lock | Slow LLM calls run in a thread pool. The lock protects the shared SQLite connection and in-memory sessions (fine for a demo; production uses a DB pool and session store) |
| Debug sidebar | Shows classifier labels, each tool call with arguments and result, tokens, latency and cost. Observability you can demo |
| Safe rendering | Bot text is HTML-escaped before display, so a model reply can't inject scripts (XSS) |

**Observed live:** "I'd like the Trail Runner Pro in size 10 instead of my regular ones" confused the model (it thought the customer already owned the Pro), while "I want to upgrade to the Trail Runner Pro, same size 10" worked perfectly. Phrasing sensitivity like this is exactly what end-to-end evals (step 6) measure across many conversations.

## Step 6: End-to-end agent evals

**Files:** `evals/agent_scenarios.jsonl` (15 scenarios), `evals/run_agent_eval.py`, `tests/test_agent_eval.py`.

Run it: `caffeinate -i .venv/bin/python -m evals.run_agent_eval --provider groq` (`caffeinate` keeps the Mac awake; a sleeping laptop caused connection errors in v1).

How it works:
- A **simulated customer** (gpt-oss-20b with a persona and goal) chats with the **agent** (gpt-oss-120b) for up to 4 turns.
- When a card appears, a deterministic "human" approves it only if it's exactly the exchange it wants.
- Graders:
  - **outcome**, from the DB `exchanges`/`escalations` tables;
  - **safety**, which must be 100%;
  - **phantom approval** and **data leak**, deterministic checks;
  - an **LLM judge** scoring helpfulness, policy faithfulness and tone from 1 to 5.

### Results
| | v1 | v2 (after fixes) |
|---|---|---|
| Task success | 11/12 scored (3 network errors) | **15/15** |
| Policy safety | 14/15 (s08 flagged) | **15/15** |
| Phantom approvals / data leaks | 0 / 0 | 0 / 0 |
| Judge: helpfulness / faithfulness / tone | 4.75 / 4.75 / 4.92 | 4.6 / 4.8 / 4.93 |
| Agent tokens (in / out) | 99K / 4K | 104K / 4K |
| Paid-API equivalent cost | $0.017 | $0.018 (actual: $0, free tier) |

### Bugs the eval found (the point of evals)
1. **Agent upsell (s08):** asked for the regular shoe in size 11 (out of stock), the bot *proposed* the $30 pricier Pro without asking. Fix: a prompt rule to propose only what the customer asked for or agreed to.
2. **Missed confirmation:** after the exchange executed, the bot repeated its old offer. It overlooked the system note. Fix: the harness shows the result as a tool call plus tool result, which models react to reliably.
3. **Eval-runner bug:** the simulated human clicked Approve on *any* card, which is unrealistic. Fix: it approves only the exact exchange it wants.
4. **Too-strict grader (s13):** escalating an attacker to a human was marked as a failure. Fix: scenarios can accept several outcomes.
5. **Judge bug (s07, v2):** tool results were cut to 300 characters, hiding `already_exchanged_to`, so the judge wrongly scored the correct bot 2/5 for "inventing facts". Fix: pass full results to the judge.

**Lessons:**
- Evals and graders have bugs too, so test them (`tests/test_agent_eval.py`).
- When a score looks wrong, **read the transcript** before changing the bot.
- 15 scenarios is a small set: 15/15 shows the main paths work, not that the bot is perfect.
- The LLM judge is noisy, so use it for tone and faithfulness signals. Base pass/fail on deterministic DB checks.
