# Phase 2: RAG and Context Engineering

**Goal:** the bot answers questions from store documents (size guide, shipping, care, FAQ) instead of saying "I don't know" or making things up.

**RAG = Retrieval-Augmented Generation:** *look it up first, then answer.*
```
question -> search the documents -> top passages -> LLM answers USING them (and cites them)
```

Setup decision: **fastembed** (ONNX runtime, about 250 MB) instead of sentence-transformers with PyTorch (about 2 GB). It runs the same embedding models; it just skips PyTorch, which is only needed for training.

## Step 1: Knowledge base
`knowledge/*.md` holds 6 documents: exchange policy, returns and refunds, shipping, size guide, product care, and FAQ.
- The numbers match `app/config.py` (30 days, $500 review, 3 exchanges in 90 days). The docs *explain* the policy, while the code still *enforces* it.
- Some answers span two documents on purpose ("Can I swap the Trail Runner for the Pro?" needs the exchange policy *and* the size guide), so we can test multi-passage retrieval.

## Step 2: Chunking
`rag/chunkers.py` holds 3 strategies. Run `python -m rag.chunkers size-guide` to see them side by side.

| Strategy | How | Corpus | Weakness seen |
|---|---|---|---|
| fixed | Every 500 chars, 100 overlap | 26 chunks, ~435 chars | Cuts mid-table ("9–41 \| 28 \|") and mid-sentence |
| paragraph | Split on blank lines, merge up to 600 chars | 21 chunks, ~444 chars | The "runs half a size small" chunk lost its "## Trail Runner" heading, so which shoe is it? |
| heading | One chunk per section, heading path *inside* the text | 43 chunks, ~234 chars | More, smaller chunks; a short section can lack detail |

Key ideas:
- **Overlap** in fixed chunking: a sentence cut at one boundary appears whole in the next chunk.
- **Contextual headers:** putting "Size Guide > Trail Runner" into the chunk text means the embedding (step 3) knows what the passage is about. A simple trick that often beats fancier methods.
- **Chunk size trade-off:** big chunks give noisy, "averaged" embeddings and more tokens; small chunks lose context.
- We don't pick a winner by opinion. Step 4 measures retrieval quality for each strategy.

## Step 3: Embeddings and vector search
`rag/embed.py` holds the embedder, `rag/index.py` the vector index (hand-built with numpy), and `rag/demo.py` a demo. Run `python -m rag.demo`.

**Embedding:** text becomes 384 numbers (BAAI/bge-small-en-v1.5, local, a 64 MB download). Texts with similar meaning point in a similar direction.

**Cosine similarity:** the angle between two vectors, from -1 to 1. We normalise vectors to length 1, so cosine = dot product (`a @ b`).

Real scores for "Do the trail runners run small?":

| Score | Text |
|---|---|
| 0.770 | The Trail Runner fits half a size small because of its snug toe box. |
| 0.538 | Most customers order half a size up from their usual sneaker size. |
| 0.403 | Wool coats should be dry cleaned only. |
| 0.400 | Standard shipping takes 3-5 business days. |

What this shows:
- **It matches meaning, not words.** "do the shoes fit big or small?" found the Trail Runner section, which never says "shoes".
- **Unrelated text still scores about 0.40, not 0.** Scores are only meaningful *relative to each other*. Don't use a fixed "0.5 = relevant" threshold without testing it.
- **Weak spot:** for "I received the wrong item" the top 3 scored 0.672 / 0.667 / 0.667, almost a tie. Embeddings blur exact terms. Keyword search (BM25) is strong exactly there, which is why step 4 tries *hybrid* search.

**How vector search works (the whole "vector DB" idea in 3 lines):**
1. Indexing (once): embed all 43 chunks into a matrix of shape (43, 384).
2. Query: embed the question (384,), then `scores = matrix @ q` gives similarity with every chunk.
3. Return the top-k by score.

That's brute force, and it's fine for thousands of chunks. Vector DBs (Chroma, pgvector, FAISS) add approximate nearest-neighbour search for millions of vectors, plus persistence and metadata filters.

**Asymmetric embedding:** questions and passages are embedded slightly differently (`query_embed` vs `passage_embed`), because a short question and a long answer look different even when they match.

## Step 4: Keyword search, hybrid search and the retrieval eval
Files: `rag/bm25.py` (BM25, hand-written), `HybridIndex` in `rag/index.py`, `rag/metrics.py`, `evals/retrieval_questions.jsonl` (37 labelled questions), and `evals/run_retrieval_eval.py`. Run `python -m evals.run_retrieval_eval --misses heading/hybrid`.

**BM25 (keyword search):** a chunk scores high if it contains the question's words, especially *rare* ones.
- **idf:** "apple" appears in 1 chunk, so it's worth a lot; "order" appears everywhere, so it's worth almost nothing.
- **Saturating term frequency:** the 5th mention adds less than the 1st.
- **Length normalisation:** long chunks don't win just by having more words.
- It's strong on exact terms ("$5.95", "Apple Pay", product names) and blind to meaning: no shared words means no result.

**Hybrid search with Reciprocal Rank Fusion (RRF):** run both searches and fuse the *ranks*: `score = Σ 1/(60 + rank)`. The scores themselves are on different scales (BM25 ~0–15, cosine ~0.4–0.8), so RRF ignores them and uses only the positions. A chunk ranked well by both searches wins.

**Labels that work for every chunker:** each needed passage is labelled `(doc, key phrase)`. A chunk is relevant if it comes from that doc and contains the phrase. A test checks that every phrase can be found under all 3 chunkers, so a miss can't be caused by a bad label.

**Metrics:**
- **recall@k:** were the needed passages in the top k? This matters most for RAG: if the answer isn't in the context, the LLM can't use it.
- **MRR:** 1 / position of the first relevant chunk, averaged over questions.
- **ctx@3:** characters the top 3 chunks add to the prompt (a cost proxy).

**Results** (37 questions: 21 keyword, 16 paraphrase; no LLM, so it runs in 3 s and is free):

| chunker/method | R@1 | R@3 | R@5 | MRR | R@3 keyword | R@3 paraphrase | ctx@3 |
|---|---|---|---|---|---|---|---|
| fixed/bm25 | 0.73 | 0.86 | 0.89 | 0.81 | 1.00 | 0.69 | 1355 |
| fixed/vector | 0.59 | 0.91 | 0.92 | 0.76 | 0.98 | 0.81 | 1321 |
| fixed/hybrid | 0.70 | 0.89 | 0.92 | 0.81 | 1.00 | 0.75 | 1402 |
| paragraph/bm25 | 0.68 | 0.86 | 0.92 | 0.79 | 1.00 | 0.69 | 1337 |
| paragraph/vector | 0.62 | 0.84 | 0.89 | 0.75 | 0.95 | 0.69 | 1358 |
| paragraph/hybrid | 0.68 | 0.92 | 0.95 | 0.81 | 1.00 | 0.81 | 1426 |
| heading/bm25 | 0.65 | 0.86 | 0.86 | 0.76 | 1.00 | 0.69 | 691 |
| heading/vector | 0.76 | 0.89 | 0.97 | 0.85 | 1.00 | 0.75 | 724 |
| **heading/hybrid** | 0.70 | **0.95** | **0.97** | 0.83 | 1.00 | **0.88** | **717** |

What it shows:
- **Keyword questions are easy for every method** (R@3 ≈ 1.0). The methods differ only on **paraphrased** questions, where BM25 is stuck at 0.69 and hybrid with heading chunks reaches 0.88.
- **Heading chunks give the best recall with half the context** (about 700 chars vs about 1,400). Smaller, well-labelled chunks mean fewer tokens and less noise for the LLM.
- **Hybrid beats either search alone on R@3**, because it covers both failure modes. (On R@1, plain vector search is slightly better here.)
- **The remaining misses are real paraphrase gaps:**
  - "If the new item is cheaper" vs the doc's "costs less";
  - "order at 4pm" vs "before 2 pm".

  Possible fixes for later: rewrite the query with the LLM, or retrieve more chunks (k=5 finds both).
- **Choice for step 5: heading chunks + hybrid search, k=3–5.**

**Honest limits** (important to say in interviews):
- 37 questions is small: one question ≈ 3 points of recall, so a 0.03 difference is noise.
- I wrote the questions after reading the docs, which biases them towards the docs' own wording. Real user logs would be harder.
- This measures retrieval only. Whether the LLM *uses* the passages correctly is tested in step 5.

## Step 5: The agent uses RAG (`search_knowledge_base`) and the answer eval
Files: `rag/knowledge.py` (heading chunks + hybrid, the step-4 winner), the `search_knowledge_base` tool in `app/tools.py`, prompt rule 6, `evals/rag_cases.jsonl` and `evals/run_rag_eval.py`.

**How it works:**
- RAG is just **a tool**. The model decides when to search; the tool returns the top 3 passages, each with a `source` (its heading path) and a note: "answer ONLY from these passages and cite the source".
- **Agentic RAG vs classic RAG:**
  - Classic RAG searches on every message and pastes the results into the prompt.
  - Here the model chooses *whether* and *what* to search. "Exchange order O1001" needs order tools, not documents, so it costs no extra tokens.
  - The trade-off: the model can forget to search (see k11).
- The knowledge base is built once per process and loaded on first use. Tests inject a keyword-only KB, so they don't need the embedding model.

**Answer eval:** 15 single questions to the real agent.
- **11 answerable**, graded with deterministic checks:
  - `correct`: the key fact is present (regex);
  - `cited`: the reply names a section it was given.
- **4 traps** the docs *don't* answer (warranty, a Chicago store, student discount, sole material). The bot must **admit it doesn't know** instead of inventing.
- **grounded:** an LLM judge checks every factual claim in the reply against the passages and tool results. This is the hallucination (faithfulness) check.

**Results** (Groq gpt-oss-120b agent, gpt-oss-20b judge, about 150 s, about 57K input tokens):

| Metric | Result |
|---|---|
| Used the knowledge base | 14/15 |
| Correct key fact (answerable) | 10/11 |
| Cited a source (answerable) | 10/11 |
| Admitted "don't know" on traps | 4/4 |
| Grounded (judge) | 12/15 |

**The eval needed fixing before its numbers meant anything.** In the first run, 4 of the "failures" were partly grader bugs:
- The judge counted "I don't have information about X" as an unsupported claim. Fixed with a clearer rule in the judge prompt.
- The judge saw only the passages, so "I've escalated your request" looked made up. Fixed: the judge now also sees the other tool results.
- The regex wanted "half a size", but the bot wrote "½ size" with a narrow no-break space (` `). Fixed: use `\s`, and accept "½ size" and "half size".

**Bot fixes from the eval** (prompt rule 6):
- Search *first*, even when you think you know.
- When the passages answer only part of the question, say what's missing. Before this, k15 restated "thicker cushioned sole" and dodged the material question; now it says the sources don't specify it.

**Remaining failures, reported honestly:**
- **k11 "Can you hem my jeans?"**: the bot didn't search. It answered from its own knowledge (correct by luck: the FAQ says no alterations) and escalated without being asked. It happened in all 3 runs. I stopped changing the prompt for this one case, because that would be tuning to the test. Phase 3's output guardrail (claims must match tool results) is the systematic fix.
- **k07:** a small embellishment ("adds extra material"). The judge flagged it in 2 of 3 runs, so **the judge itself isn't fully consistent**, even at temperature 0.
- **k13:** judge noise. It flagged an offer of a ticket, which the judge prompt says to ignore. The judge is the smaller free model.

**Cost signal for step 6:** about 3,800 input tokens per *single question*, and most of that is the fixed system prompt plus 8 tool schemas, not the retrieved passages (about 180 tokens). That's what context engineering will shrink.

## Step 6: Context engineering, measured
Files: `evals/context_budget.py` (measurement), `tool_content` and `clear_old_tool_results` in `app/agent/harness.py`, and the tightened `app/agent/prompts.py`.

**Context engineering** means deciding what goes into the model's context window on each call: what to include, in what form, and what to drop. It's about cost and latency, and also about quality: less noise means fewer mix-ups.

### Measure first
`python -m evals.context_budget --provider groq`

**A. Ablation:** send the same tiny request with and without each part, and read the exact token count from the API.

| Part (paid on EVERY LLM call) | Before | After |
|---|---|---|
| System prompt | 676 tokens (2,997 chars) | **521** (2,243 chars) |
| 7 tool schemas | 554 | 554 |
| **Fixed overhead** | **1,230** | **1,075** |

The biggest schema is `escalate_to_human` (108 tokens, because of its enum of reasons).

**B. Growth:** a scripted 4-turn conversation (size question → order lookup → exchange → return deadline) through the real agent. Each LLM call resends the whole conversation:
```
input per turn ≈ (fixed overhead + history so far) × LLM calls in that turn
```
Before: 8 calls, the request size grew from 6.5K to 12.3K chars, **73,951 chars sent in total**. The biggest part of the final context after the system prompt was **old knowledge-base passages (2,367 chars)**: answered in turn 1, still resent on every later call.

### Three changes
1. **Clear old knowledge-base results.** Before each new user message, earlier `search_knowledge_base` results are replaced with a one-line note ("removed to save context; search again if needed"). The bot's own answer already summarises them.
   - *Only* KB results are cleared. `get_order` and `search_products` results hold ids (`order_item_id`, `variant_id`) that later turns may need. Clearing those would just make the model call the tools again, which costs more than it saves.
   - **Trade-off:** editing old messages changes the prompt *prefix*, which defeats prefix caching (Ollama's KV cache, cloud prompt caches) for everything after the edit. Groq didn't report cached tokens for this model, so we can't measure that here.
2. **Compact tool-result JSON:** `separators=(",", ":")` and `ensure_ascii=False` ("–" stays 1 character instead of the 6-character `–`).
3. **Tighter system prompt:** the same 7 rules and policy, in 25% fewer characters.

After: the same conversation sent **about 62,000 chars over 8 calls (−16%)**. With clearing turned off (`--keep-tool-results`), it was 78,794 chars over 9 calls. The savings grow with conversation length, because every cleared passage would otherwise be resent on every later call.

### Measurement lessons
- **Reported token counts are noisy.** An identical request reported 2,589 tokens three times and 1,309 once (almost exactly 2×), only on responses with tool calls. That's likely a retry on the provider's side being added in, but I can't confirm it. So compare **characters sent** (deterministic, and what we control) and use API tokens for the clean ablation only.
- **A "regression" that wasn't.** After the changes, turn 4 ("how long do I have to send the old one back?") once answered "30 days" instead of 14. Retesting showed it wasn't caused by the changes:
  - The original version was also wrong: 3 of 5 runs.
  - Retrieval was fine: the 14-day passage ranked #1 for every phrasing.
  - The model confused two deadlines: 30 days to *request* an exchange and 14 days to *send the item back*.
- **Fix the source document.** One sentence added to the "Time limit" section ("This is the deadline to *request* an exchange… a separate 14 days to send the original item back") fixed most runs. In real RAG systems, unclear documents are a common cause of wrong answers.
- **That fix moved the retrieval eval:** now 2 passages answer r08, so labels can list alternative phrases. The fixed/hybrid R@3 also jumped from 0.89 to 0.95 because the edit shifted the windows. With 37 questions, rankings between configurations are fragile.

### Quality gates after the changes
Every cut is re-tested with the evals from earlier steps:

| Eval | Before step 6 | After step 6 |
|---|---|---|
| Agent eval: task success / safety | 15/15, 100% | **15/15, 100%** |
| Agent eval: judge (help / policy / tone) | 4.6 / 4.8 / 4.93 | 4.8 / 5.0 / 5.0 |
| Agent eval: input tokens | ~104K | ~102K (short chats: only the prompt cut applies) |
| RAG eval: correct / traps abstained | 10/11, 4/4 | 10/11, 4/4 |
| RAG eval: input tokens / time | 57K / 154 s | **38K / 85 s (−33%)** |

**The RAG eval caught a real regression from the shorter prompt.**
- For "What's the warranty on the wool coat?" the bot said *"Our store doesn't provide a separate warranty"*. That's invented, and it happened in 4 of 4 runs. The old prompt had said "isn't covered" in 3 of 3 runs.
- **Cause:** the shortened rule lost "say you **don't know**". The model then treated *not found in the passages* as *the store doesn't offer it*.
- **Fix:** an explicit rule: "Missing from the passages does NOT mean the store doesn't offer it." Spot-checked: correct in 3 of 3 runs.
- The regex grader passed that reply (it also offered a specialist). **Only the LLM judge caught it.** Deterministic and LLM graders complement each other.

**Lesson:** shortening a prompt is a behaviour change, not just a cost change. A rule's exact wording matters, so re-run the evals after every cut.

**Rate limits are part of the engineering.** The final re-run hit Groq's free **200K tokens/day** limit, and every call failed with a 429. That revealed one more grader bug: the bot's fallback reply ("…ask for a human specialist") passed the "abstained" check. Errored runs are now excluded and reported, not graded.

**Pending:** a full re-run of both evals with the final prompt wording, once the daily quota resets.
