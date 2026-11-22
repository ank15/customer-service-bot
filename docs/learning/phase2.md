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
