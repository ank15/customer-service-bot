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
