"""Search indexes over chunks. What a "vector database" does, written by hand.

VectorIndex  - semantic search: embed every chunk once, embed the question, rank chunks
               by cosine similarity. Brute force with numpy: one matrix-vector product.
               Fine for thousands of chunks. Vector DBs (Chroma, pgvector, FAISS) add
               approximate search (ANN) for millions, plus persistence and filtering.
HybridIndex  - combines several indexes (vector + BM25) with Reciprocal Rank Fusion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag.chunkers import Chunk
from rag.embed import Embedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int      # 1 = best


class VectorIndex:
    name = "vector"

    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        # Indexing: done ONCE, ahead of time. Shape (n_chunks, 384).
        self.matrix = embedder.embed_documents([c.text for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.embedder.embed_query(query)          # (384,)
        scores = self.matrix @ q                      # cosine similarity with EVERY chunk
        top = np.argsort(-scores)[:k]                 # indices of the k highest scores
        return [Hit(self.chunks[i], float(scores[i]), r) for r, i in enumerate(top, start=1)]


class HybridIndex:
    """Hybrid search with Reciprocal Rank Fusion (RRF).

    BM25 scores (0..~15) and cosine scores (~0.4..0.8) are on different scales, so we
    can't just add them. RRF ignores the scores and uses only the RANK in each list:

        fused(chunk) = sum over indexes of 1 / (c + rank_in_that_index)

    A chunk ranked well by both wins; a chunk found by only one still gets credit.
    c = 60 is the usual constant from the original paper; it dampens the gap between
    rank 1 and rank 2 so one index can't dominate.
    """

    name = "hybrid"

    def __init__(self, *indexes, c: int = 60, depth: int = 20):
        self.indexes, self.c, self.depth = indexes, c, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for index in self.indexes:
            for hit in index.search(query, k=self.depth):
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1 / (self.c + hit.rank)
                chunks[hit.chunk.id] = hit.chunk
        top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(chunks[cid], score, r) for r, (cid, score) in enumerate(top, start=1)]
