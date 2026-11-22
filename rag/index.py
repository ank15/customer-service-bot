"""Search indexes over chunks. What a "vector database" does, written by hand.

VectorIndex  - semantic search: embed every chunk once, embed the question, rank chunks
               by cosine similarity. Brute force with numpy: one matrix-vector product.
               Fine for thousands of chunks. Vector DBs (Chroma, pgvector, FAISS) add
               approximate search (ANN) for millions, plus persistence and filtering.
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
