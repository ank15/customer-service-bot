"""The knowledge base the agent searches: the winning setup from the retrieval eval.

Step 4 measured 3 chunkers x 3 search methods. heading chunks + hybrid search had the
best recall@3 (0.95) with the least context (~700 chars for 3 chunks), so that's what
the agent uses. Changing it is one line here, and the eval tells you if it got worse.
"""

from __future__ import annotations

from functools import cache

from rag.bm25 import BM25Index
from rag.chunkers import chunk_corpus
from rag.index import Hit, HybridIndex, VectorIndex


class KnowledgeBase:
    def __init__(self, index):
        self.index = index

    def search(self, query: str, k: int = 3) -> list[Hit]:
        return self.index.search(query, k=k)


def build_knowledge_base(strategy: str = "heading", embedder=None) -> KnowledgeBase:
    """embedder=None -> keyword-only (BM25). Used by tests: no model download."""
    chunks = chunk_corpus(strategy)
    bm25 = BM25Index(chunks)
    if embedder is None:
        return KnowledgeBase(bm25)
    return KnowledgeBase(HybridIndex(VectorIndex(chunks, embedder), bm25))


@cache
def get_knowledge_base() -> KnowledgeBase:
    """Built once per process, on first use (loads the embedding model, ~1-2 s)."""
    from rag.embed import FastEmbedder
    return build_knowledge_base(embedder=FastEmbedder())
