"""Retrieval metrics. They score the SEARCH alone, before any LLM sees the passages.

Labels must work for every chunker (each cuts the text differently), so a label is
(doc, key phrase): a retrieved chunk is relevant if it comes from that doc and contains
the phrase. A question can need several passages (several labels).

- recall@k: share of the needed passages found in the top k. "Did we find it at all?"
  This matters most for RAG: if the answer isn't in the context, the LLM can't use it.
- reciprocal rank: 1 / position of the first relevant chunk (1st -> 1.0, 2nd -> 0.5,
  not found -> 0). Averaged over questions = MRR. "How high did we put it?"
"""

from __future__ import annotations

import re

from rag.chunkers import Chunk


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def matches(chunk: Chunk, label: dict) -> bool:
    """label["phrase"] is a string, or a list of strings when several passages in the
    doc answer the question equally well (any one of them counts)."""
    phrases = label["phrase"] if isinstance(label["phrase"], list) else [label["phrase"]]
    return chunk.doc == label["doc"] and any(_norm(p) in _norm(chunk.text) for p in phrases)


def recall_at_k(retrieved: list[Chunk], labels: list[dict], k: int) -> float:
    top = retrieved[:k]
    return sum(any(matches(c, lab) for c in top) for lab in labels) / len(labels)


def reciprocal_rank(retrieved: list[Chunk], labels: list[dict]) -> float:
    for rank, c in enumerate(retrieved, start=1):
        if any(matches(c, lab) for lab in labels):
            return 1 / rank
    return 0.0
