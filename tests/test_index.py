"""Vector index tests with a FAKE embedder (bag of words hashed into 64 dims):
instant, deterministic, no model download. We test OUR ranking code, not the model."""

import hashlib
import re

import numpy as np

from rag.chunkers import Chunk
from rag.embed import normalize
from rag.index import VectorIndex


class FakeEmbedder:
    name = "fake"

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        return v

    def embed_documents(self, texts):
        return normalize(np.array([self._vec(t) for t in texts]))

    def embed_query(self, text):
        return normalize(self._vec(text))


CHUNKS = [Chunk("a#0", "a", "Shipping", "standard shipping takes five days"),
          Chunk("b#0", "b", "Care", "wash wool coats with dry cleaning"),
          Chunk("c#0", "c", "Sizes", "trail runner shoes run small")]


def test_normalize_gives_unit_length_and_handles_zero():
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], [0, 0])


def test_search_ranks_most_similar_first():
    hits = VectorIndex(CHUNKS, FakeEmbedder()).search("do trail runner shoes run small", k=2)
    assert [h.chunk.id for h in hits] == ["c#0", hits[1].chunk.id] and hits[0].rank == 1
    assert hits[0].score > hits[1].score


def test_k_limits_results_and_scores_are_cosine():
    index = VectorIndex(CHUNKS, FakeEmbedder())
    hits = index.search("wash wool coats with dry cleaning", k=1)
    assert len(hits) == 1 and abs(hits[0].score - 1.0) < 1e-5   # identical text -> cosine 1
    assert index.matrix.shape == (3, 64)
