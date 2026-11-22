"""Embeddings: turn text into a vector (a list of numbers) that captures its meaning.

- Model: BAAI/bge-small-en-v1.5. It makes 384 numbers per text, runs locally via
  fastembed (ONNX, no PyTorch) and the download is about 65 MB.
- Similar meaning -> vectors point in a similar direction -> high cosine similarity.
- Vectors are normalised to length 1, so cosine similarity == dot product (a @ b).
- Asymmetric search: questions and passages are embedded slightly differently
  (bge adds an instruction to queries), because a short question and a long answer
  passage look very different even when they match.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from app.config import ROOT

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
CACHE_DIR = ROOT / ".cache" / "fastembed"


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...   # (n, dim)
    def embed_query(self, text: str) -> np.ndarray: ...              # (dim,)


def normalize(x: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1 so a dot product equals cosine similarity."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


class FastEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding  # lazy: tests don't need the model
        self.name = model
        self._model = TextEmbedding(model, cache_dir=str(CACHE_DIR))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return normalize(np.array(list(self._model.passage_embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize(np.array(next(iter(self._model.query_embed(text))), dtype=np.float32))
