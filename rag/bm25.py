"""BM25: keyword search, written by hand. What Elasticsearch/Lucene do by default.

Idea: a chunk is relevant if it contains the question's words, especially RARE words.

    score(chunk, query) = sum over query words t of   idf(t) * tf_part(t, chunk)

- idf (inverse document frequency): a word in few chunks ("apple", "cedar") is worth a
  lot; a word in every chunk ("item", "order") is worth almost nothing.
        idf(t) = ln( (N - df + 0.5) / (df + 0.5) + 1 )     N = chunks, df = chunks with t
- tf_part (term frequency, saturated): more mentions help, but with diminishing returns
  (k1 controls how fast it saturates), and long chunks are penalised a little (b)
  so they don't win just by containing more words.
        tf_part = tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(chunk) / avg_len))

Strength: exact terms (product names, "$5.95", "Apple Pay", error codes).
Weakness: no idea about meaning. "shoes" never matches "Trail Runner", and a question
with no shared words returns nothing. That's what embeddings fix -> hybrid search.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from rag.chunkers import Chunk
from rag.index import Hit

_STOPWORDS_TEXT = """
a an and are as at be but by can do does for from has have how i if in is it its
me my of on or our so than that the their them then there this to was we what when
where which who why will with you your
"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def stem(word: str) -> str:
    """A tiny stemmer so plurals match: runners -> runner, dresses -> dress.
    Real systems use Porter/Snowball stemmers or lemmatisers."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25Index:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        # Indexing: count words per chunk once, ahead of time.
        self.tfs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / len(chunks)
        df = Counter(t for tf in self.tfs for t in tf)          # chunks containing t
        n = len(chunks)
        self.idf = {t: math.log((n - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}

    def score(self, query_terms: list[str], i: int) -> float:
        tf, norm = self.tfs[i], 1 - self.b + self.b * self.lengths[i] / self.avg_len
        return sum(
            self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * norm)
            for t in query_terms if t in tf
        )

    def search(self, query: str, k: int = 5) -> list[Hit]:
        terms = tokenize(query)
        scored = [(self.score(terms, i), i) for i in range(len(self.chunks))]
        top = sorted((s for s in scored if s[0] > 0), reverse=True)[:k]   # no shared word = no match
        return [Hit(self.chunks[i], s, r) for r, (s, i) in enumerate(top, start=1)]
