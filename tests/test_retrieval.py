"""BM25, hybrid fusion, retrieval metrics, and the eval labels themselves."""

import pytest

from evals.run_retrieval_eval import load_questions
from rag.bm25 import BM25Index, stem, tokenize
from rag.chunkers import CHUNKERS, Chunk, chunk_corpus
from rag.index import Hit, HybridIndex
from rag.metrics import matches, recall_at_k, reciprocal_rank


def ch(i, text, doc="d"):
    return Chunk(f"{doc}#{i}", doc, "", text)


# ---------------------------------------------------------------- BM25

def test_tokenize_lowercases_drops_stopwords_and_stems():
    assert tokenize("Do the Trail Runners run small?") == ["trail", "runner", "run", "small"]
    assert [stem(w) for w in ("dresses", "policies", "dress", "status")] == ["dress", "policy", "dress", "status"]


def test_rare_word_outweighs_common_word():
    chunks = [ch(0, "order shipping order"), ch(1, "order apple"), ch(2, "order returns"), ch(3, "order care")]
    idx = BM25Index(chunks)
    assert idx.idf["apple"] > idx.idf["order"]
    assert idx.search("order apple", k=1)[0].chunk.id == "d#1"


def test_no_shared_words_means_no_results():
    assert BM25Index([ch(0, "wool coat dry clean")]).search("refund timing") == []


def test_long_chunk_is_penalised():
    short, long = ch(0, "linen wash"), ch(1, "linen wash " + "filler words here " * 20)
    hits = BM25Index([short, long, ch(2, "other")]).search("linen")
    assert hits[0].chunk.id == "d#0"


# ---------------------------------------------------------------- hybrid (RRF)

class FixedIndex:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=5):
        return [Hit(ch(i.split("#")[1], i), 0.0, r) for r, i in enumerate(self.ids[:k], start=1)]


def test_rrf_rewards_agreement_and_keeps_single_source_hits():
    a = FixedIndex(["d#1", "d#2", "d#3"])
    b = FixedIndex(["d#4", "d#2", "d#5"])
    hits = HybridIndex(a, b).search("q", k=5)
    assert hits[0].chunk.id == "d#2"                       # 2nd in both beats 1st in one
    assert {h.chunk.id for h in hits} == {"d#1", "d#2", "d#3", "d#4", "d#5"}
    assert hits[0].score == pytest.approx(2 / 62)


# ---------------------------------------------------------------- metrics

LABELS = [{"doc": "d", "phrase": "half a size"}, {"doc": "e", "phrase": "wider toe box"}]


def test_matches_needs_doc_and_phrase_ignoring_case_and_whitespace():
    assert matches(ch(0, "runs about HALF a\n size small"), LABELS[0])
    assert not matches(ch(0, "half a size", doc="x"), LABELS[0])


def test_label_with_alternative_phrases_matches_either():
    lab = {"doc": "d", "phrase": ["within 14 days", "14 days to send"]}
    assert matches(ch(0, "you have 14 days to send it"), lab)
    assert not matches(ch(0, "within 30 days"), lab)


def test_recall_and_reciprocal_rank():
    got = [ch(0, "nothing"), ch(1, "half a size small"), ch(2, "wider toe box", doc="e")]
    assert recall_at_k(got, LABELS, 1) == 0
    assert recall_at_k(got, LABELS, 2) == 0.5
    assert recall_at_k(got, LABELS, 3) == 1.0
    assert reciprocal_rank(got, LABELS) == 0.5
    assert reciprocal_rank(got[:1], LABELS) == 0.0


# ---------------------------------------------------------------- the labels

QUESTIONS = load_questions()


def test_question_ids_unique_and_types_known():
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS) >= 30
    assert {q["type"] for q in QUESTIONS} == {"keyword", "paraphrase"}


@pytest.mark.parametrize("strategy", list(CHUNKERS))
def test_every_label_is_findable_in_every_chunking(strategy):
    """If a phrase has a typo or gets cut by a chunker, a miss would be the label's
    fault, not the search's. The grader must be correct before the numbers mean anything."""
    chunks = chunk_corpus(strategy)
    for q in QUESTIONS:
        for lab in q["relevant"]:
            phrases = lab["phrase"] if isinstance(lab["phrase"], list) else [lab["phrase"]]
            for phrase in phrases:      # EVERY alternative must exist, or it's a typo
                assert any(matches(c, lab | {"phrase": phrase}) for c in chunks), (strategy, q["id"], phrase)
