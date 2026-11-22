"""Retrieval eval: which chunker x which search method finds the right passages?

    .venv/bin/python -m evals.run_retrieval_eval
    .venv/bin/python -m evals.run_retrieval_eval --misses heading/hybrid

Runs every chunker (fixed, paragraph, heading) with every search method (bm25, vector,
hybrid) over the labelled questions in evals/retrieval_questions.jsonl. No LLM is
involved, so it is free, fast and deterministic: we test the SEARCH on its own.
If retrieval misses the passage, no prompt can make the LLM answer correctly.

Metrics (see rag/metrics.py): recall@1, recall@3, recall@5, MRR, plus how many
characters of context the top 3 chunks would add to the prompt (a cost proxy).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rag.bm25 import BM25Index
from rag.chunkers import CHUNKERS, chunk_corpus
from rag.embed import FastEmbedder
from rag.index import HybridIndex, VectorIndex
from rag.metrics import matches, recall_at_k, reciprocal_rank

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "retrieval_questions.jsonl"
REPORTS = HERE / "reports"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_indexes(chunks, embedder) -> dict:
    bm25, vector = BM25Index(chunks), VectorIndex(chunks, embedder)
    return {"bm25": bm25, "vector": vector, "hybrid": HybridIndex(vector, bm25)}


def evaluate(index, questions: list[dict], k: int = 5) -> dict:
    rows = []
    for q in questions:
        got = [h.chunk for h in index.search(q["question"], k=k)]
        rows.append({
            "id": q["id"], "type": q["type"],
            "r1": recall_at_k(got, q["relevant"], 1),
            "r3": recall_at_k(got, q["relevant"], 3),
            "r5": recall_at_k(got, q["relevant"], 5),
            "rr": reciprocal_rank(got, q["relevant"]),
            "ctx3": sum(len(c.text) for c in got[:3]),
        })

    def avg(key, subset=rows):
        return round(sum(r[key] for r in subset) / len(subset), 3) if subset else None

    summary = {m: avg(m) for m in ("r1", "r3", "r5", "rr")}
    summary["ctx3"] = round(avg("ctx3"))
    for t in ("keyword", "paraphrase"):
        summary[f"r3_{t}"] = avg("r3", [r for r in rows if r["type"] == t])
    return {"summary": summary, "rows": rows}


def show_misses(index, questions: list[dict], k: int = 3) -> None:
    for q in questions:
        hits = index.search(q["question"], k=k)
        if recall_at_k([h.chunk for h in hits], q["relevant"], k) == 1.0:
            continue
        print(f"\n{q['id']} [{q['type']}] {q['question']}")
        print("   needs: " + " + ".join(f"{lab['doc']}: \"{lab['phrase']}\"" for lab in q["relevant"]))
        for h in hits:
            ok = "OK " if any(matches(h.chunk, lab) for lab in q["relevant"]) else "   "
            print(f"   {ok}#{h.rank} {h.score:.3f}  {h.chunk.citation or h.chunk.id}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--misses", help="print the questions missed in top 3, e.g. heading/hybrid")
    args = ap.parse_args()

    questions = load_questions()
    embedder = FastEmbedder()
    results, indexes = {}, {}
    t0 = time.perf_counter()
    for strategy in CHUNKERS:
        chunks = chunk_corpus(strategy)
        for method, index in build_indexes(chunks, embedder).items():
            name = f"{strategy}/{method}"
            indexes[name] = index
            results[name] = evaluate(index, questions) | {"n_chunks": len(chunks)}

    n_kw = sum(q["type"] == "keyword" for q in questions)
    print(f"\n{len(questions)} questions ({n_kw} keyword, {len(questions) - n_kw} paraphrase), "
          f"{time.perf_counter() - t0:.1f}s\n")
    header = (f"{'chunker/method':<20}{'chunks':>7}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'MRR':>7}"
              f"{'R@3 kw':>9}{'R@3 para':>10}{'ctx@3':>8}")
    print(header + "\n" + "-" * len(header))
    for name, res in results.items():
        s = res["summary"]
        print(f"{name:<20}{res['n_chunks']:>7}{s['r1']:>7.2f}{s['r3']:>7.2f}{s['r5']:>7.2f}"
              f"{s['rr']:>7.2f}{s['r3_keyword']:>9.2f}{s['r3_paraphrase']:>10.2f}{s['ctx3']:>8}")
    print("\nctx@3 = characters the top 3 chunks add to the prompt (about 4 chars per token)")

    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "retrieval.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"report: {out.relative_to(HERE.parent)}")

    if args.misses:
        print(f"\nMisses for {args.misses} (top 3):")
        show_misses(indexes[args.misses], questions)


if __name__ == "__main__":
    main()
