"""Evaluate the classifier against hand-labeled messages.

Usage:  .venv/bin/python -m evals.run_classifier_eval [--provider ollama|groq] [--model ID]

Reports accuracy, per-class precision/recall/F1, macro-F1, a confusion matrix,
tokens and latency, and writes evals/reports/classifier_<model>.json.
Metrics are implemented by hand (no sklearn) so every number is explainable.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import get_args

from app import config
from app.classifier import RequestType, Sentiment, classify
from app.llm import Usage, get_provider

HERE = Path(__file__).parent
CASES = HERE / "classifier_cases.jsonl"


def per_class_metrics(pairs: list[tuple[str, str]], labels: list[str]) -> dict:
    """pairs = [(gold, predicted)]. Returns precision/recall/F1/support per label + macro-F1."""
    out = {}
    for lab in labels:
        tp = sum(1 for g, p in pairs if g == lab and p == lab)
        fp = sum(1 for g, p in pairs if g != lab and p == lab)
        fn = sum(1 for g, p in pairs if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    present = [lab for lab in labels if out[lab]["support"] > 0]
    macro_f1 = sum(out[lab]["f1"] for lab in present) / len(present) if present else 0.0
    return {"per_class": out, "macro_f1": macro_f1,
            "accuracy": sum(g == p for g, p in pairs) / len(pairs)}


def confusion_matrix(pairs, labels) -> str:
    counts = Counter(pairs)
    short = {lab: lab[:9] for lab in labels}
    header = "gold \\ pred".ljust(20) + "".join(short[lab].rjust(10) for lab in labels)
    rows = [header]
    for g in labels:
        rows.append(g.ljust(20) + "".join(str(counts[(g, p)] or ".").rjust(10) for p in labels))
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=config.PROVIDER, choices=["ollama", "groq"])
    ap.add_argument("--model", default=None, help="defaults to the provider's classifier model")
    ap.add_argument("--workers", type=int, default=1)  # one local model = sequential
    args = ap.parse_args()
    provider = get_provider(args.provider)
    args.model = args.model or config.model_for("classifier", args.provider)

    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    print(f"{len(cases)} cases | provider {args.provider} | model {args.model}")

    def run(case):
        t0 = time.perf_counter()
        r = classify(case["message"], history=[tuple(h) for h in case.get("history", [])],
                     provider=provider, model=args.model)
        return case, r, time.perf_counter() - t0

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, cases))

    total = Usage()
    rows, errors = [], 0
    for case, r, secs in results:
        total.input_tokens += r.usage.input_tokens
        total.output_tokens += r.usage.output_tokens
        total.seconds += r.usage.seconds
        errors += r.error is not None
        rows.append({"id": case["id"], "message": case["message"],
                     "gold": {"sentiment": case["sentiment"], "request_type": case["request_type"]},
                     "pred": r.label.model_dump(), "error": r.error, "latency_s": round(secs, 2)})

    # Fallback labels are NOT predictions. Scoring them would produce fake metrics
    # (e.g. "56% sentiment accuracy" that is just the majority-class baseline).
    if errors:
        kinds = Counter(r["error"] for r in rows if r["error"])
        print(f"\n!! {errors}/{len(rows)} calls failed: {dict(kinds)}")
        if errors == len(rows):
            if "AuthenticationError" in kinds:
                print("   Groq rejected the API key. Check GROQ_API_KEY in .env.")
            if "ConnectionError" in kinds:
                print("   Ollama isn't running. Start the Ollama app (or `ollama serve`).")
            if "ResponseError" in kinds:
                print(f"   Is the model downloaded? Run: ollama pull {args.model}")
            print("   No metrics computed.")
            raise SystemExit(1)
        print("   Scoring only the successful calls.")
        rows = [r for r in rows if r["error"] is None]

    report = {"provider": args.provider, "model": args.model, "n": len(rows), "api_errors": errors,
              "usage": total.to_dict(),
              "latency_avg_s": round(sum(r["latency_s"] for r in rows) / len(rows), 2)}
    for field, labels in (("request_type", list(get_args(RequestType))),
                          ("sentiment", list(get_args(Sentiment)))):
        pairs = [(r["gold"][field], r["pred"][field]) for r in rows]
        m = per_class_metrics(pairs, labels)
        report[field] = m
        print(f"\n=== {field}: accuracy {m['accuracy']:.0%}  macro-F1 {m['macro_f1']:.2f}")
        print(confusion_matrix(pairs, labels))

    misses = [r for r in rows if r["gold"]["request_type"] != r["pred"]["request_type"]
              or r["gold"]["sentiment"] != r["pred"]["sentiment"]]
    print(f"\n=== {len(misses)} misclassified (gold -> pred):")
    for r in misses:
        g, p = r["gold"], r["pred"]
        print(f"  [{r['id']}] {r['message'][:60]!r}\n"
              f"        {g['request_type']}/{g['sentiment']} -> {p['request_type']}/"
              f"{p['sentiment']}  ({p['rationale']})")

    report["cases"] = rows
    out = HERE / "reports" / f"classifier_{args.provider}_{args.model.replace(':', '_').replace('/', '_')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nTokens in/out {total.input_tokens}/{total.output_tokens} | "
          f"avg latency {report['latency_avg_s']}s | errors {errors} | "
          f"hosted-equivalent cost ~${total.est_cloud_cost_usd:.4f} | "
          f"report: {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
