"""Run reproducible retrieval benchmarks.

Usage:
    python -m benchmark.run <collection_id>
    python -m benchmark.run eval-public-v2 --dataset core --only-reviewed

Dataset: list of {id, type: single|multi|unanswerable, question, evidence: [quote, ...], reviewed}.
Relevance is judged by evidence quote (a retrieved chunk is relevant if it contains the quote), so
results survive re-chunking. Unanswerable questions are skipped here (they test the generator).
Legacy datasets with "relevant" chunk-id labels still work.

Outputs JSON + Markdown reports under benchmark/results/.
"""

import argparse
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from benchmark.questions import load_set
from src.eval.metrics import context_precision, mrr, recall_at_k
from src.retrieval.hybrid_retriever import hybrid_search, load_hybrid_index
from src.retrieval.retriever import load_chroma_retriever

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark" / "results"
METRICS = ("recall@k", "mrr", "context_precision@k")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    rank = (len(values) - 1) * p
    lo, hi = int(rank), min(int(rank) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean. With few questions it is wide: that is the point."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def load_entries(raw: list[dict], only_reviewed: bool) -> tuple[list[dict], dict]:
    entries, skipped = [], {"unanswerable": 0, "unreviewed": 0}
    for r in raw:
        if r.get("type") == "unanswerable":
            skipped["unanswerable"] += 1
            continue
        if only_reviewed and not r.get("reviewed"):
            skipped["unreviewed"] += 1
            continue
        relevant = r.get("relevant") or [{"quote": q} for q in r["evidence"]]
        entries.append({"id": r.get("id"), "type": r.get("type", "single"), "question": r["question"],
                        "relevant": relevant, "reviewed": bool(r.get("reviewed"))})
    return entries, skipped


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for m in METRICS:
        vals = [r[m] for r in rows]
        lo, hi = bootstrap_ci(vals)
        out[m] = {"mean": round(statistics.mean(vals), 4) if vals else 0.0, "ci95": [round(lo, 4), round(hi, 4)]}
    lat = [r["latency_sec"] for r in rows]
    out["latency"] = {
        "avg_sec": round(statistics.mean(lat), 4) if lat else 0.0,
        "p50_sec": round(percentile(lat, 0.50), 4),
        "p95_sec": round(percentile(lat, 0.95), 4),
        "min_sec": round(min(lat), 4) if lat else 0.0,
        "max_sec": round(max(lat), 4) if lat else 0.0,
    }
    out["avg_chunks"] = round(statistics.mean(r["chunks"] for r in rows), 2) if rows else 0.0
    out["avg_sources"] = round(statistics.mean(r["sources"] for r in rows), 2) if rows else 0.0
    return out


def evaluate_strategy(entries, strategy, k, warmups):
    for e in entries[:warmups]:  # load models / warm caches; not recorded
        strategy(e["question"])
    rows = []
    for e in entries:
        start = time.perf_counter()
        docs = strategy(e["question"])
        latency = time.perf_counter() - start
        rows.append({
            "id": e["id"], "type": e["type"], "question": e["question"],
            "recall@k": recall_at_k(docs, e["relevant"], k),
            "mrr": mrr(docs, e["relevant"]),
            "context_precision@k": context_precision(docs, e["relevant"], k),
            "latency_sec": latency,
            "chunks": len(docs),
            "sources": len({d.metadata.get("source") for d in docs}),
        })
    by_type = {t: summarize([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})}
    return {"overall": summarize(rows), "by_type": by_type}, rows


def build_report(p: dict) -> str:
    fmt = lambda m: f"{m['mean']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"
    lines = [
        "# RAG Retrieval Benchmark", "",
        f"Generated: `{p['generated_at']}`  ",
        f"Collection: `{p['collection_id']}`  ",
        f"Dataset: `{p['dataset']}`: {p['dataset_size']} answerable questions "
        f"({p['reviewed']} human-reviewed, {p['dataset_size'] - p['reviewed']} unreviewed LLM drafts); "
        f"skipped {p['skipped']}  ",
        f"Top-k: `{p['top_k']}`. Cells are mean [95% bootstrap CI].", "",
    ]
    if p["reviewed"] < p["dataset_size"]:
        lines += ["> **Draft numbers:** some questions have not been human-reviewed. Do not cite until they are.", ""]
    lines += ["## Retrieval quality (all questions)", "", "| Strategy | Recall@k | MRR | Precision@k |", "|---|---|---|---|"]
    for name, q in p["results"].items():
        o = q["overall"]
        lines.append(f"| {name} | {fmt(o['recall@k'])} | {fmt(o['mrr'])} | {fmt(o['context_precision@k'])} |")
    types = sorted({t for q in p["results"].values() for t in q["by_type"]})
    for t in types:
        n = next(q["by_type"][t]["n"] for q in p["results"].values() if t in q["by_type"])
        lines += ["", f"### {t} questions (n={n})", "", "| Strategy | Recall@k | MRR | Precision@k |", "|---|---|---|---|"]
        for name, q in p["results"].items():
            o = q["by_type"].get(t)
            if o:
                lines.append(f"| {name} | {fmt(o['recall@k'])} | {fmt(o['mrr'])} | {fmt(o['context_precision@k'])} |")
    lines += ["", f"## Latency (per query, over all {p['dataset_size']} questions)", "",
              "| Strategy | Avg | P50 | P95 | Max |", "|---|---:|---:|---:|---:|"]
    for name, q in p["results"].items():
        l = q["overall"]["latency"]
        lines.append(f"| {name} | {l['avg_sec']:.3f}s | {l['p50_sec']:.3f}s | {l['p95_sec']:.3f}s | {l['max_sec']:.3f}s |")
    lines += ["", "Per-query results: `latest.json`.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("collection_id")
    parser.add_argument("--dataset", default="core", help="question set (see benchmark/questions.py) or a legacy JSON path")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--only-reviewed", action="store_true", help="drop questions not marked reviewed")
    args = parser.parse_args()

    entries, skipped = load_entries(load_set(args.dataset), args.only_reviewed)
    if not entries:
        raise SystemExit("No questions to run (is everything unreviewed? drop --only-reviewed to run drafts).")
    dense, _ = load_chroma_retriever(args.collection_id, top_k=args.top_k)
    _, bm25, _ = load_hybrid_index(args.collection_id, top_k=args.top_k)

    strategies = {
        "dense": lambda q: dense.invoke(q)[:args.top_k],
        "bm25": lambda q: bm25.invoke(q)[:args.top_k] if bm25 else [],
        "hybrid_rrf_rerank": lambda q: hybrid_search(q, dense, bm25, top_k=args.top_k),
    }

    results, per_query = {}, {}
    for name, fn in strategies.items():
        results[name], per_query[name] = evaluate_strategy(entries, fn, args.top_k, args.warmups)

    # Flat blocks keep the Streamlit Benchmark tab and baseline.json comparison working.
    quality = {n: {**{m: r["overall"][m]["mean"] for m in METRICS},
                   "avg_chunks": r["overall"]["avg_chunks"], "avg_sources": r["overall"]["avg_sources"]}
               for n, r in results.items()}
    latency = {n: r["overall"]["latency"] for n, r in results.items()}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "collection_id": args.collection_id,
        "dataset": args.dataset,
        "dataset_size": len(entries),
        "reviewed": sum(e["reviewed"] for e in entries),
        "skipped": skipped,
        "top_k": args.top_k,
        "quality": quality,
        "latency": latency,
        "results": results,
        "per_query": per_query,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS / "latest.md").write_text(build_report(payload), encoding="utf-8")
    print(build_report(payload))


if __name__ == "__main__":
    main()
