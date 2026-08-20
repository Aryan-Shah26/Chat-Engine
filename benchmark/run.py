"""Run reproducible RAG benchmarks.

Usage:
    python -m benchmark.run <collection_id>
    python -m benchmark.run <collection_id> --dataset data/eval_qa.json --runs 5

Outputs JSON + Markdown reports under benchmark/results/.
"""

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from src.eval.dataset import load_qa_dataset
from src.eval.metrics import context_precision, mrr, recall_at_k
from src.retrieval.hybrid_retriever import hybrid_search, load_hybrid_index
from src.retrieval.bm25_retriever import load_bm25_retriever
from src.retrieval.retriever import load_chroma_retriever

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark" / "results"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    rank = (len(values) - 1) * p
    lo, hi = int(rank), min(int(rank) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def timed(fn, warmups: int, runs: int):
    for _ in range(warmups):
        fn()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return {
        "avg_sec": round(statistics.mean(samples), 4),
        "p50_sec": round(percentile(samples, 0.50), 4),
        "p95_sec": round(percentile(samples, 0.95), 4),
        "min_sec": round(min(samples), 4),
        "max_sec": round(max(samples), 4),
    }


def evaluate_strategy(dataset, strategy, k):
    rows = []
    for entry in dataset:
        docs = strategy(entry["question"])
        rows.append({
            "question": entry["question"],
            "recall@k": recall_at_k(docs, entry["relevant"], k),
            "mrr": mrr(docs, entry["relevant"]),
            "context_precision@k": context_precision(docs, entry["relevant"], k),
            "retrieved": len(docs),
            "sources": len({d.metadata.get("source") for d in docs}),
        })
    n = len(rows) or 1
    summary = {
        "recall@k": round(sum(r["recall@k"] for r in rows) / n, 4),
        "mrr": round(sum(r["mrr"] for r in rows) / n, 4),
        "context_precision@k": round(sum(r["context_precision@k"] for r in rows) / n, 4),
        "avg_chunks": round(sum(r["retrieved"] for r in rows) / n, 2),
        "avg_sources": round(sum(r["sources"] for r in rows) / n, 2),
    }
    return summary, rows


def build_report(payload):
    lines = [
        "# RAG Benchmark Report",
        "",
        f"Generated: `{payload['generated_at']}`",
        f"Collection: `{payload['collection_id']}`",
        f"Dataset: `{payload['dataset']}` ({payload['dataset_size']} queries)",
        f"Top-k: `{payload['top_k']}`",
        "",
        "## Retrieval quality",
        "",
        "| Strategy | Recall@k | MRR | Precision@k | Avg chunks | Avg sources |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in payload["quality"].items():
        lines.append(f"| {name} | {m['recall@k']:.4f} | {m['mrr']:.4f} | {m['context_precision@k']:.4f} | {m['avg_chunks']:.2f} | {m['avg_sources']:.2f} |")

    lines += ["", "## Latency", "", "| Strategy | Avg | P50 | P95 | Min | Max |", "|---|---:|---:|---:|---:|---:|"]
    for name, m in payload["latency"].items():
        lines.append(f"| {name} | {m['avg_sec']:.4f}s | {m['p50_sec']:.4f}s | {m['p95_sec']:.4f}s | {m['min_sec']:.4f}s | {m['max_sec']:.4f}s |")

    lines += ["", "## Interpretation", "", "- Recall@k measures whether relevant chunks are found.", "- MRR measures how early the first relevant chunk appears.", "- Precision@k measures how much of the returned context is relevant.", "- P95 latency is the most useful user-facing latency number for tail performance.", "", "## Per-query results", "", "See `latest.json` for the complete per-query breakdown."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("collection_id")
    parser.add_argument("--dataset", default="data/eval_qa.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    dataset_path = ROOT / args.dataset
    dataset = load_qa_dataset(str(dataset_path))
    dense, _ = load_chroma_retriever(args.collection_id, top_k=args.top_k)
    _, bm25, _ = load_hybrid_index(args.collection_id, top_k=args.top_k)

    strategies = {
        "dense": lambda q: dense.invoke(q)[:args.top_k],
        "bm25": lambda q: bm25.invoke(q)[:args.top_k] if bm25 else [],
        "hybrid_rrf_rerank": lambda q: hybrid_search(q, dense, bm25, top_k=args.top_k),
    }

    quality, per_query = {}, {}
    latency = {}
    for name, fn in strategies.items():
        quality[name], per_query[name] = evaluate_strategy(dataset, fn, args.top_k)
        latency[name] = timed(lambda: fn(dataset[0]["question"]), args.warmups, args.runs)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "collection_id": args.collection_id,
        "dataset": args.dataset,
        "dataset_size": len(dataset),
        "top_k": args.top_k,
        "quality": quality,
        "latency": latency,
        "per_query": per_query,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS / "latest.md").write_text(build_report(payload), encoding="utf-8")
    print(build_report(payload))
    print(f"Saved: {RESULTS / 'latest.md'}")
    print(f"Saved: {RESULTS / 'latest.json'}")


if __name__ == "__main__":
    main()
