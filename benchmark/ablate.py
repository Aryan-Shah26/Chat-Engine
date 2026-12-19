"""Retrieval ablations on a frozen dataset, with a dev/test split to avoid tuning on the headline numbers.

    python -m benchmark.ablate baseline
    python -m benchmark.ablate no_sort --set pdf_sort_text=false reflow_text=true
    python -m benchmark.ablate rerank20 --set rerank_candidates=20

One process per variant (models are cached per process). `--set` overrides src.core.config.Settings fields.
Index-affecting settings (parsing, chunking, tables, embedder) get their own collection, built on first use;
query-time settings (bm25_tokenizer, reranker_model, rerank_candidates) reuse it.

Split: md5(question id) % 2 == 0 -> dev (choose variants here), else test (report only the final choice).
Results are appended to benchmark/results/ablations.jsonl.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from src.core.config import settings

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "eval_corpus"
EXT_CORPUS = ROOT / "data" / "eval_corpus_ext"  # extra papers, only indexed with --ext so the 11-paper corpus stays frozen
RESULTS = ROOT / "benchmark" / "results"
DATASET = "core"
INDEX_KEYS = ("pdf_sort_text", "reflow_text", "chunk_size", "chunk_overlap", "include_tables", "embedding_model")
TOP_K = 5


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, v = p.split("=", 1)
        cur = getattr(settings, k)  # unknown key -> AttributeError, on purpose
        out[k] = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
    return out


def collection_name(overrides: dict, ext: bool = False) -> str:
    key = json.dumps({k: getattr(settings, k) for k in INDEX_KEYS}, sort_keys=True)
    return "abl-" + hashlib.md5(key.encode()).hexdigest()[:10] + ("-ext" if ext else "")


def ensure_index(collection_id: str, ext: bool = False):
    if (Path(settings.data_dir) / collection_id / "bm25_chunks.json").exists():
        return
    from src.ingestion.pipeline import ingest_document
    vs = None
    for pdf in sorted(CORPUS.glob("*.pdf")) + (sorted(EXT_CORPUS.glob("*.pdf")) if ext else []):
        n, _, _, vs = ingest_document(pdf, collection_id, vectorstore=vs)
        print(f"  indexed {pdf.name}: {n} chunks", flush=True)


def split_of(entry_id: str) -> str:
    return "dev" if int(hashlib.md5(entry_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--ext", action="store_true", help="index/search the 11 papers plus data/eval_corpus_ext")
    args = ap.parse_args()

    overrides = parse_overrides(args.set)
    for k, v in overrides.items():
        setattr(settings, k, v)

    from benchmark.questions import load_set
    from benchmark.run import evaluate_strategy, load_entries
    from src.retrieval.fusion import reciprocal_rank_fusion as rrf
    from src.retrieval.hybrid_retriever import hybrid_search, load_hybrid_index
    from src.retrieval.retriever import load_chroma_retriever

    cid = collection_name(overrides, args.ext)
    ensure_index(cid, args.ext)
    dense, _ = load_chroma_retriever(cid, top_k=TOP_K)
    _, bm25, _ = load_hybrid_index(cid, top_k=TOP_K)
    items = load_set(args.dataset)
    entries, _ = load_entries(items, only_reviewed=False)

    strategies = {
        "dense": lambda q: dense.invoke(q)[:TOP_K],
        "bm25": lambda q: bm25.invoke(q)[:TOP_K],
        "fused_no_rerank": lambda q: rrf(dense.invoke(q), bm25.invoke(q), weights=(settings.rrf_dense_weight, 1.0))[:TOP_K],
        "hybrid": lambda q: hybrid_search(q, dense, bm25, top_k=TOP_K),
    }
    from benchmark.provenance import snapshot
    record = {"variant": args.name, "overrides": overrides, "collection": cid,
              "provenance": snapshot(args.dataset, items), "splits": {}}
    perq = {name: {} for name in strategies}  # per-question scores, for paired comparisons (benchmark.paired)
    for split in ("dev", "test"):
        sub = [e for e in entries if split_of(e["id"]) == split]
        record["splits"][split] = {"n": len(sub)}
        for name, fn in strategies.items():
            summary, rows = evaluate_strategy(sub, fn, TOP_K, warmups=2)
            perq[name].update({r["id"]: {"recall": r["recall@k"], "mrr": r["mrr"]} for r in rows})
            o = summary["overall"]
            record["splits"][split][name] = {
                "recall": o["recall@k"]["mean"], "recall_ci": o["recall@k"]["ci95"],
                "mrr": o["mrr"]["mean"], "mrr_ci": o["mrr"]["ci95"], "p50_sec": o["latency"]["p50_sec"],
            }

    perq_file = RESULTS / "perq.json"  # {"<variant>[+ext]__<question set>": {strategy: {question id: scores}}}
    allperq = json.loads(perq_file.read_text(encoding="utf-8")) if perq_file.exists() else {}
    allperq[f"{args.name}{'+ext' if args.ext else ''}__{args.dataset}"] = perq
    perq_file.write_text(json.dumps(allperq, separators=(",", ":")), encoding="utf-8")
    if args.dataset == DATASET and not args.ext:  # other datasets (e.g. paraphrase) must not mix into the main ablation table
        with (RESULTS / "ablations.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    print(f"\n== {args.name} {overrides} (collection {cid}) ==")
    for split, d in record["splits"].items():
        print(f"{split} (n={d['n']})")
        for name in strategies:
            m = d[name]
            print(f"  {name:16s} recall@5 {m['recall']:.3f} [{m['recall_ci'][0]:.2f},{m['recall_ci'][1]:.2f}]  "
                  f"MRR {m['mrr']:.3f}  p50 {m['p50_sec']:.3f}s")


if __name__ == "__main__":
    sys.exit(main())
