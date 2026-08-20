# RAG Engine Benchmark Suite

This folder benchmarks the retrieval layer using a fixed labelled QA dataset.

## What it measures

- **Recall@K** — whether the relevant chunks were retrieved.
- **MRR** — how high the first relevant chunk ranked.
- **Context Precision@K** — how much of the returned context is relevant.
- **P50/P95 latency** — typical and tail retrieval latency.
- **Average chunks/sources** — context size and source diversity.

## Run

First create `data/eval_qa.json` using the schema already documented in `src/eval/dataset.py`.

```bash
python -m benchmark.run <collection_id>
```

Optional:

```bash
python -m benchmark.run <collection_id> --dataset data/eval_qa.json --top-k 5 --warmups 2 --runs 5
```

## Output

- `benchmark/results/latest.md` — human-readable report.
- `benchmark/results/latest.json` — complete machine-readable report, including per-query results.

The benchmark intentionally compares **dense**, **BM25**, and **hybrid + RRF + reranking**. This makes it possible to tell whether each retrieval component actually improves the system instead of only measuring the final pipeline.

Generation/agent benchmarks should be added separately because they require LLM calls and should report answer correctness, faithfulness, citation accuracy, token usage, and end-to-end latency.
