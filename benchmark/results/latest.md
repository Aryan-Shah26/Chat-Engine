# RAG Retrieval Benchmark

Generated: `2026-12-16T18:29:37.682248+00:00`  
Collection: `eval-public-v2`  
Dataset: `core` (the 57-question subset available at the time): 57 answerable questions (0 human-reviewed, 57 unreviewed LLM drafts); skipped {'unanswerable': 16, 'unreviewed': 0}  
Top-k: `5`. Cells are mean [95% bootstrap CI].

> **Draft numbers:** some questions have not been human-reviewed. Do not cite until they are.

## Retrieval quality (all questions)

| Strategy | Recall@k | MRR | Precision@k |
|---|---|---|---|
| dense | 0.632 [0.517, 0.746] | 0.487 [0.382, 0.602] | 0.168 [0.133, 0.207] |
| bm25 | 0.816 [0.711, 0.903] | 0.621 [0.513, 0.722] | 0.179 [0.154, 0.200] |
| hybrid_rrf_rerank | 0.816 [0.719, 0.903] | 0.732 [0.629, 0.828] | 0.182 [0.158, 0.207] |

### multi questions (n=4)

| Strategy | Recall@k | MRR | Precision@k |
|---|---|---|---|
| dense | 0.500 [0.125, 0.875] | 0.625 [0.125, 1.000] | 0.300 [0.100, 0.500] |
| bm25 | 0.625 [0.500, 0.875] | 0.688 [0.375, 1.000] | 0.300 [0.200, 0.400] |
| hybrid_rrf_rerank | 0.625 [0.500, 0.875] | 0.833 [0.500, 1.000] | 0.300 [0.200, 0.400] |

### single questions (n=53)

| Strategy | Recall@k | MRR | Precision@k |
|---|---|---|---|
| dense | 0.641 [0.491, 0.774] | 0.477 [0.361, 0.595] | 0.159 [0.121, 0.196] |
| bm25 | 0.830 [0.717, 0.924] | 0.616 [0.511, 0.725] | 0.170 [0.147, 0.193] |
| hybrid_rrf_rerank | 0.830 [0.736, 0.924] | 0.724 [0.610, 0.832] | 0.174 [0.151, 0.196] |

## Latency (per query, over all 57 questions)

| Strategy | Avg | P50 | P95 | Max |
|---|---:|---:|---:|---:|
| dense | 0.021s | 0.021s | 0.027s | 0.031s |
| bm25 | 0.002s | 0.002s | 0.004s | 0.004s |
| hybrid_rrf_rerank | 2.378s | 2.329s | 3.190s | 3.595s |

Per-query results: `latest.json`.
