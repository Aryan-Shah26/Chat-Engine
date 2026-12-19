#!/usr/bin/env bash
# Runs every retrieval ablation reported in benchmark/ABLATIONS.md. Run from the repo root with the project venv active.
# Indexes are built on first use (one per index-affecting setting combination). Variants append to benchmark/results/ablations.jsonl.
set -euo pipefail
# The project defaults now equal the chosen method (combo_a), so the ORIGINAL baseline is pinned explicitly here;
# every variant starts from it and then applies its own overrides (later keys win).
LEGACY="pdf_sort_text=true bm25_tokenizer=whitespace rerank_candidates=0"
run() { name=$1; shift; python -m benchmark.ablate "$name" --set $LEGACY "$@"; }

# single-factor variants (each differs from the baseline in one setting)
run baseline
run bm25_regex        bm25_tokenizer=regex
run rerank20          rerank_candidates=20
run parse_fix         pdf_sort_text=false reflow_text=true
run parse_nosort_only pdf_sort_text=false
run no_tables         include_tables=false
run chunk700          chunk_size=700 chunk_overlap=140
run embed_bge         embedding_model=BAAI/bge-small-en-v1.5

# combinations
run combo_a           pdf_sort_text=false bm25_tokenizer=regex rerank_candidates=20
run combo_a_w05       pdf_sort_text=false bm25_tokenizer=regex rerank_candidates=20 rrf_dense_weight=0.5
run combo_a_bge       pdf_sort_text=false bm25_tokenizer=regex rerank_candidates=20 embedding_model=BAAI/bge-small-en-v1.5
run combo_b           bm25_tokenizer=regex rerank_candidates=20

python -m benchmark.report_ablations
