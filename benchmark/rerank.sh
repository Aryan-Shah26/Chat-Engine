#!/usr/bin/env bash
# Reranker alternatives on the combo_a index (query-time settings only). Sequential: latency is measured.
# bench_core = original answerable questions + paraphrase set (11 papers); bench_ext = 8 added papers (19-paper index).
set -uo pipefail
PY=venv/Scripts/python.exe
BASE="pdf_sort_text=false bm25_tokenizer=regex"
run() { name=$1; shift
  $PY -u -m benchmark.ablate "$name"      --dataset bench_core --set $BASE "$@"
  $PY -u -m benchmark.ablate "$name" --ext --dataset bench_ext --set $BASE "$@"; }
run rr_c20  rerank_candidates=20
run rr_none reranker_model=none
run rr_c10  rerank_candidates=10
run rr_c30  rerank_candidates=30
run rr_bge  rerank_candidates=20 reranker_model=BAAI/bge-reranker-base
echo CHAIN_DONE
