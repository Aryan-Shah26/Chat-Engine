#!/usr/bin/env bash
# Original baseline vs chosen method (combo_a) on every question set; per-question results go to benchmark/results/perq.json.
# Sequential on purpose: parallel runs distort the latency numbers.
set -uo pipefail
PY=venv/Scripts/python.exe
LEGACY="pdf_sort_text=true bm25_tokenizer=whitespace rerank_candidates=0"
COMBO="pdf_sort_text=false bm25_tokenizer=regex rerank_candidates=20"
for ds in core paraphrase; do
  $PY -u -m benchmark.ablate baseline --dataset $ds --set $LEGACY
  $PY -u -m benchmark.ablate combo_a  --dataset $ds --set $COMBO
done
for ds in ext_std ext_para; do
  $PY -u -m benchmark.ablate baseline --ext --dataset $ds --set $LEGACY
  $PY -u -m benchmark.ablate combo_a  --ext --dataset $ds --set $COMBO
done
echo CHAIN_DONE
