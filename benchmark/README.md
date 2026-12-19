# Benchmark and evaluation

Everything here is reproducible from the repo plus the public PDFs listed below. Numbers and caveats live in
[`ABLATIONS.md`](ABLATIONS.md) (generated) and [`ablation_notes.md`](ablation_notes.md) (hand-written findings, including
comparisons that are *invalid* and why).

## Method in one paragraph

A retrieved chunk counts as relevant if it contains a verbatim **evidence quote** from the question's source passage
(whitespace/hyphen-insensitive), so labels survive re-chunking and re-parsing. Metrics: Recall@5, MRR, context precision,
p50/p95 latency, with 95% bootstrap intervals. Variants are chosen on a **dev** half (md5 of question id), reported on the
**test** half, and compared with a **paired** bootstrap over per-question differences.

## Questions (`datasets/questions.json`)

One file; each item has a `set` field. Select with `--dataset <set>`, `a+b` to combine, or a preset.

| Set | Questions | What it is |
|---|---|---|
| `core` | 178 (154 answerable, 24 unanswerable) | Main set over 11 papers, keyword-style |
| `paraphrase` | 72 | Same papers, written to share few words with the passage (`lexical.py` overlap <= 0.30) |
| `ext_std`, `ext_para` | 107, 52 | 8 added papers, standard and paraphrase styles |
| `probe` | 6 | Tiny answerable / borderline / unanswerable probe for the agent eval |
| presets | | `bench_core` = `core+paraphrase`, `bench_ext` = `ext_std+ext_para` |

Questions were drafted by LLM subagents from corpus passages, each evidence quote was **checked by script** against the
parsed text, and the author read them all (`reviewed` flag). There is one human reviewer, not several annotators.

## Corpus (not in the repo)

Put the PDFs in `data/eval_corpus/` (11 papers) and `data/eval_corpus_ext/` (8 papers). `datasets/corpus_manifest.json`
holds SHA-256 hashes of the original 11 so you can confirm you have the same files.

arXiv ids, original set: attention 1706.03762 · bert 1810.04805 · roberta 1907.11692 · sbert 1908.10084 · rag 2005.11401 ·
dpr 2004.04906 · realm 2002.08909 · selfrag 2310.11511 · lora 2106.09685 · adapters 1902.00751 · prefix 2101.00190.
Extension set: colbert 2004.12832 · hyde 2212.10496 · beir 2104.08663 · react 2210.03629 · cot 2201.11903 ·
qlora 2305.14314 · flashattention 2205.14135 · mistral7b 2310.06825.

## Commands

```bash
python -m benchmark.run <collection_id>          # dense / bm25 / hybrid on one collection -> results/latest.{md,json}
bash benchmark/ablations.sh                      # every retrieval ablation -> results/ablations.jsonl
python -m benchmark.report_ablations             # regenerate ABLATIONS.md (add --final <variant> to reveal test numbers)
bash benchmark/run_pairs.sh                      # original baseline vs chosen method on every question set
bash benchmark/rerank.sh                         # reranker alternatives (query-time settings only)
python -m benchmark.paired baseline combo_a --dataset core [--strategy hybrid] [--prefix para-]
python -m benchmark.agent_eval run <collection_id> --max-calls 30   # needs LLM quota; resumable, hard request cap
python -m benchmark.agent_eval export-judge      # blind shards for an independent judge, then:
python -m benchmark.agent_eval score
```

`ablate.py` runs one variant per process (`--set KEY=VALUE`, `--ext` for the 19-paper index). Per-question results go to
`results/perq.json` (key `<variant>__<set>`) so any two runs can be compared with `paired.py`. The dataset hash recorded in
`ablations.jsonl` is a hash of the selected questions; rows from before the consolidation hashed the old per-set files.

## Things to know before citing a number

- Agent, faithfulness and refusal numbers come from very few questions (`results/agent_eval.json`); treat them as a smoke test.
- Paraphrase and extended sets were drafted from chunks parsed with the current defaults, so they cannot be used to compare
  against the old column-interleaving parser (see `ablation_notes.md`; `paired.py` refuses that comparison).
- Absolute recall is not comparable across question sets; compare strategies *within* a set.

## How the questions were built (history)

`build_dataset.py`, `ext_pool.py`, `merge_paraphrase.py` and `merge_ext.py` are the one-off drafting and validation pipeline.
Their per-set outputs were folded into `datasets/questions.json` (the `set` field replaces the old file names) and are not
needed to run any benchmark. Re-running them recreates the old per-set draft files, which you would have to merge by hand.
