# Retrieval ablations

_Generated 2026-12-19 06:21 UTC by `python -m benchmark.report_ablations` from `benchmark/results/ablations.jsonl`. Do not edit the tables by hand._

## Protocol

- **Corpus:** 11 public arXiv papers, pinned by SHA-256 in `benchmark/datasets/corpus_manifest.json` (a run aborts if a PDF differs).
- **Questions:** `core` answerable questions only (single-paper and cross-paper); unanswerable questions are for generation evals. dev n=78, test n=76.
- **Labels:** a retrieved chunk is relevant if it contains a verbatim evidence quote; cross-paper questions need every quote (recall = fraction of quotes covered). Labels survive re-chunking.
- **Split:** `md5(question id) % 2 == 0` is dev, else test. Variants are chosen on **dev only**; test is shown only for the final pick.
- **Metrics:** recall@5 and MRR; 95% bootstrap CI over questions (2000 resamples). Latency is the per-query median after 2 warm-ups, CPU, one query at a time.
- **Hybrid** = dense + BM25, reciprocal-rank fusion, cross-encoder rerank. **Fused** = the same without the reranker.

## Dev results (choose variants here)

| Variant | Hybrid recall@5 [95% CI] | Δ vs baseline | Hybrid MRR | BM25 recall | Dense recall | Fused (no rerank) recall | Hybrid p50 |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.83 [0.74, 0.90] | - | 0.71 | 0.73 | 0.48 | 0.67 | 3.60s |
| `bm25_regex` † | 0.85 [0.77, 0.91] | +0.02 | 0.72 | 0.85 | 0.48 | 0.68 | 2.51s |
| `rerank20` † | 0.81 [0.73, 0.89] | -0.01 | 0.71 | 0.73 | 0.48 | 0.67 | 0.78s |
| `parse_fix` † | 0.83 [0.74, 0.90] | +0.00 | 0.66 | 0.63 | 0.55 | 0.66 | 2.66s |
| `parse_nosort_only` † | 0.83 [0.75, 0.90] | +0.01 | 0.71 | 0.72 | 0.58 | 0.72 | 2.73s |
| `no_tables` † | 0.83 [0.74, 0.90] | +0.00 | 0.71 | 0.71 | 0.48 | 0.66 | 2.46s |
| `chunk700` † | 0.78 [0.68, 0.86] | -0.05 | 0.64 | 0.69 | 0.45 | 0.60 | 1.76s |
| `embed_bge` † | 0.82 [0.74, 0.90] | -0.01 | 0.70 | 0.73 | 0.53 | 0.74 | 2.94s |
| `combo_a` | 0.82 [0.73, 0.90] | -0.01 | 0.71 | 0.82 | 0.58 | 0.72 | 1.22s |
| `combo_a_w05` † | 0.82 [0.73, 0.90] | -0.01 | 0.71 | 0.82 | 0.58 | 0.74 | 0.91s |
| `combo_a_bge` | 0.79 [0.71, 0.87] | -0.03 | 0.70 | 0.82 | 0.62 | 0.76 | 0.97s |
| `combo_b` | 0.80 [0.72, 0.88] | -0.03 | 0.70 | 0.85 | 0.48 | 0.68 | 1.11s |

† = run before provenance logging existed (dataset, corpus and settings are known, exact code state is not). With n≈78 the CI is about ±9 points: **differences under ~5 points are noise.**

## Variant definitions

| Variant | Overrides (`src/core/config.py` settings) | Index collection |
|---|---|---|
| `baseline` | (defaults) | `abl-29bce3744a` |
| `bm25_regex` | bm25_tokenizer=regex | `abl-29bce3744a` |
| `rerank20` | rerank_candidates=20 | `abl-29bce3744a` |
| `parse_fix` | pdf_sort_text=False, reflow_text=True | `abl-cc5055a54e` |
| `parse_nosort_only` | pdf_sort_text=False | `abl-64d9beef96` |
| `no_tables` | include_tables=False | `abl-262bbc7b8c` |
| `chunk700` | chunk_size=700, chunk_overlap=140 | `abl-c82435e4be` |
| `embed_bge` | embedding_model=BAAI/bge-small-en-v1.5 | `abl-f06a11cac0` |
| `combo_a` | pdf_sort_text=False, bm25_tokenizer=regex, rerank_candidates=20 | `abl-64d9beef96` |
| `combo_a_w05` | pdf_sort_text=False, bm25_tokenizer=regex, rerank_candidates=20, rrf_dense_weight=0.5 | `abl-64d9beef96` |
| `combo_a_bge` | pdf_sort_text=False, bm25_tokenizer=regex, rerank_candidates=20, embedding_model=BAAI/bge-small-en-v1.5 | `abl-6a861d41ce` |
| `combo_b` | bm25_tokenizer=regex, rerank_candidates=20 | `abl-29bce3744a` |

## Provenance

- dataset sha256 `3bc38818f877189b…` (178 questions in file)
- corpus sha256 `0df2c4d5b9a0b75b…`
- python 3.11.9, pymupdf 1.28.0, sentence-transformers 5.6.1, chromadb 1.5.9, langchain-community 0.4.2, rank-bm25 0.2.2, torch 2.13.0

| Variant | code sha256 | git commit (dirty?) |
|---|---|---|
| `baseline` | `b626140f5996` | `bc7a0f9d` (dirty) |
| `bm25_regex` | legacy | - |
| `rerank20` | legacy | - |
| `parse_fix` | legacy | - |
| `parse_nosort_only` | legacy | - |
| `no_tables` | legacy | - |
| `chunk700` | legacy | - |
| `embed_bge` | legacy | - |
| `combo_a` | `b626140f5996` | `bc7a0f9d` (dirty) |
| `combo_a_w05` | legacy | - |
| `combo_a_bge` | `b626140f5996` | `bc7a0f9d` (dirty) |
| `combo_b` | `b626140f5996` | `bc7a0f9d` (dirty) |

## Reproduce

```bash
python -m benchmark.build_dataset export_more   # downloads PDFs into data/eval_corpus (checked against the manifest)
bash benchmark/ablations.sh                      # runs every variant above (indexes are built on first use)
python -m benchmark.report_ablations --final <variant>
```
Retrieval is deterministic given the pinned corpus, code and settings, so quality columns should reproduce exactly; latency depends on the machine.

## Findings and caveats

Hand-written interpretation. Update it when new variants land; the tables above regenerate on their own.

**What the data supports (dev split, n=78, CI about ±9 points)**
- The **cross-encoder reranker carries the final quality** on this 11-paper corpus: fused-without-rerank is ~0.67 recall vs ~0.83 for hybrid. An early check on a 4-paper corpus suggested the reranker added nothing; that did not hold once the corpus had more distractor papers, so ablation conclusions depend on corpus size.
- **`bm25_regex`** (lowercase word tokens, stopwords dropped) lifts BM25 alone from ~0.73 to ~0.85 recall and costs nothing; the full hybrid barely moves because the reranker already dominates.
- **`rerank20`** (rerank only the top 20 fused candidates) cuts median latency ~3x (2.45s to ~0.8s) with a recall change inside the noise.
- **`parse_nosort_only`, `no_tables`, `chunk700`, `embed_bge`** do not move the hybrid result beyond the noise. `chunk700` is slightly worse. `embed_bge` improves dense/fused first-stage numbers but not the final ranking.
- **`parse_fix`** (adds paragraph reflow) lowers BM25 recall; reflow is not recommended.

**Caveats that apply to every number here**
- **Selection bias in the questions:** they were sampled from chunks produced by the *baseline* parser/chunker, so variants that change parsing or chunking are compared on questions the baseline could most easily express. Gains from parsing fixes may be understated.
- **Review status:** only the 73 questions from the first set were human-reviewed; 105 questions added later (all of the 7 newer papers and the new cross-paper questions) are unreviewed LLM drafts, so absolute numbers may shift after review.
- **Cross-paper questions** are few (18 in the file); per-type results are too noisy to report.
- **Test split disclosure:** the runner prints dev and test for every variant, so test numbers were visible in logs while variants were explored. Selections in this document were made on dev only, but the test set is not untouched in the strict sense.
- Measured on one CPU machine; latency will differ elsewhere.

**Final selection: `combo_a`** (`pdf_sort_text=false`, `bm25_tokenizer=regex`, `rerank_candidates=20`)
- Rule, fixed before the final reruns: among variants whose dev hybrid recall is within noise of the best, take the cheapest; keep a setting without a measured gain only if it fixes a verified defect. `sort=False` showed no gain on this label set but fixes the verified two-column interleaving (see Caveats: labels were drawn from baseline chunks), so it stays. `combo_b` (same without it) was run to check; it is within noise.
- **Reproducibility check:** `baseline` and `combo_a` were rerun on the final code. All 16 quality values (recall and MRR, dense/BM25/fused/hybrid, dev and test) were identical to the first run; latency differed by machine load (baseline p50 2.45s then 3.60s), but the `combo_a`/baseline latency ratio held at about 3x.
- Lexical-only retrieval (regex BM25, ~3 ms) matches hybrid recall on this corpus. This label set is keyword-friendly (questions were drafted from passages), so it likely overstates how well BM25 alone would do on free-form user questions; hybrid is kept for robustness, which this benchmark cannot confirm either way.
