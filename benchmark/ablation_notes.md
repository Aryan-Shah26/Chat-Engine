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

## Paraphrase and extended question sets (added 2026-12-19)

Sets: `paraphrase` (72 q, 11 papers, keyword overlap median 0.17), `ext_std` (107 q) and
`ext_para` (52 q) on 8 added papers (`data/eval_corpus_ext`, indexed with `ablate.py --ext`). All unreviewed drafts.
Overlap = share of the question's content words found in the source passage (`benchmark/lexical.py`); original set median 0.60.

**Invalid comparison, do not cite:** baseline vs combo_a on these three sets. Their quotes were drafted from combo_a-parsed
chunks (no column interleaving); the baseline parses two-column PDFs interleaved, so the quotes cannot match and its recall is
zero by construction (e.g. 0.13 vs 0.40). `benchmark/paired.py` refuses this comparison. The original 154-question set was drafted
from baseline chunks, so its baseline-vs-combo_a comparison is valid (and biased against combo_a, if anything).

Valid findings (paired bootstrap, hybrid minus other strategy, recall@5, same index):
- original 154 q: hybrid = BM25 (+0.003, within noise); hybrid > dense (+0.26).
- paraphrase 72 q: hybrid > BM25 (+0.21, significant); hybrid > dense (+0.08, within noise).
- ext paraphrase 52 q: hybrid > BM25 (+0.29) and > dense (+0.15), both significant.
- ext standard 107 q: hybrid = BM25 (-0.04, within noise); hybrid > dense (+0.38).
So BM25 alone is enough only when the question shares the passage's words; dense retrieval earns its place when it doesn't.
Combo_a vs original baseline on the original 154 q: recall +0.006 [-0.058, +0.065], MRR +0.001: no quality change, ~3x lower latency.
Absolute recall is not comparable across sets (ext_std is easier: overlap median 0.80).

## Reranker alternatives (2026-12-19; `benchmark/rerank.sh`, paired via `benchmark/paired.py --prefix`)

All on the combo_a index (same parsing, so valid on every set). Control = `rr_c20` (MiniLM cross-encoder, top-20 candidates).
Sets: original keyword-style (154 q), paraphrase (72 q), ext standard (107 q), ext paraphrase (52 q); 11-paper and 19-paper indexes.
Hybrid p50 latency, CPU, uncontended: none 0.025 s; depth 10 0.38-0.58 s; depth 20 0.83-0.94 s; depth 30 1.4-1.6 s; bge-reranker-base 5.2-7.6 s.
- No reranking: recall -0.09 to -0.19 and MRR -0.14 to -0.28, significant on 3 of 4 sets (paraphrase/11 papers: within noise). The reranker is worth its cost.
- Depth 10: recall -0.04 to -0.10, significant on 3 of 4 sets. Too shallow.
- Depth 30: within noise of 20 on every set at ~1.6x the latency. Depth 20 is the knee; keep it.
- bge-reranker-base: within noise of MiniLM on every set and metric (MRR +0.04 on the original set, CI includes 0) at ~6x latency. Keep MiniLM on CPU.
Selection: nothing changed (current default stays). Differences are paired over all questions, not dev/test split, because no setting was selected.
