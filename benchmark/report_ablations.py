"""Regenerate benchmark/ABLATIONS.md from benchmark/results/ablations.jsonl (never edit the tables by hand).

    python -m benchmark.report_ablations                       # dev results only
    python -m benchmark.report_ablations --final combo_a       # also show held-out TEST for the chosen variant(s)

Interpretation lives in benchmark/ablation_notes.md (hand-written) and is embedded verbatim.
Test numbers are shown only for variants passed to --final, so they are not used to pick winners by accident.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "benchmark" / "results" / "ablations.jsonl"
NOTES = ROOT / "benchmark" / "ablation_notes.md"
OUT = ROOT / "benchmark" / "ABLATIONS.md"
STRATS = ("dense", "bm25", "fused_no_rerank", "hybrid")


def load() -> dict[str, dict]:
    runs = {}
    for line in LOG.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        runs[r["variant"]] = r  # a rerun replaces the earlier record
    return runs


def ci(m, key):
    lo, hi = m[f"{key}_ci"]
    return f"{m[key]:.2f} [{lo:.2f}, {hi:.2f}]"


def table(runs, split, variants):
    base = runs.get("baseline")
    lines = [f"| Variant | Hybrid recall@5 [95% CI] | Δ vs baseline | Hybrid MRR | BM25 recall | Dense recall | Fused (no rerank) recall | Hybrid p50 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for v in variants:
        m = runs[v]["splits"][split]
        h = m["hybrid"]
        delta = f"{h['recall'] - base['splits'][split]['hybrid']['recall']:+.2f}" if base and v != "baseline" else "-"
        legacy = "" if runs[v].get("provenance") else " †"
        lines.append(f"| `{v}`{legacy} | {ci(h, 'recall')} | {delta} | {h['mrr']:.2f} | {m['bm25']['recall']:.2f} | "
                     f"{m['dense']['recall']:.2f} | {m['fused_no_rerank']['recall']:.2f} | {h['p50_sec']:.2f}s |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", nargs="*", default=[], help="variants whose held-out TEST results may be shown")
    args = ap.parse_args()

    runs = load()
    variants = list(runs)
    ref = next((r["provenance"] for r in runs.values() if r.get("provenance")), None)
    n = {s: next(iter(runs.values()))["splits"][s]["n"] for s in ("dev", "test")}

    out = [
        "# Retrieval ablations", "",
        f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `python -m benchmark.report_ablations` from "
        "`benchmark/results/ablations.jsonl`. Do not edit the tables by hand._", "",
        "## Protocol", "",
        f"- **Corpus:** {len(json.loads((ROOT / 'benchmark/datasets/corpus_manifest.json').read_text()))} public arXiv papers, "
        "pinned by SHA-256 in `benchmark/datasets/corpus_manifest.json` (a run aborts if a PDF differs).",
        f"- **Questions:** `{ref['dataset'] if ref else 'core'}` answerable questions only (single-paper and cross-paper); "
        f"unanswerable questions are for generation evals. dev n={n['dev']}, test n={n['test']}.",
        "- **Labels:** a retrieved chunk is relevant if it contains a verbatim evidence quote; cross-paper questions need every quote "
        "(recall = fraction of quotes covered). Labels survive re-chunking.",
        "- **Split:** `md5(question id) % 2 == 0` is dev, else test. Variants are chosen on **dev only**; test is shown only for the final pick.",
        "- **Metrics:** recall@5 and MRR; 95% bootstrap CI over questions (2000 resamples). Latency is the per-query median after 2 warm-ups, CPU, one query at a time.",
        "- **Hybrid** = dense + BM25, reciprocal-rank fusion, cross-encoder rerank. **Fused** = the same without the reranker.", "",
        "## Dev results (choose variants here)", "", table(runs, "dev", variants), "",
        "† = run before provenance logging existed (dataset, corpus and settings are known, exact code state is not). "
        "With n≈78 the CI is about ±9 points: **differences under ~5 points are noise.**", "",
    ]
    final = [v for v in args.final if v in runs]
    if final:
        shown = list(dict.fromkeys(["baseline", *final]))
        out += ["## Held-out test (final choice only)", "", table(runs, "test", [v for v in shown if v in runs]), ""]
    out += ["## Variant definitions", "", "| Variant | Overrides (`src/core/config.py` settings) | Index collection |", "|---|---|---|"]
    for v in variants:
        o = runs[v]["overrides"]
        out.append(f"| `{v}` | {', '.join(f'{k}={val}' for k, val in o.items()) or '(defaults)'} | `{runs[v]['collection']}` |")
    out += ["", "## Provenance", ""]
    if ref:
        out += [f"- dataset sha256 `{ref['dataset_sha256'][:16]}…` ({ref['dataset_questions']} questions in file)",
                f"- corpus sha256 `{ref['corpus_sha256'][:16]}…`",
                f"- python {ref['python']}, " + ", ".join(f"{k} {v}" for k, v in ref["packages"].items())]
    out += ["", "| Variant | code sha256 | git commit (dirty?) |", "|---|---|---|"]
    for v in variants:
        p = runs[v].get("provenance")
        out.append(f"| `{v}` | " + (f"`{p['code_sha256'][:12]}`" if p else "legacy") + " | " +
                   (f"`{p['git_commit'][:8]}` ({'dirty' if p['git_dirty'] else 'clean'})" if p else "-") + " |")
    out += ["", "## Reproduce", "",
            "```bash",
            "python -m benchmark.build_dataset export_more   # downloads PDFs into data/eval_corpus (checked against the manifest)",
            "bash benchmark/ablations.sh                      # runs every variant above (indexes are built on first use)",
            "python -m benchmark.report_ablations --final <variant>",
            "```",
            "Retrieval is deterministic given the pinned corpus, code and settings, so quality columns should reproduce exactly; "
            "latency depends on the machine.", ""]
    if NOTES.exists():
        out += ["## Findings and caveats", "", NOTES.read_text(encoding="utf-8").strip(), ""]
    OUT.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {OUT} ({len(variants)} variants)")


if __name__ == "__main__":
    main()
