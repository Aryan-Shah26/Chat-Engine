"""Paired bootstrap on per-question differences between two ablate runs.

    python -m benchmark.paired baseline combo_a --dataset core [--strategy hybrid] [--metric recall]
"""
import argparse
import json
import random
from pathlib import Path

PERQ = Path(__file__).parent / "results" / "perq.json"


def paired(a: dict, b: dict, metric: str, n_boot: int = 2000, seed: int = 0, prefix: str = ""):
    ids = sorted(i for i in set(a) & set(b) if i.startswith(prefix))
    d = [b[i][metric] - a[i][metric] for i in ids if a[i][metric] is not None and b[i][metric] is not None]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n_boot))
    return len(d), sum(d) / len(d), (means[int(.025 * n_boot)], means[int(.975 * n_boot)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a"), ap.add_argument("b")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--strategy", default="hybrid")
    ap.add_argument("--strategy-b", help="strategy for run b (default: same); use with a == b to compare strategies within one run")
    ap.add_argument("--prefix", default="", help="only question ids starting with this (e.g. para-, ext-par-, ext-sta-, q)")
    ap.add_argument("--metric", default="recall", choices=["recall", "mrr"])
    x = ap.parse_args()
    # Labels are quotes found in the chunks the questions were drafted from. A run that parses PDFs differently
    # cannot contain those quotes, so cross-parsing comparisons are only valid on the set drafted from that parsing.
    if x.a != x.b and x.dataset != "core" and (x.a.startswith("baseline") != x.b.startswith("baseline")):
        raise SystemExit("invalid: this dataset was drafted from combo_a-parsed chunks; baseline parses columns differently, "
                         "so its recall is zero by construction. Compare runs that share a parsing, or strategies within one run.")
    load = lambda n, st: json.loads(PERQ.read_text(encoding="utf-8"))[f"{n}__{x.dataset}"][st]
    sb = x.strategy_b or x.strategy
    n, mean, (lo, hi) = paired(load(x.a, x.strategy), load(x.b, sb), x.metric, prefix=x.prefix)
    verdict = "significant" if lo > 0 or hi < 0 else "within noise"
    print(f"{x.b}:{sb} - {x.a}:{x.strategy} [{x.metric}] n={n}: {mean:+.3f} [95% CI {lo:+.3f}, {hi:+.3f}] -> {verdict}")
