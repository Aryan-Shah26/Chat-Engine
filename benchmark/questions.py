"""All benchmark questions live in datasets/questions.json; every item carries a `set` field.

A spec is a set name (`core`), several joined with `+` (`core+paraphrase`), a preset, or a path to a legacy JSON list.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "benchmark" / "datasets" / "questions.json"
PRESETS = {"bench_core": "core+paraphrase", "bench_ext": "ext_std+ext_para"}


def load_set(spec: str) -> list[dict]:
    if spec.endswith(".json"):
        return json.loads((ROOT / spec).read_text(encoding="utf-8"))
    names = PRESETS.get(spec, spec).split("+")
    allq = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    known = {q["set"] for q in allq}
    if bad := [n for n in names if n not in known]:
        raise SystemExit(f"unknown question set {bad}; available: {sorted(known)} or presets {sorted(PRESETS)}")
    return [q for q in allq if q["set"] in names]


def fingerprint(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
