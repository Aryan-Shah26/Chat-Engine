"""Merge paraphrase drafts into one dataset, re-validating each item independently of the writers' own checks."""
import glob, json, statistics as st
from benchmark.lexical import overlap
from src.eval.metrics import norm

W = "data/eval_corpus/work/"
pool = {p["id"]: p for p in json.load(open(W + "paraphrase_pool.json", encoding="utf-8"))}
chunks = json.load(open("data/abl-64d9beef96/bm25_chunks.json", encoding="utf-8"))
out, seen, bad = [], set(), []
for f in sorted(glob.glob(W + "drafts_para_*.json")):
    for d in json.load(open(f, encoding="utf-8")):
        p = pool.get(d["id"])
        why = ("unknown id" if not p else "duplicate" if d["id"] in seen else
               "evidence not in passage" if norm(d["evidence"]) not in norm(p["text"]) else
               "evidence not in indexed chunk" if not any(norm(d["evidence"]) in norm(c["text"]) for c in chunks) else
               "overlap>0.30" if overlap(d["question"], p["text"]) > 0.30 else None)
        if why:
            bad.append((d["id"], why)); continue
        seen.add(d["id"])
        out.append({"id": "para-" + d["id"], "type": "single", "question": d["question"], "reference_answer": d["answer"],
                    "evidence": [d["evidence"]], "sources": [p["source"]], "reviewed": False,
                    "overlap": round(overlap(d["question"], p["text"]), 2)})
json.dump(out, open("benchmark/datasets/paraphrase_v1_draft.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"{len(out)} kept, rejected {bad}")
print("overlap median", st.median(o["overlap"] for o in out), "max", max(o["overlap"] for o in out))
