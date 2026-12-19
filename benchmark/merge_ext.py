"""Merge extended-corpus drafts (standard + paraphrase style), re-validating against the passage pool."""
import collections, glob, json, statistics as st
from benchmark.lexical import overlap
from src.eval.metrics import norm

W = "data/eval_corpus/work/"
pool = {p["id"]: p for p in json.load(open(W + "ext_pool.json", encoding="utf-8"))}
out, seen, bad = [], set(), []
for f in sorted(glob.glob(W + "drafts_ext_*.json")):
    for d in json.load(open(f, encoding="utf-8")):
        p, ov = pool.get(d["id"]), None
        if p:
            ov = overlap(d["question"], p["text"])
        key = (d["id"], d.get("style"))
        why = ("unknown id" if not p else "bad style" if d.get("style") not in ("standard", "paraphrase") else
               "duplicate" if key in seen else "evidence not in passage" if norm(d["evidence"]) not in norm(p["text"]) else
               "evidence too short" if len(d["evidence"]) < 40 else
               "overlap>0.30" if d["style"] == "paraphrase" and ov > 0.30 else None)
        if why:
            bad.append((d["id"], d.get("style"), why)); continue
        seen.add(key)
        out.append({"id": f"ext-{d['style'][:3]}-{d['id']}", "type": "single", "style": d["style"], "question": d["question"],
                    "reference_answer": d["answer"], "evidence": [d["evidence"]], "sources": [p["source"]],
                    "reviewed": False, "overlap": round(ov, 2)})
json.dump(out, open("benchmark/datasets/ext_v1_draft.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(out), "kept; rejected:", bad)
for style in ("standard", "paraphrase"):
    o = [x["overlap"] for x in out if x["style"] == style]
    print(f"{style:10s} n={len(o)} overlap median={st.median(o):.2f} max={max(o):.2f}")
print("per paper:", dict(collections.Counter(x["sources"][0] for x in out)))
