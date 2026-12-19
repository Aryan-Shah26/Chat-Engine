"""Passage pool + draft shards for the extended corpus (data/eval_corpus_ext), using the project's own parser/chunker."""
import json, random
from pathlib import Path

from src.ingestion.chunker import chunk
from src.ingestion.parser import parse_file

EXT, WORK = Path("data/eval_corpus_ext"), Path("data/eval_corpus/work")


def clean(t: str) -> bool:
    L, D = sum(c.isalpha() for c in t), sum(c.isdigit() for c in t)
    return L / len(t) > 0.78 and D / len(t) < 0.04


if __name__ == "__main__":
    rng, pool, shards = random.Random(33), [], 4
    for pdf in sorted(EXT.glob("*.pdf")):
        cs = [c for c in chunk(parse_file(pdf)) if len(c["text"]) > 500 and clean(c["text"])]
        picked = rng.sample(cs, min(16, len(cs)))
        print(f"{pdf.name}: {len(cs)} usable chunks, sampled {len(picked)}")
        pool += [{"id": f"{pdf.stem}-{c['metadata']['page']}-{i}", "source": pdf.name, "text": c["text"]} for i, c in enumerate(picked)]
    json.dump(pool, open(WORK / "ext_pool.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    rng.shuffle(pool)
    for k in range(shards):
        json.dump(pool[k::shards], open(WORK / f"ext_shard_{k}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(pool), "passages ->", shards, "shards")
