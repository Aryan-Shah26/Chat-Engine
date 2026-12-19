"""Build a DRAFT eval set from public arXiv papers. A human must review it.

Three offline steps (no LLM calls in this file; Claude subagents write the drafts):

    python -m benchmark.build_dataset export          # download PDFs, sample chunks -> work/samples.json
    (subagents read work/samples.json, write work/drafts_*.json)
    python -m benchmark.build_dataset pairs           # topic-matched cross-paper pairs -> work/pairs.json
    python -m benchmark.build_dataset merge           # validate quotes, add unanswerable -> eval_v2_draft.json
    python -m benchmark.build_dataset index           # ingest the PDFs into collection EVAL_COLLECTION

Questions are labelled by a verbatim evidence quote (not a chunk id), so labels
survive re-chunking. Quotes that are not a substring of the real chunk are rejected.
"""

import json
import random
import re
import subprocess
import sys
from pathlib import Path

from src.eval.metrics import norm
from src.ingestion.chunker import chunk
from src.ingestion.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "eval_corpus"
WORK = CORPUS / "work"
OUT = ROOT / "benchmark" / "datasets" / "eval_v2_draft.json"
EVAL_COLLECTION = "eval-public-v2"
SEED = 7
SINGLE_PER_DOC = 20  # oversample: some drafts are rejected
MULTI_PAIRS = 20

PAPERS = {
    "attention": "1706.03762",  # Attention Is All You Need
    "bert": "1810.04805",
    "rag": "2005.11401",  # Retrieval-Augmented Generation for Knowledge-Intensive NLP
    "lora": "2106.09685",
}

# v3 expansion: papers on neighbouring topics, so cross-paper questions arise naturally.
NEW_PAPERS = {
    "dpr": "2004.04906",        # Dense Passage Retrieval
    "realm": "2002.08909",      # REALM
    "selfrag": "2310.11511",    # Self-RAG
    "roberta": "1907.11692",
    "sbert": "1908.10084",      # Sentence-BERT
    "prefix": "2101.00190",     # Prefix-Tuning
    "adapters": "1902.00751",   # Parameter-Efficient Transfer Learning for NLP
}
V3_OUT = ROOT / "benchmark" / "datasets" / "eval_v3_draft.json"
EXTRA_UNANSWERABLE = [
    "What is the parameter count of Llama 3 70B?",
    "What dataset was Whisper trained on?",
    "How does the Perceiver architecture process images?",
    "What is the optimal tokens-per-parameter ratio according to the Chinchilla scaling laws?",
    "What learning rate does Mistral 7B use during pre-training?",
    "How does Gemini handle multimodal inputs?",
    "What is the query latency of Pinecone for one million vectors?",
    "Which reward model architecture does InstructGPT use for RLHF?",
]

# Plausible in-domain questions whose answers are NOT in these four papers.
UNANSWERABLE = [
    "How many parameters does GPT-4 have?",
    "What was the total dollar cost of training the original BERT model?",
    "Which optimizer does LLaMA 2 use during pre-training?",
    "What is the context window of Claude 3?",
    "How does the Mamba architecture handle long sequences?",
    "What accuracy does GPT-3 achieve on the MMLU benchmark?",
    "What is the learning rate schedule used to train Chinchilla?",
    "Which GPUs were used to train the T5 model?",
    "What is the BLEU score of Google's PaLM on WMT14 English-German?",
    "How does FlashAttention reduce memory usage?",
    "What is QLoRA and how does it quantize weights?",
    "What vector database did the original RAG authors deploy in production?",
    "What is the carbon footprint of training the Transformer big model?",
    "How does Mixture-of-Experts routing work in Switch Transformer?",
    "What safety evaluations were performed on the LoRA adapters?",
    "Who won the 2023 ImageNet challenge?",
]


def grounded(quote: str, text: str) -> bool:
    return len(quote) > 30 and norm(quote) in norm(text)


def load_chunks() -> dict[str, list[dict]]:
    out = {}
    for name in PAPERS:
        chunks = chunk(parse_file(CORPUS / f"{name}.pdf"))
        # Skip tiny chunks and reference lists: poor question sources.
        out[name] = [c for c in chunks if len(c["text"]) > 500
                     and c["text"].count("arXiv preprint") < 2 and c["text"].count("Proceedings of") < 2]
    return out


def export():
    CORPUS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)
    for name, arxiv_id in PAPERS.items():
        path = CORPUS / f"{name}.pdf"
        if not path.exists():
            subprocess.run(["curl", "-sL", "-m", "90", "-o", str(path), f"https://arxiv.org/pdf/{arxiv_id}"], check=True)

    chunks = load_chunks()
    rng = random.Random(SEED)
    singles = {}
    for name, cs in chunks.items():
        picked = rng.sample(range(len(cs)), min(SINGLE_PER_DOC, len(cs)))
        singles[name] = [{"id": f"{name}-{i}", "text": cs[i]["text"]} for i in picked]

    (WORK / "samples.json").write_text(json.dumps({"singles": singles}, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: len(v) for k, v in chunks.items()}, "->", WORK / "samples.json")


def clean(text: str) -> bool:
    """Prose-like chunk: mostly letters, few digits (drops tables, hyperparameter lists, refs)."""
    letters = sum(c.isalpha() for c in text)
    digits = sum(c.isdigit() for c in text)
    return letters / len(text) > 0.78 and digits / len(text) < 0.04


def pairs():
    """Pair each clean chunk with its most similar clean chunk from a DIFFERENT paper.
    Note: similarity pairing slightly favours dense retrieval on the multi-paper questions."""
    import numpy as np
    from src.retrieval.retriever import get_embedder

    chunks = {n: [c["text"] for c in cs if clean(c["text"])] for n, cs in load_chunks().items()}
    flat = [(n, t) for n, ts in chunks.items() for t in ts]
    emb = np.array(get_embedder().embed_documents([t for _, t in flat]))
    sim = emb @ emb.T / (np.linalg.norm(emb, axis=1)[:, None] * np.linalg.norm(emb, axis=1)[None, :])
    cands = sorted(((sim[i, j], i, j) for i in range(len(flat)) for j in range(i + 1, len(flat)) if flat[i][0] != flat[j][0]), reverse=True)
    used, out = set(), []
    for _, i, j in cands:
        if i in used or j in used:
            continue
        used |= {i, j}
        out.append({"id": f"pair-{len(out)}", "a_doc": flat[i][0], "a": flat[i][1], "b_doc": flat[j][0], "b": flat[j][1]})
        if len(out) == MULTI_PAIRS:
            break
    (WORK / "pairs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} pairs -> {WORK / 'pairs.json'}")


def combos():
    """Pair validated single-paper questions from different papers by topic similarity.
    Evidence quotes are reused, so composed questions stay grounded by construction."""
    import numpy as np
    from src.retrieval.retriever import get_embedder

    singles = [i for i in json.loads(OUT.read_text(encoding="utf-8")) if i["type"] == "single"]
    emb = np.array(get_embedder().embed_documents([i["question"] for i in singles]))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    cands = sorted(((sim[i, j], i, j) for i in range(len(singles)) for j in range(i + 1, len(singles))
                    if singles[i]["sources"] != singles[j]["sources"]), reverse=True)
    used, out = set(), []
    for _, i, j in cands:
        if i in used or j in used:
            continue
        used |= {i, j}
        a, b = singles[i], singles[j]
        out.append({"id": f"combo-{len(out)}", "a": a, "b": b})
        if len(out) == 24:
            break
    (WORK / "combos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} combos -> {WORK / 'combos.json'}")


def _download(papers):
    CORPUS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)
    for name, arxiv_id in papers.items():
        path = CORPUS / f"{name}.pdf"
        if not path.exists():
            subprocess.run(["curl", "-sL", "-m", "90", "-o", str(path), f"https://arxiv.org/pdf/{arxiv_id}"], check=True)


def export_more():
    """Sample chunks from the NEW papers only (per-paper RNG, so earlier samples are untouched)."""
    _download(NEW_PAPERS)
    singles = {}
    for name in NEW_PAPERS:
        cs = [c for c in chunk(parse_file(CORPUS / f"{name}.pdf")) if len(c["text"]) > 500 and clean(c["text"])]
        picked = random.Random(f"{SEED}-{name}").sample(range(len(cs)), min(SINGLE_PER_DOC, len(cs)))
        singles[name] = [{"id": f"{name}-{i}", "text": cs[i]["text"]} for i in picked]
    (WORK / "samples_more.json").write_text(json.dumps({"singles": singles}, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: len(v) for k, v in singles.items()}, "->", WORK / "samples_more.json")


def _reparse_text(name: str) -> str:
    """Whole-paper text as the FIXED parser (sort=False) will see it, to keep labels valid after the fix."""
    import fitz
    from src.ingestion.parser import clean_extracted_text
    with fitz.open(CORPUS / f"{name}.pdf") as d:
        return norm(" ".join(clean_extracted_text(p.get_text(sort=False)) for p in d))


def merge_more():
    """v3 draft = v2 items (unchanged, flags preserved) + validated new singles + combos + extra unanswerable."""
    items = json.loads(OUT.read_text(encoding="utf-8"))
    samples = json.loads((WORK / "samples_more.json").read_text(encoding="utf-8"))
    text_of = {x["id"]: (doc, x["text"]) for doc, xs in samples["singles"].items() for x in xs}
    reparsed, rejected, new = {}, [], []
    seen = {i["question"].lower() for i in items}

    def ok_quote(doc, quote, text):
        reparsed.setdefault(doc, _reparse_text(doc))
        return grounded(quote, text) and norm(quote) in reparsed[doc]

    for f in sorted(WORK.glob("drafts_more_*.json")):
        for d in json.loads(f.read_text(encoding="utf-8")):
            ref, q, ev = d.get("id"), d.get("question", ""), d.get("evidence")
            if ref not in text_of or q.lower() in seen:
                rejected.append((ref, "unknown id or duplicate")); continue
            doc, text = text_of[ref]
            if re.search(r"\b(passage|the paper|the authors|this paper|\w+ paper)\b", q, re.I):
                rejected.append((ref, "question not self-contained")); continue
            if not isinstance(ev, str) or not ok_quote(doc, ev, text):
                rejected.append((ref, "quote not in chunk / not stable under reparse")); continue
            seen.add(q.lower())
            new.append({"type": "single", "question": q, "reference_answer": d.get("answer", ""), "evidence": [ev], "sources": [f"{doc}.pdf"]})

    combos_path = WORK / "combos_v3.json"
    if combos_path.exists() and (WORK / "drafts_combos_v3.json").exists():
        by_id = {c["id"]: c for c in json.loads(combos_path.read_text(encoding="utf-8"))}
        for d in json.loads((WORK / "drafts_combos_v3.json").read_text(encoding="utf-8")):
            c = by_id.get(d.get("id"))
            if not c or d["question"].lower() in seen or re.search(r"\b(passage|the paper|the authors|this paper)\b", d["question"], re.I):
                rejected.append((d.get("id"), "bad combo")); continue
            seen.add(d["question"].lower())
            new.append({"type": "multi", "question": d["question"], "reference_answer": d["answer"],
                        "evidence": c["a"]["evidence"] + c["b"]["evidence"], "sources": c["a"]["sources"] + c["b"]["sources"]})

    for q in EXTRA_UNANSWERABLE:
        new.append({"type": "unanswerable", "question": q, "reference_answer": None, "evidence": [], "sources": []})
    start = len(items)
    for n, it in enumerate(new):
        it["id"] = f"q{start + n:03d}"
        it["reviewed"] = False  # new drafts: a human must review before they count
    V3_OUT.write_text(json.dumps(items + new, indent=2, ensure_ascii=False), encoding="utf-8")
    kinds = {t: sum(i["type"] == t for i in new) for t in ("single", "multi", "unanswerable")}
    print(f"v3: {len(items)} reviewed + {len(new)} new drafts {kinds}; rejected {len(rejected)}: {rejected[:12]}\n-> {V3_OUT}")


def combos_v3():
    """Candidate cross-paper pairs from ALL v3 single-paper questions, restricted to pairs touching a new paper."""
    import numpy as np
    from src.retrieval.retriever import get_embedder
    src = V3_OUT if V3_OUT.exists() else OUT
    singles = [i for i in json.loads(src.read_text(encoding="utf-8")) if i["type"] == "single"]
    emb = np.array(get_embedder().embed_documents([i["question"] for i in singles]))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    new_docs = {f"{n}.pdf" for n in NEW_PAPERS}
    cands = sorted(((sim[i, j], i, j) for i in range(len(singles)) for j in range(i + 1, len(singles))
                    if singles[i]["sources"] != singles[j]["sources"]
                    and (set(singles[i]["sources"]) | set(singles[j]["sources"])) & new_docs), reverse=True)
    used, out = set(), []
    for _, i, j in cands:
        if i in used or j in used:
            continue
        used |= {i, j}
        out.append({"id": f"combo-{len(out)}", "a": singles[i], "b": singles[j]})
        if len(out) == 50:
            break
    (WORK / "combos_v3.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} combos -> {WORK / 'combos_v3.json'}")


def merge():
    samples = json.loads((WORK / "samples.json").read_text(encoding="utf-8"))
    text_of = {s["id"]: (doc, s["text"]) for doc, ss in samples["singles"].items() for s in ss}
    pair_of = {p["id"]: p for p in json.loads((WORK / "pairs.json").read_text(encoding="utf-8"))}
    items, rejected = [], []

    for f in sorted(WORK.glob("drafts_*.json")):
        for d in json.loads(f.read_text(encoding="utf-8")):
            q, ev, ans, ref = d.get("question", ""), d.get("evidence"), d.get("answer", ""), d.get("id")
            if re.search(r"\b(passage|the paper|the authors|this paper)\b", q, re.I):
                rejected.append((ref, "question not self-contained")); continue
            if ref in text_of:
                doc, text = text_of[ref]
                quotes = [ev] if isinstance(ev, str) else ev
                if len(quotes) != 1 or not grounded(quotes[0], text):
                    rejected.append((ref, "quote not in chunk")); continue
                items.append({"type": "single", "question": q, "reference_answer": ans, "evidence": quotes, "sources": [f"{doc}.pdf"]})
            elif ref in pair_of:
                p = pair_of[ref]
                if not (isinstance(ev, list) and len(ev) == 2 and grounded(ev[0], p["a"]) and grounded(ev[1], p["b"])):
                    rejected.append((ref, "quotes not in chunks")); continue
                items.append({"type": "multi", "question": q, "reference_answer": ans, "evidence": ev, "sources": [f"{p['a_doc']}.pdf", f"{p['b_doc']}.pdf"]})
            elif str(ref).startswith("combo-"):
                c = next((c for c in json.loads((WORK / "combos.json").read_text(encoding="utf-8")) if c["id"] == ref), None)
                if not c:
                    rejected.append((ref, "unknown combo")); continue
                items.append({"type": "multi", "question": q, "reference_answer": ans,
                              "evidence": c["a"]["evidence"] + c["b"]["evidence"], "sources": c["a"]["sources"] + c["b"]["sources"]})
            else:
                rejected.append((ref, "unknown id"))

    seen = set()
    items = [i for i in items if not (i["question"].lower() in seen or seen.add(i["question"].lower()))]
    for q in UNANSWERABLE:
        items.append({"type": "unanswerable", "question": q, "reference_answer": None, "evidence": [], "sources": []})
    for n, it in enumerate(items):
        it["id"] = f"q{n:03d}"
        it["reviewed"] = False  # flip to true after a human checks question, answer and evidence

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    kinds = {t: sum(i["type"] == t for i in items) for t in ("single", "multi", "unanswerable")}
    print(f"wrote {len(items)} drafts {kinds}; rejected {len(rejected)}: {rejected}\n-> {OUT}")


def index():
    from src.ingestion.pipeline import ingest_document
    vs = None
    for name in PAPERS:
        n, _, _, vs = ingest_document(CORPUS / f"{name}.pdf", EVAL_COLLECTION, vectorstore=vs)
        print(f"indexed {name}: {n} chunks")


if __name__ == "__main__":
    cmds = {"export": export, "pairs": pairs, "combos": combos, "merge": merge, "index": index,
            "export_more": export_more, "merge_more": merge_more, "combos_v3": combos_v3}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(f"usage: python -m benchmark.build_dataset {{{'|'.join(cmds)}}}")
    cmds[sys.argv[1]]()
