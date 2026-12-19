"""End-to-end (generation-level) eval of the RAG pipeline and the agent.

Three systems on the same reviewed questions:
    hybrid       hybrid_search -> generate_answer
    multi_query  generate_multi_queries -> multi_query_hybrid_search -> generate_answer
    agent        planner -> retriever -> critic (retry loop) -> answer   (src/agent/graph.py)

Steps (answers are judged by a DIFFERENT model family, blind to system, in a separate pass):
    python -m benchmark.agent_eval run <collection_id> [--limit N]   # generate + measure, resumable
    python -m benchmark.agent_eval export-judge                      # blind shuffled shards for judges
    (judges write benchmark/results/judge/judgments_*.json)
    python -m benchmark.agent_eval score                             # aggregate + paired comparisons

Measured without any LLM judge: recall@k (quote-based), citation structural validity, latency,
LLM calls per query, retry rate, critic confidence.
"""

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.agent.graph import build_agent_graph, run_agent
from src.core.llm_client import LLMClient
from src.eval.metrics import recall_at_k
from src.generation.citation_check import extract_cited_claims
from src.generation.llm import generate_answer
from src.retrieval.hybrid_retriever import hybrid_search, load_hybrid_index, multi_query_hybrid_search
from src.retrieval.query_transform import generate_multi_queries
from src.retrieval.retriever import load_chroma_retriever
from benchmark.questions import load_set
from benchmark.run import bootstrap_ci, percentile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark" / "results"
ANSWERS = RESULTS / "agent_answers.jsonl"
JUDGE_DIR = RESULTS / "judge"
SYSTEMS = ("hybrid", "multi_query", "agent")
TOP_K = 5
SHARDS = 6
CORRECT_CREDIT = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


class BudgetExhausted(Exception):
    """Hard cap on total LLM requests reached (--max-calls)."""


class CountingClient(LLMClient):
    """Counts LLM requests (per query and in total) and enforces a hard budget before each one."""
    calls = 0
    total = 0
    budget: int | None = None
    fallback = False  # never silently answer with the critic model

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # The SDK silently retries 429/5xx; that would spend quota the counter never saw.
        self._client = self._client.with_options(max_retries=0)

    def _spend(self):
        if self.budget is not None and self.total >= self.budget:
            raise BudgetExhausted(f"{self.total} of {self.budget} LLM requests used")
        self.calls += 1
        self.total += 1

    def _retry_request(self, make):
        """Retry only the failed request after a per-minute limit; each attempt is counted against the budget."""
        for i in range(6):
            self._spend()
            try:
                return make()
            except RuntimeError as e:
                msg = str(e)
                if "requests per day" in msg or "(RPD)" in msg:
                    raise DailyQuotaExhausted(msg)
                if "rate limit" not in msg.lower() or i == 5:
                    raise
                time.sleep(20 * (i + 1))

    def complete(self, *a, **kw):
        return self._retry_request(lambda: super(CountingClient, self).complete(*a, **kw))

    def complete_stream(self, *a, **kw):
        # streaming is only retried before the first token arrives; generate_answer consumes it fully
        yield from self._retry_request(lambda: list(super(CountingClient, self).complete_stream(*a, **kw)))


class DailyQuotaExhausted(Exception):
    pass


def with_retry(fn, tries: int = 6):
    for i in range(tries):
        try:
            return fn()
        except RuntimeError as e:  # LLMClient wraps provider errors in RuntimeError
            msg = str(e)
            if "requests per day" in msg or "(RPD)" in msg:
                raise DailyQuotaExhausted(msg)  # waiting will not help; resume tomorrow
            if "rate limit" not in msg.lower() or i == tries - 1:
                raise
            time.sleep(20 * (i + 1))  # per-minute token limit


def load_questions(limit: int | None, spec: str = "core") -> list[dict]:
    items = [i for i in load_set(spec) if i.get("reviewed")]
    # Fixed pseudo-random order: any prefix is a random sample, so a quota cut-off still leaves a fair subset
    items.sort(key=lambda i: hashlib.md5(i["id"].encode()).hexdigest())
    return items[:limit] if limit else items


def citation_validity(answer: str, docs: list) -> tuple[int, int]:
    """(valid, total): a citation is valid if some retrieved chunk has that source (and page, if given)."""
    have = {(Path(str(d.metadata.get("source", ""))).name.lower(), str(d.metadata.get("page", ""))) for d in docs}
    claims = extract_cited_claims(answer)
    valid = sum(
        (Path(c["source"]).name.lower(), str(c["page"]) if c["page"] is not None else None) in have
        or (c["page"] is None and Path(c["source"]).name.lower() in {s for s, _ in have})
        for c in claims
    )
    return valid, len(claims)


def cmd_run(args):
    dense, _ = load_chroma_retriever(args.collection_id, top_k=TOP_K)
    _, bm25, _ = load_hybrid_index(args.collection_id, top_k=TOP_K)
    client = CountingClient()
    client.budget = args.max_calls
    agent = build_agent_graph(client, dense, bm25, top_k=TOP_K)

    def sys_hybrid(q):
        docs = hybrid_search(q, dense, bm25, top_k=TOP_K)
        return generate_answer(client, docs, q)["answer"], docs, {}

    def sys_multi(q):
        docs = multi_query_hybrid_search(generate_multi_queries(client, q, n=4), dense, bm25, top_k=TOP_K)
        return generate_answer(client, docs, q)["answer"], docs, {}

    def sys_agent(q):
        st = run_agent(agent, q)
        m = st["metrics"]
        return st["answer"], st["retrieved"], {
            "retry_count": m.get("retry_count", 0), "critic_confidence": m.get("critic_confidence"),
            "confidence_history": m.get("confidence_history", []),
        }

    runners = {"hybrid": sys_hybrid, "multi_query": sys_multi, "agent": sys_agent}
    RESULTS.mkdir(parents=True, exist_ok=True)
    hybrid_search("What is a Transformer?", dense, bm25, top_k=TOP_K)  # warm retrieval models (no LLM call) so cold start is not timed
    done = set()
    if ANSWERS.exists():
        done = {(r["system"], r["id"]) for r in map(json.loads, ANSWERS.read_text(encoding="utf-8").splitlines()) if not r.get("error")}

    questions = load_questions(args.limit, args.dataset)
    try:
        _run_questions(questions, runners, client, done)
    except DailyQuotaExhausted as e:
        print(f"STOPPED: daily request quota exhausted ({str(e)[:160]}...). Rerun tomorrow; finished answers are kept.", flush=True)
    except BudgetExhausted as e:
        print(f"STOPPED: budget reached ({e}).", flush=True)
    print(f"LLM requests used this run: {client.total}", flush=True)


def _run_questions(questions, runners, client, done):
    for n, item in enumerate(questions, 1):
        # a full question needs hybrid 1 + multi_query 2 + agent 3 requests (agent retries add 2 each)
        if client.budget is not None and client.budget - client.total < 6 and any((s, item["id"]) not in done for s in SYSTEMS):
            raise BudgetExhausted(f"{client.total} of {client.budget} used; fewer than 6 left for another full question")
        for system in SYSTEMS:
            if (system, item["id"]) in done:
                continue
            client.calls = 0
            start = time.perf_counter()
            row = {"system": system, "id": item["id"], "type": item["type"], "question": item["question"],
                   "reference_answer": item["reference_answer"]}
            try:
                answer, docs, extra = runners[system](item["question"])  # rate limits are retried per request in CountingClient
                row["latency_sec"] = round(time.perf_counter() - start, 3)
                valid, total = citation_validity(answer, docs)
                row |= {
                    "answer": answer, "llm_calls": client.calls, "extra": extra,
                    "docs": [{"source": d.metadata.get("source"), "page": d.metadata.get("page"), "text": d.page_content} for d in docs],
                    "recall@k": recall_at_k(docs, [{"quote": e} for e in item["evidence"]], TOP_K) if item["evidence"] else None,
                    "citations_valid": valid, "citations_total": total,
                }
            except (DailyQuotaExhausted, BudgetExhausted):
                raise
            except Exception as e:  # keep going; failed rows are retried on the next run
                row["error"] = f"{type(e).__name__}: {e}"
            with ANSWERS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(questions)}] {item['id']} {item['type']}", flush=True)


def load_rows() -> list[dict]:
    rows = [json.loads(l) for l in ANSWERS.read_text(encoding="utf-8").splitlines()]
    latest = {}
    for r in rows:  # last write wins, so a rerun replaces an earlier error
        latest[(r["system"], r["id"])] = r
    return list(latest.values())


def cmd_export_judge(_):
    """Blind shards for rows that have no judgment yet; ids are stable so earlier judgments stay valid."""
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    key_path = JUDGE_DIR / "key.json"
    key = json.loads(key_path.read_text(encoding="utf-8")) if key_path.exists() else {}
    judged = {(key[j["jid"]]["system"], key[j["jid"]]["id"])
              for f in JUDGE_DIR.glob("judgments_*.json") for j in json.loads(f.read_text(encoding="utf-8"))}
    rows = [r for r in load_rows() if not r.get("error") and (r["system"], r["id"]) not in judged]
    random.Random(11).shuffle(rows)  # blind: judges see neither the system nor the question order
    items = []
    for r in rows:
        jid = "h" + hashlib.md5(f"{r['system']}|{r['id']}".encode()).hexdigest()[:8]
        key[jid] = {"system": r["system"], "id": r["id"]}
        items.append({
            "jid": jid, "type": r["type"], "question": r["question"], "reference_answer": r["reference_answer"],
            "answer": r["answer"], "context": "\n\n".join(f"[{d['source']} p{d['page']}] {d['text']}" for d in r["docs"]),
        })
    key_path.write_text(json.dumps(key), encoding="utf-8")
    for old in JUDGE_DIR.glob("shard_*.json"):
        old.unlink()
    for s in range(SHARDS):
        (JUDGE_DIR / f"shard_{s}.json").write_text(json.dumps(items[s::SHARDS], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} unjudged items -> {SHARDS} shards in {JUDGE_DIR}")


def mean_ci(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    lo, hi = bootstrap_ci(vals)
    return {"mean": round(statistics.mean(vals), 3), "ci95": [round(lo, 3), round(hi, 3)], "n": len(vals)}


def paired_diff(a: dict, b: dict):
    """Mean per-question difference (a - b) with bootstrap CI over questions both systems answered."""
    common = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    return mean_ci([a[k] - b[k] for k in common])


def cmd_score(_):
    rows = load_rows()
    key = json.loads((JUDGE_DIR / "key.json").read_text(encoding="utf-8"))
    judged = {}
    for f in sorted(JUDGE_DIR.glob("judgments_*.json")):
        for j in json.loads(f.read_text(encoding="utf-8")):
            judged[(key[j["jid"]]["system"], key[j["jid"]]["id"])] = j
    by_sys = {s: [r for r in rows if r["system"] == s] for s in SYSTEMS}

    out, per_q = {}, {}
    for s, rs in by_sys.items():
        ok = [r for r in rs if not r.get("error")]
        ans = [r for r in ok if r["type"] in ("single", "multi")]
        unans = [r for r in ok if r["type"] == "unanswerable"]
        border = [r for r in ok if r["type"] == "borderline"]  # topic covered, exact fact absent
        J = lambda r: judged.get((s, r["id"]))
        corr = {r["id"]: CORRECT_CREDIT.get(J(r)["correctness"]) for r in ans if J(r)}
        faith = {r["id"]: float(J(r)["faithful"]) for r in ok if J(r) and r["type"] != "unanswerable"}
        refuse = [float(bool(J(r)["refused"])) for r in unans if J(r)]
        lat = [r["latency_sec"] for r in ok]
        cit_t = sum(r["citations_total"] for r in ans)
        per_q[s] = {"correct": corr, "faithful": faith, "recall": {r["id"]: r["recall@k"] for r in ans}}
        agent_x = [r["extra"] for r in ok if s == "agent"]
        out[s] = {
            "n_answerable": len(ans), "n_unanswerable": len(unans), "n_borderline": len(border), "errors": len(rs) - len(ok),
            "recall@k": mean_ci([r["recall@k"] for r in ans]),
            "correctness_credit": mean_ci(list(corr.values())),
            "strictly_correct": mean_ci([float(v == 1.0) for v in corr.values()]),
            "faithful": mean_ci(list(faith.values())),
            "refusal_rate_unanswerable": mean_ci(refuse),
            "abstain_rate_borderline": mean_ci([float(bool(J(r)["refused"])) for r in border if J(r)]),
            "citation_validity": round(sum(r["citations_valid"] for r in ans) / cit_t, 3) if cit_t else None,
            "latency_sec": {"avg": round(statistics.mean(lat), 2), "p50": round(percentile(lat, .5), 2), "p95": round(percentile(lat, .95), 2)} if lat else None,
            "llm_calls_avg": round(statistics.mean(r["llm_calls"] for r in ok), 2) if ok else None,
            "judged": len(corr) + len(refuse),
        }
        if agent_x:
            out[s]["retry_rate"] = round(sum(x["retry_count"] > 0 for x in agent_x) / len(agent_x), 3)
            first = [x["confidence_history"][0] for x in agent_x if x["confidence_history"]]
            out[s]["critic_first_confidence"] = {"mean": round(statistics.mean(first), 3), "frac_zero": round(sum(c == 0 for c in first) / len(first), 3)} if first else None

    comparisons = {}
    for a, b in (("agent", "hybrid"), ("agent", "multi_query"), ("multi_query", "hybrid")):
        comparisons[f"{a} - {b}"] = {m: paired_diff(per_q[a][m], per_q[b][m]) for m in ("correct", "faithful", "recall")}

    payload = {"generated_at": datetime.now(timezone.utc).isoformat(), "systems": out, "paired_differences": comparisons}
    (RESULTS / "agent_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("collection_id"); r.add_argument("--limit", type=int)
    r.add_argument("--max-calls", type=int, help="hard cap on total LLM requests")
    r.add_argument("--dataset", default="core", help="question set, e.g. core, probe (see benchmark/questions.py)")
    sub.add_parser("export-judge"); sub.add_parser("score")
    args = ap.parse_args()
    {"run": cmd_run, "export-judge": cmd_export_judge, "score": cmd_score}[args.cmd](args)
