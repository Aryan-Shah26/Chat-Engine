import json
import os
import re
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

MODES = {
    "hybrid": "Fast. Dense + keyword search, reranked.",
    "multi_query": "Rewrites your question several ways first. Better recall, slower.",
    "multi_source": "Pulls passages from each document. For comparing documents.",
    "agentic": "Plans, checks its own confidence and retries. Slowest.",
}
EXAMPLES = ["Summarize the main ideas in these documents.", "What are the key results?", "What limitations are mentioned?"]

# Mirrors src/generation/citation_check.py: [file.pdf - Page 3] (ASCII or CJK brackets).
CITATION = re.compile(r"[\[【]\s*([^\[\]【】]+?)\s*(?:[-–—:,]\s*[Pp](?:age)?\.?\s*(\d+))?\s*[\]】]")

VERMILION, TEAL = "#B8432B", "#2F5D62"  # keep in step with .streamlit/config.toml

st.set_page_config(page_title="RAG Chat Engine", page_icon=":material/auto_stories:", layout="wide")
# Static first-party CSS and markup only: nothing user- or model-written is ever passed with unsafe_allow_html.
st.markdown(f"<style>{(Path(__file__).parent / 'theme.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.markdown(
    '<div class="masthead"><div class="overline">A reading room for your documents</div>'
    "<h1>RAG Chat Engine</h1>"
    '<p class="tagline">Ask a question. Every claim comes back footnoted to the page it came from.</p>'
    '<div class="ornament">❦</div></div>',
    unsafe_allow_html=True,
)

for key, default in (("metrics_history", []), ("last_metrics", None), ("chats", {}), ("uploader_key", 0), ("flash", [])):
    if key not in st.session_state:
        st.session_state[key] = default


# ===================== API HELPERS =====================
def api_error(resp: requests.Response, fallback: str) -> str:
    try:
        return resp.json().get("detail", fallback)
    except ValueError:
        return fallback


@st.cache_data(ttl=5, show_spinner=False)
def fetch_collections():
    resp = requests.get(f"{API_URL}/collections", timeout=10)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=5, show_spinner=False)
def fetch_documents(collection_id: str):
    resp = requests.get(f"{API_URL}/collections/{collection_id}/documents", timeout=10)
    return resp.json() if resp.ok else []


@st.cache_data(ttl=10, show_spinner=False)
def fetch_summary(collection_id: str):
    try:
        resp = requests.get(f"{API_URL}/collections/{collection_id}/metrics/summary", timeout=10)
        return resp.json() if resp.ok else None
    except requests.RequestException:
        return None


# ===================== SIDEBAR =====================
with st.sidebar:
    st.header("Collections")
    try:
        collections = fetch_collections()
    except requests.RequestException:
        st.error(f"Can't reach the API at `{API_URL}`. Start it with `uvicorn src.api.main:app`, then refresh.")
        st.stop()
    names = {c["name"]: c["id"] for c in collections}

    for kind, msg in st.session_state.flash:
        (st.success if kind == "ok" else st.error)(msg)
    st.session_state.flash = []

    with st.expander("New collection", expanded=not names):
        new_name = st.text_input("Name", key="new_collection_name", label_visibility="collapsed", placeholder="Collection name")
        if st.button("Create", disabled=not new_name):
            resp = requests.post(f"{API_URL}/collections", json={"name": new_name}, timeout=10)
            st.session_state.flash.append(("ok", f"Created “{new_name}”.") if resp.ok else ("err", api_error(resp, "Could not create collection.")))
            st.cache_data.clear()
            st.rerun()

    if not names:
        st.info("Create a collection, then upload documents to start asking questions.")
        st.stop()

    selected_name = st.selectbox("Active collection", list(names.keys()))
    collection_id = names[selected_name]

    docs = fetch_documents(collection_id)
    with st.expander(f"Documents ({len(docs)})", expanded=not docs):
        for d in docs:
            st.caption(f"📄 {d['filename']} · {d['chunk_count']} chunks")
        uploaded = st.file_uploader(
            "Add documents", type=["pdf", "html", "txt", "md"], accept_multiple_files=True,
            key=f"upload_{st.session_state.uploader_key}",
        )
        if st.button("Ingest", disabled=not uploaded):
            for f in uploaded:
                with st.spinner(f"Ingesting {f.name}…"):
                    resp = requests.post(f"{API_URL}/collections/{collection_id}/documents", files={"file": (f.name, f.getvalue())}, timeout=600)
                st.session_state.flash.append(
                    ("ok", f"Indexed {f.name}: {resp.json()['chunk_count']} chunks") if resp.ok
                    else ("err", f"{f.name}: {api_error(resp, 'Ingestion failed')}")
                )
            st.session_state.uploader_key += 1
            st.cache_data.clear()
            st.rerun()

    st.divider()
    mode = st.radio("Query mode", list(MODES), captions=list(MODES.values()))
    verify = st.checkbox("Verify citations", value=True, help="Checks each cited claim against its source. Adds a few seconds.")
    if st.button("Clear this chat", disabled=not st.session_state.chats.get(collection_id)):
        st.session_state.chats[collection_id] = []
        st.rerun()


# ===================== CHAT HELPERS =====================
def footnote_answer(answer: str, passages: list[dict]):
    """Replace [file - Page N] tags with numbered markers. Returns (text, ordered [(n, source, page)])."""
    known = {p["source"] for p in passages}
    order: dict[tuple, int] = {}

    def swap(m: re.Match) -> str:
        source, page = m.group(1).strip(), (int(m.group(2)) if m.group(2) else None)
        if page is None and source not in known:  # a plain [bracketed phrase], not a citation
            return m.group(0)
        return f":red-badge[{order.setdefault((source, page), len(order) + 1)}]"

    text = CITATION.sub(swap, answer)
    return text, [(n, s, p) for (s, p), n in order.items()]


def passage_text(passages: list[dict], source: str, page: int | None) -> str:
    hits = [p["text"] for p in passages if p["source"] == source and (page is None or p["page"] == page)]
    return "\n\n---\n\n".join(hits)


def render_assistant(msg: dict):
    text, cited = footnote_answer(msg["answer"], msg["passages"])
    st.markdown(text)
    m = msg.get("metrics", {})
    bits = [msg["mode"]]
    if m.get("total_sec"):
        bits.append(f"{m['total_sec']:.1f}s")
    if m.get("citations_extracted"):
        bits.append(f"{m.get('citations_verified', 0)}/{m['citations_extracted']} citations verified")
    st.caption(" · ".join(bits))

    if cited:
        st.markdown('<div class="footnotes-label">Footnotes</div>', unsafe_allow_html=True)
        for n, source, page in cited:
            with st.expander(f"[{n}] {source}" + (f" · page {page}" if page else "")):
                st.write(passage_text(msg["passages"], source, page) or "Passage preview unavailable.")
    cited_keys = {(s, p) for _, s, p in cited}
    others = [p for p in msg["passages"] if (p["source"], p["page"]) not in cited_keys and (p["source"], None) not in cited_keys]
    if others:
        with st.expander(f"Other retrieved passages ({len(others)})"):
            for p in others:
                st.caption(f"{p['source']} · page {p['page']}")
                st.write(p["text"])


def stream_reply(question: str) -> dict | None:
    """POST to the streaming endpoint and draw progress + tokens live. Returns the assistant message, or None on error."""
    holder = st.empty()
    status = holder.status("Working…", expanded=False)
    box = st.empty()
    draft = ""
    try:
        with requests.post(
            f"{API_URL}/collections/{collection_id}/chat/stream",
            json={"question": question, "mode": mode, "verify_citations": verify},
            stream=True, timeout=(10, 300),
        ) as resp:
            if not resp.ok:
                status.update(label="Failed", state="error")
                st.error(api_error(resp, "Query failed."))
                return None
            for line in resp.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "status":
                    status.update(label=event["text"])
                elif event["type"] == "token":
                    draft += event["text"]
                    box.markdown(draft + "▌")
                elif event["type"] == "error":
                    status.update(label="Failed", state="error")
                    box.empty()
                    st.error(event["detail"])
                    return None
                elif event["type"] == "final":
                    holder.empty()  # progress bar has done its job; the answer takes its place
                    box.empty()
                    return {"role": "assistant", "mode": mode, "answer": event["answer"], "passages": event["passages"], "metrics": event["metrics"]}
    except requests.RequestException as e:
        status.update(label="Failed", state="error")
        st.error(f"Lost connection to the API ({type(e).__name__}). Check that it is running and try again.")
        return None
    status.update(label="Failed", state="error")
    st.error("The answer ended unexpectedly. Please try again.")
    return None


def remember_metrics(question: str, metrics: dict):
    if metrics:
        metrics = {**metrics, "_question": question, "_query_index": len(st.session_state.metrics_history) + 1}
        st.session_state.last_metrics = metrics
        st.session_state.metrics_history.append(metrics)


# ===================== TABS =====================
tab_chat, tab_metrics, tab_benchmark = st.tabs([":material/forum: Chat", ":material/monitoring: Metrics", ":material/emoji_events: Benchmark"])

# ===================== CHAT TAB =====================
with tab_chat:
    history = st.session_state.chats.setdefault(collection_id, [])
    messages = st.container()  # created before the input so new turns draw above it instead of below
    prompt = st.chat_input("Ask a question about your documents", disabled=not docs) or st.session_state.pop("pending_prompt", None)

    with messages:
        hints = st.empty()  # always emitted, so leftovers from the previous run are replaced immediately
        if not history and not prompt:
            with hints.container():
                if docs:
                    st.caption(f"Ask anything about the {len(docs)} document(s) in “{selected_name}”, or start with one of these:")
                    for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
                        if col.button(example, key=f"example_{example}", use_container_width=True):
                            st.session_state.pending_prompt = example
                            st.rerun()
                else:
                    st.info("This collection has no documents yet. Open **Documents** in the sidebar and upload some.")
        for msg in history:
            with st.chat_message(msg["role"], avatar=":material/person:" if msg["role"] == "user" else ":material/auto_stories:"):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    render_assistant(msg)

        if prompt:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(prompt)
            with st.chat_message("assistant", avatar=":material/auto_stories:"):
                reply = stream_reply(prompt)
                if reply:
                    render_assistant(reply)
            if reply:  # a failed question is not kept, so a retry doesn't leave an unanswered turn
                history += [{"role": "user", "content": prompt}, reply]
                remember_metrics(prompt, reply["metrics"])


# ===================== METRICS TAB =====================
def latency_section(m: dict):
    if m.get("query_mode") == "agentic":
        data = {"Planner": m.get("planner_sec"), "Retriever": m.get("retriever_sec"), "Critic": m.get("critic_sec"),
                "Answer": m.get("answer_generation_sec"), "Citation check": m.get("citation_verification_sec")}
    else:
        gen, ttft = m.get("generation_sec") or 0, m.get("ttft_sec") or 0
        data = {"Retrieval": m.get("retrieval_sec"), "First token": ttft, "Rest of answer": max(0, gen - ttft),
                "Citation check": m.get("citation_verification_sec")}
    df = pd.DataFrame([{"Phase": k, "Seconds": v} for k, v in data.items() if v])
    if df.empty:
        st.caption("No latency data available.")
        return
    st.altair_chart(
        alt.Chart(df).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X("Seconds:Q", title="Seconds"), y=alt.Y("Phase:N", sort="-x", title=""),
            color=alt.Color("Phase:N", legend=None),
            tooltip=["Phase", alt.Tooltip("Seconds:Q", format=".3f")],
        ).properties(height=200),
        use_container_width=True,
    )


def retrieval_section(m: dict):
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg reranker score", f"{m.get('avg_reranker_score', 0):.3f}")
    c2.metric("Dense / keyword overlap", f"{m.get('dense_sparse_overlap', 0):.0%}")
    c3.metric("Unique sources", m.get("unique_sources", "N/A"))
    scores = m.get("reranker_scores", [])
    if scores:
        df = pd.DataFrame([{"Chunk": f"Chunk {i + 1}", "Score": s} for i, s in enumerate(scores)])
        st.altair_chart(
            alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Chunk:N", sort=None, title=""), y=alt.Y("Score:Q", title="Relevance score"),
                color=alt.Color("Score:Q", legend=None),
                tooltip=["Chunk", alt.Tooltip("Score:Q", format=".4f")],
            ).properties(height=180),
            use_container_width=True,
        )


def citation_section(m: dict):
    extracted, verified = m.get("citations_extracted", 0), m.get("citations_verified", 0)
    halluc = m.get("hallucination_rate")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cited claims", extracted)
    c2.metric("Verified", verified)
    c3.metric("Hallucination rate", f"{halluc:.0%}" if halluc is not None else "N/A")
    if not extracted:
        st.caption("No citations to verify (verification may be switched off).")


def agent_section(m: dict):
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Critic confidence", f"{m.get('critic_confidence', 0):.2f}")
    a2.metric("Retries", m.get("retry_count", 0))
    a3.metric("Queries generated", m.get("planner_queries_generated", "N/A"))
    a4.metric("Confidence change", f"{m.get('confidence_improvement', 0):+.2f}")
    hist = m.get("confidence_history", [])
    if len(hist) > 1:
        df = pd.DataFrame([{"Attempt": i + 1, "Confidence": c} for i, c in enumerate(hist)])
        st.altair_chart(
            alt.Chart(df).mark_line(point=True, strokeWidth=3).encode(
                x=alt.X("Attempt:O"), y=alt.Y("Confidence:Q", scale=alt.Scale(domain=[0, 1])),
                tooltip=["Attempt", alt.Tooltip("Confidence:Q", format=".3f")],
            ).properties(height=180),
            use_container_width=True,
        )


def session_section(history: list[dict]):
    df = pd.DataFrame(history)
    cols = {"total_sec": "Total latency (s)", "citation_accuracy": "Citation accuracy"}
    for col, title in cols.items():
        if col in df.columns and df[col].notna().any():
            d = df[["_query_index", col]].dropna().rename(columns={"_query_index": "Query #", col: title})
            st.altair_chart(
                alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
                    x=alt.X("Query #:O"), y=alt.Y(f"{title}:Q"), tooltip=["Query #", alt.Tooltip(f"{title}:Q", format=".3f")],
                ).properties(height=160),
                use_container_width=True,
            )
    shown = [c for c in df.columns if not c.startswith("_") and c not in ("reranker_scores", "confidence_history")]
    with st.expander("Full table"):
        st.dataframe(df[shown], use_container_width=True, hide_index=True)


def lifetime_section(cid: str):
    s = fetch_summary(cid)
    if s is None:
        st.caption("Lifetime metrics are unavailable right now.")
    elif not s.get("total_queries"):
        st.caption("No saved queries yet for this collection.")
    else:
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Queries", s["total_queries"])
        l2.metric("Avg latency", f"{s.get('avg_total_latency', 0):.2f}s")
        ca, hr = s.get("avg_citation_accuracy"), s.get("avg_hallucination_rate")
        l3.metric("Avg citation accuracy", f"{ca:.0%}" if ca is not None else "N/A")
        l4.metric("Avg hallucination", f"{hr:.0%}" if hr is not None else "N/A")


with tab_metrics:
    m, hist = st.session_state.last_metrics, st.session_state.metrics_history
    if m is None:
        st.info("Ask a question in the Chat tab to see how it performed.")
    else:
        st.markdown(f"**Last query:** *{m.get('_question', '')}*  ·  mode `{m.get('query_mode', 'N/A')}`")
        k1, k2, k3, k4 = st.columns(4)
        total, ttft, acc = m.get("total_sec"), m.get("ttft_sec"), m.get("citation_accuracy")
        k1.metric("Total latency", f"{total:.2f}s" if total else "N/A")
        k2.metric("Time to first token", f"{ttft * 1000:.0f} ms" if ttft is not None else "N/A")
        k3.metric("Citation accuracy", f"{acc:.0%}" if acc is not None else "N/A")
        k4.metric("Passages used", m.get("chunks_retrieved", "N/A"))

        with st.expander("Where the time went", expanded=True):
            latency_section(m)
        with st.expander("Retrieval quality"):
            retrieval_section(m)
        with st.expander("Citation verification"):
            citation_section(m)
        if m.get("query_mode") == "agentic":
            with st.expander("Agent reasoning", expanded=True):
                agent_section(m)
        if len(hist) > 1:
            with st.expander(f"This session ({len(hist)} queries)"):
                session_section(hist)
    with st.expander("Lifetime averages for this collection", expanded=m is None):
        lifetime_section(collection_id)


# ===================== BENCHMARK TAB =====================
with tab_benchmark:
    st.subheader("Retrieval strategy benchmark")
    st.caption("Offline evaluation from `python -m benchmark.run <collection_id>`: dense vs keyword (BM25) vs hybrid retrieval.")
    try:
        bresp = requests.get(f"{API_URL}/benchmark/latest", timeout=10)
        bench = bresp.json() if bresp.ok else {"available": False}
    except requests.RequestException:
        bench = {"available": False}

    if not bench.get("available"):
        st.info("No benchmark results yet. Run `python -m benchmark.run <collection_id>` to generate one.")
    else:
        reviewed = bench.get("reviewed")
        st.markdown(
            f"**Generated:** `{bench['generated_at']}`  ·  **Collection:** `{bench['collection_id']}`  ·  "
            f"**Questions:** {bench['dataset_size']}" + (f" ({reviewed} human-reviewed)" if reviewed is not None else "")
            + f"  ·  **Top-k:** `{bench['top_k']}`"
        )
        for name, reason in (bench.get("skipped") or {}).items():
            st.warning(f"`{name}` skipped: {reason}")

        quality = {n: q for n, q in bench["quality"].items() if q is not None}
        if quality:
            best = max(quality, key=lambda n: quality[n]["recall@k"])
            b1, b2, b3 = st.columns(3)
            b1.metric(f"Best recall@{bench['top_k']}", f"{quality[best]['recall@k']:.2f}", help=f"Strategy: {best}")
            b2.metric("Best MRR", f"{max(q['mrr'] for q in quality.values()):.2f}")
            lat = {n: x for n, x in bench["latency"].items() if x is not None}
            if lat:
                fastest = min(lat, key=lambda n: lat[n]["p50_sec"])
                b3.metric("Fastest median latency", f"{lat[fastest]['p50_sec'] * 1000:.0f} ms", help=f"Strategy: {fastest}")

            qdf = pd.DataFrame([
                {"Strategy": n, "Recall@k": q["recall@k"], "MRR": q["mrr"], "Precision@k": q["context_precision@k"],
                 "Avg chunks": q["avg_chunks"], "Avg sources": q["avg_sources"]} for n, q in quality.items()
            ])
            st.dataframe(qdf, use_container_width=True, hide_index=True)
            with st.expander("Chart"):
                qmelt = qdf.melt(id_vars="Strategy", value_vars=["Recall@k", "MRR", "Precision@k"], var_name="Metric", value_name="Score")
                st.altair_chart(
                    alt.Chart(qmelt).mark_bar().encode(
                        x=alt.X("Strategy:N", title=""), y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("Strategy:N", legend=None), column=alt.Column("Metric:N", title=""),
                        tooltip=["Strategy", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                    ).properties(height=200, width=130)
                )

        latency_rows = [{"Strategy": n, "Avg": x["avg_sec"], "P50": x["p50_sec"], "P95": x["p95_sec"], "Min": x["min_sec"], "Max": x["max_sec"]}
                        for n, x in bench["latency"].items() if x is not None]
        if latency_rows:
            with st.expander("Latency (seconds)"):
                ldf = pd.DataFrame(latency_rows)
                st.dataframe(ldf, use_container_width=True, hide_index=True)
                lmelt = ldf.melt(id_vars="Strategy", value_vars=["P50", "P95"], var_name="Percentile", value_name="Seconds")
                st.altair_chart(
                    alt.Chart(lmelt).mark_bar().encode(
                        x=alt.X("Strategy:N", title=""), y=alt.Y("Seconds:Q"),
                        color=alt.Color("Percentile:N", scale=alt.Scale(range=[TEAL, VERMILION])), xOffset="Percentile:N",
                        tooltip=["Strategy", "Percentile", alt.Tooltip("Seconds:Q", format=".4f")],
                    ).properties(height=220),
                    use_container_width=True,
                )

        if bench.get("baseline"):
            with st.expander("Change vs baseline"):
                base_q, base_l = bench["baseline"]["quality"], bench["baseline"]["latency"]
                rows = {}
                for n, q in quality.items():
                    bq = base_q.get(n)
                    if bq:
                        rows[n] = {"Strategy": n, "Recall@k Δ": round(q["recall@k"] - bq["recall@k"], 4), "MRR Δ": round(q["mrr"] - bq["mrr"], 4)}
                for n, x in bench["latency"].items():
                    bl = base_l.get(n)
                    if x and bl and bl["p95_sec"] and n in rows:
                        rows[n]["P95 latency Δ"] = f"{(x['p95_sec'] - bl['p95_sec']) / bl['p95_sec']:+.1%}"
                if rows:
                    st.dataframe(pd.DataFrame(rows.values()), use_container_width=True, hide_index=True)

        with st.expander("Per-query breakdown"):
            pick = st.selectbox("Strategy", list(bench["per_query"].keys()))
            pq = bench["per_query"].get(pick, [])
            if pq:
                st.dataframe(pd.DataFrame(pq), use_container_width=True, hide_index=True)
            else:
                st.caption("No per-query data (strategy was skipped).")
