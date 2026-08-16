import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from src.core.config import settings

DB_PATH = Path(settings.data_dir) / "registry.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY (collection_id) REFERENCES collections(id)
);
CREATE TABLE IF NOT EXISTS query_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id TEXT NOT NULL,
    question TEXT,
    query_mode TEXT,
    total_sec REAL,
    retrieval_sec REAL,
    generation_sec REAL,
    citation_accuracy REAL,
    hallucination_rate REAL,
    avg_reranker_score REAL,
    chunks_retrieved INTEGER,
    citations_extracted INTEGER,
    citations_verified INTEGER,
    answer_length_words INTEGER,
    created_at REAL NOT NULL,
    FOREIGN KEY (collection_id) REFERENCES collections(id)
);
"""


@contextmanager
def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def create_collection(name: str) -> dict:
    cid, ts = str(uuid.uuid4()), time.time()
    with get_conn() as conn:
        conn.execute("INSERT INTO collections (id, name, created_at) VALUES (?, ?, ?)", (cid, name, ts))
    return {"id": cid, "name": name, "created_at": ts}


def get_collection(collection_id: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM collections WHERE id = ?", (collection_id,)).fetchone()
        return dict(row) if row else None


def list_collections() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM collections ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def register_document(collection_id: str, filename: str, chunk_count: int) -> dict:
    ts = time.time()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM documents WHERE collection_id = ? AND filename = ?",
            (collection_id, filename),
        ).fetchone()
        if row:
            did = row["id"]
            conn.execute(
                "UPDATE documents SET chunk_count = ?, created_at = ? WHERE id = ?",
                (chunk_count, ts, did),
            )
        else:
            did = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO documents (id, collection_id, filename, chunk_count, created_at) VALUES (?, ?, ?, ?, ?)",
                (did, collection_id, filename, chunk_count, ts),
            )
    return {"id": did, "collection_id": collection_id, "filename": filename, "chunk_count": chunk_count}



def list_documents(collection_id: str) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE collection_id = ? ORDER BY created_at", (collection_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def save_query_metrics(collection_id: str, question: str, metrics: dict) -> None:
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO query_metrics
               (collection_id, question, query_mode, total_sec, retrieval_sec,
                generation_sec, citation_accuracy, hallucination_rate,
                avg_reranker_score, chunks_retrieved, citations_extracted,
                citations_verified, answer_length_words, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                collection_id,
                question,
                metrics.get("query_mode"),
                metrics.get("total_sec"),
                metrics.get("retrieval_sec"),
                metrics.get("generation_sec"),
                metrics.get("citation_accuracy"),
                metrics.get("hallucination_rate"),
                metrics.get("avg_reranker_score"),
                metrics.get("chunks_retrieved"),
                metrics.get("citations_extracted"),
                metrics.get("citations_verified"),
                metrics.get("answer_length_words"),
                time.time(),
            ),
        )


def get_metrics_summary(collection_id: str) -> dict:
    with get_conn() as conn:
        row = conn.execute(
            """SELECT
                   COUNT(*)                     AS total_queries,
                   ROUND(AVG(total_sec), 4)     AS avg_total_latency,
                   ROUND(AVG(retrieval_sec), 4) AS avg_retrieval_latency,
                   ROUND(AVG(generation_sec), 4) AS avg_generation_latency,
                   ROUND(AVG(citation_accuracy), 4) AS avg_citation_accuracy,
                   ROUND(AVG(hallucination_rate), 4) AS avg_hallucination_rate,
                   ROUND(AVG(avg_reranker_score), 4) AS avg_reranker_score,
                   ROUND(AVG(chunks_retrieved), 2) AS avg_chunks_retrieved,
                   SUM(citations_extracted)      AS total_citations_extracted,
                   SUM(citations_verified)       AS total_citations_verified,
                   ROUND(AVG(answer_length_words), 1) AS avg_answer_length_words
               FROM query_metrics
               WHERE collection_id = ?""",
            (collection_id,),
        ).fetchone()
        return dict(row) if row else {}
