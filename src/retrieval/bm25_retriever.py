import json
import re
from pathlib import Path

from langchain_community.retrievers import BM25Retriever

from src.core.config import settings


_STOPWORDS = frozenset(
    "a an and are as at be been but by can for from had has have how in is it its of on or that the their "
    "there these this those to was were what when where which who why will with does do did not into than then".split()
)


def _regex_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in _STOPWORDS]


def _preprocess():
    """Default LangChain BM25 tokenization is str.split(): case- and punctuation-sensitive."""
    return _regex_tokens if settings.bm25_tokenizer == "regex" else str.split


def _store_path(collection_id: str) -> Path:
    return Path(settings.data_dir) / collection_id / "bm25_chunks.json"


def build_bm25_retriever(chunks: list[dict], collection_id: str, top_k: int = 5):
    """Builds a BM25 retriever and persists raw chunks so the index can be rebuilt on reload."""
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    retriever = BM25Retriever.from_texts(texts=texts, metadatas=metadatas, preprocess_func=_preprocess())
    retriever.k = max(top_k * 6, 36)
    _save_chunks(chunks, collection_id)
    return retriever


def load_bm25_retriever(collection_id: str, top_k: int = 5):
    """Rebuilds the BM25 retriever from persisted chunks. None if nothing's been ingested yet."""
    path = _store_path(collection_id)
    if not path.exists():
        return None
    chunks = json.loads(path.read_text())
    return build_bm25_retriever(chunks, collection_id, top_k=top_k)


def add_bm25_retriever(new_chunks: list[dict], collection_id: str, top_k: int = 5):
    """
    Merges new chunks with persisted ones and rebuilds.
    Replaces existing chunks for the same source filename to prevent duplicate chunk bloat.
    """
    path = _store_path(collection_id)
    existing = json.loads(path.read_text()) if path.exists() else []
    new_sources = {c["metadata"].get("source") for c in new_chunks if c.get("metadata")}
    retained = [c for c in existing if c.get("metadata", {}).get("source") not in new_sources]
    merged = retained + new_chunks
    return build_bm25_retriever(merged, collection_id, top_k=top_k)



def _save_chunks(chunks: list[dict], collection_id: str):
    path = _store_path(collection_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(chunks))
