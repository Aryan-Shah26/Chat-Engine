import json
import warnings
from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from src.core.config import settings

_embedder = None
_reranker = None


def _chroma_path(collection_id: str) -> str:
    return str(Path(settings.data_dir) / collection_id / "chroma_db")


# Settings that shape what is stored in a collection. A different embedder makes the stored vectors unusable
# (wrong dimension or meaningless distances); the rest only make a collection inconsistent with new uploads.
INDEX_KEYS = ("embedding_model", "chunk_size", "chunk_overlap", "pdf_sort_text", "reflow_text", "include_tables")


def _manifest_path(collection_id: str) -> Path:
    return Path(settings.data_dir) / collection_id / "index_config.json"


def write_index_manifest(collection_id: str) -> None:
    _manifest_path(collection_id).write_text(json.dumps({k: getattr(settings, k) for k in INDEX_KEYS}, indent=1), encoding="utf-8")


def check_index_manifest(collection_id: str) -> None:
    """Fail on an embedder mismatch, warn on other drift. Collections built before manifests existed are skipped."""
    path = _manifest_path(collection_id)
    if not path.exists():
        return
    built = json.loads(path.read_text(encoding="utf-8"))
    if built.get("embedding_model") != settings.embedding_model:
        raise ValueError(
            f"Collection '{collection_id}' was indexed with embedding model '{built.get('embedding_model')}' but the "
            f"app is configured for '{settings.embedding_model}'. Re-index the collection or restore the setting.")
    drift = {k: (v, getattr(settings, k)) for k, v in built.items() if getattr(settings, k, v) != v}
    if drift:
        warnings.warn(f"Collection '{collection_id}' was indexed with different settings (built, now): {drift}")


def get_embedder() -> HuggingFaceEmbeddings:
    global _embedder
    if _embedder is None:
        _embedder = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return _embedder


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.reranker_model)
    return _reranker


def build_chroma_retriever(chunks: list[dict], collection_id: str, top_k: int = 5):
    """Builds a Chroma retriever scoped to a single collection_id."""
    embedder = get_embedder()
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    vectorstore = Chroma.from_texts(
        texts=texts, embedding=embedder, metadatas=metadatas,
        persist_directory=_chroma_path(collection_id),
    )
    write_index_manifest(collection_id)
    return vectorstore.as_retriever(search_kwargs={"k": max(top_k * 6, 36)}), vectorstore


def load_chroma_retriever(collection_id: str, top_k: int = 5):
    """Loads a persisted Chroma retriever for a collection_id."""
    check_index_manifest(collection_id)
    embedder = get_embedder()
    vectorstore = Chroma(persist_directory=_chroma_path(collection_id), embedding_function=embedder)
    return vectorstore.as_retriever(search_kwargs={"k": max(top_k * 6, 36)}), vectorstore


def add_chroma_retriever(chunks: list[dict], vectorstore: Chroma):
    """Adds new chunks to an existing Chroma retriever, replacing previous chunks for the same source."""
    if not chunks:
        return
    # Delete old chunks for any source being updated
    sources_to_update = {c.get("metadata", {}).get("source") for c in chunks if c.get("metadata")}
    for src in sources_to_update:
        if src:
            try:
                vectorstore.delete(where={"source": src})
            except Exception:
                pass

    vectorstore.add_texts(
        texts=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )



def _rerank_pool(docs: list) -> list:
    n = settings.rerank_candidates
    return docs[:n] if n else docs


def rerank(query: str, docs: list, top_k: int = 5) -> list:
    docs = _rerank_pool(docs)
    if settings.reranker_model == "none":  # keep the fused (RRF) order
        return docs[:top_k]
    reranker = get_reranker()
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    scored = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored[:top_k]]


def rerank_with_scores(query: str, docs: list, top_k: int = 5) -> tuple[list, list[float]]:
    """Like rerank() but also returns the cross-encoder scores of the top-k docs."""
    docs = _rerank_pool(docs)
    if settings.reranker_model == "none":
        return docs[:top_k], [0.0] * len(docs[:top_k])
    reranker = get_reranker()
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    scored = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [doc for doc, _ in scored], [round(float(s), 4) for _, s in scored]
