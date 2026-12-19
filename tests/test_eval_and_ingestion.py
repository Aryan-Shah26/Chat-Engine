from types import SimpleNamespace

from src.core.config import settings
from src.eval.metrics import context_precision, mrr, norm, recall_at_k
from src.ingestion.chunker import chunk
from src.ingestion.parser import reflow_paragraphs
from src.retrieval import bm25_retriever as bm25


def doc(text, **meta):
    return SimpleNamespace(page_content=text, metadata=meta)


def test_metrics_module_exports_metric_functions():
    # Guards against the file being overwritten by unrelated code (it once held router code).
    import src.eval.metrics as m
    assert all(callable(getattr(m, n)) for n in ("recall_at_k", "mrr", "context_precision"))


def test_quote_matching_survives_line_breaks_and_hyphenation():
    docs = [doc("foo the quick brown\nfox jumps"), doc("nothing"), doc("second evi-\ndence here")]
    rel = [{"quote": "quick brown fox"}, {"quote": "second evidence"}]
    assert recall_at_k(docs, rel, 3) == 1.0
    assert recall_at_k(docs, rel, 1) == 0.5  # multi-evidence recall is the fraction of quotes covered
    assert mrr(docs[1:], rel) == 0.5
    assert abs(context_precision(docs, rel, 3) - 2 / 3) < 1e-9


def test_legacy_chunk_id_labels_still_work():
    d = doc("x", source="a.pdf", page=1, chunk=0)
    assert recall_at_k([d], [{"source": "a.pdf", "page": 1, "chunk": 0}], 5) == 1.0
    assert recall_at_k([d], [{"source": "a.pdf", "page": 2, "chunk": 0}], 5) == 0.0


def test_norm_ignores_case_whitespace_hyphens():
    assert norm("Self-\nAttention  Layer") == norm("selfattention layer")


def test_reflow_joins_wrapped_lines_but_keeps_paragraphs():
    assert reflow_paragraphs("a b\nc d\n\ne f") == "a b c d\n\ne f"


def test_chunker_reads_size_from_settings(monkeypatch):
    pages = [{"text": "word " * 600, "metadata": {"source": "s", "page": 1}}]
    monkeypatch.setattr(settings, "chunk_size", 500)
    monkeypatch.setattr(settings, "chunk_overlap", 0)
    small = chunk(pages)
    monkeypatch.setattr(settings, "chunk_size", 1500)
    big = chunk(pages)
    assert len(small) > len(big) and max(len(c["text"]) for c in small) <= 500


def test_bm25_regex_tokenizer_is_case_and_punctuation_insensitive(monkeypatch):
    monkeypatch.setattr(settings, "bm25_tokenizer", "regex")
    assert bm25._preprocess()("The Transformer, in BERT.") == ["transformer", "bert"]
    monkeypatch.setattr(settings, "bm25_tokenizer", "whitespace")
    assert bm25._preprocess()("The Transformer,") == ["The", "Transformer,"]


def test_rrf_weights_downweight_a_list():
    from src.retrieval.fusion import reciprocal_rank_fusion as rrf
    a, b = doc("only in a"), doc("only in b")
    assert rrf([a], [b])[0] is a  # tie -> first list wins
    assert rrf([a], [b], weights=(0.5, 1.0))[0] is b


def test_index_manifest_blocks_embedder_mismatch_and_skips_legacy(tmp_path, monkeypatch):
    import pytest
    from src.core.config import settings
    from src.retrieval import retriever as r

    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    (tmp_path / "c1").mkdir()
    r.check_index_manifest("c1")  # legacy collection without a manifest: no error
    r.write_index_manifest("c1")
    r.check_index_manifest("c1")  # same settings: fine
    monkeypatch.setattr(settings, "chunk_size", settings.chunk_size + 1)
    with pytest.warns(UserWarning, match="chunk_size"):
        r.check_index_manifest("c1")  # drift only warns
    monkeypatch.setattr(settings, "embedding_model", "other/model")
    with pytest.raises(ValueError, match="Re-index"):
        r.check_index_manifest("c1")
