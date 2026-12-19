"""Lexical-overlap measure used to certify that paraphrase questions avoid the passage's keywords."""
import re

from src.retrieval.bm25_retriever import _STOPWORDS

# Method/paper names may appear in a question (they identify the paper, not the answer).
NAMES = {"bert", "roberta", "transformer", "transformers", "lora", "rag", "dpr", "realm", "selfrag", "self", "sbert",
         "sentence", "adapters", "adapter", "prefix", "tuning", "prefixtuning", "attention"}
QWORDS = {"what", "which", "how", "why", "when", "does", "did", "many", "much", "used", "use", "using", "make", "makes", "made"}


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def overlap(question: str, passage: str) -> float:
    """Share of the question's content words (no stopwords, question words or paper names) found in the passage."""
    skip = _STOPWORDS | NAMES | QWORDS
    q = [t for t in tokens(question) if t not in skip and len(t) > 2]
    if not q:
        return 0.0
    p = set(tokens(passage))
    return sum(t in p for t in q) / len(q)
