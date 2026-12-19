import re


def norm(s: str) -> str:
    """Whitespace/hyphenation-insensitive form, so quote matching survives PDF line breaks."""
    return re.sub(r"[\s\-]+", "", s).lower()


def _doc_key(doc) -> tuple:
    meta = doc.metadata
    return (meta.get("source"), meta.get("page"), meta.get("chunk"))


def _matcher(relevant: list):
    """
    Returns (n_targets, hit_fn). `relevant` entries are either
      {"quote": str}                              -> a doc is a hit if it contains the quote (chunking-proof), or
      {"source": str, "page": int, "chunk": int}  -> legacy chunk-id label.
    hit_fn(doc) -> set of target indices the doc satisfies.
    """
    quotes = [norm(r["quote"]) if "quote" in r else None for r in relevant]
    keys = [(r["source"], r["page"], r["chunk"]) if "quote" not in r else None for r in relevant]

    def hit(doc) -> set:
        text, key = None, _doc_key(doc)
        found = set()
        for i, (q, k) in enumerate(zip(quotes, keys)):
            if q is not None:
                text = text if text is not None else norm(doc.page_content)
                if q in text:
                    found.add(i)
            elif key == k:
                found.add(i)
        return found

    return len(relevant), hit


def recall_at_k(retrieved: list, relevant: list, k: int) -> float:
    """Fraction of relevant targets (quotes / chunks) covered by the top-k retrieved docs."""
    if not relevant:
        return 0.0
    n, hit = _matcher(relevant)
    covered = set().union(*(hit(d) for d in retrieved[:k])) if retrieved[:k] else set()
    return len(covered) / n


def mrr(retrieved: list, relevant: list) -> float:
    """Reciprocal rank of the first relevant doc found; 0 if none found."""
    _, hit = _matcher(relevant)
    for rank, doc in enumerate(retrieved, start=1):
        if hit(doc):
            return 1.0 / rank
    return 0.0


def context_precision(retrieved: list, relevant: list, k: int) -> float:
    """Fraction of top-k retrieved docs that contain at least one relevant target."""
    top = retrieved[:k]
    if not top:
        return 0.0
    _, hit = _matcher(relevant)
    return sum(1 for d in top if hit(d)) / len(top)
