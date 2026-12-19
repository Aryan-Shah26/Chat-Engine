import time

from src.core.llm_client import LLMClient
from src.generation.prompts import get_messages


def generate_answer(client: LLMClient, retrieved_docs: list, question: str, metrics=None, on_token=None) -> dict:
    if not retrieved_docs:
        return {
            "answer": "I could not find relevant information in the indexed documents.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[{doc.metadata['source']} - Page {doc.metadata['page']}]: {doc.page_content}"
        for doc in retrieved_docs
    )
    messages = get_messages(context, question)

    start = time.perf_counter()
    first_token_at = None
    chunks = []
    for delta in client.complete_stream(messages, max_tokens=2048, temperature=0.1):
        if first_token_at is None:
            first_token_at = time.perf_counter()
        chunks.append(delta)
        if on_token:
            on_token(delta)
    end = time.perf_counter()
    answer = "".join(chunks).strip()

    if metrics is not None:
        ttft = (first_token_at - start) if first_token_at else None
        total_gen = end - start
        # ~4 chars/token heuristic; good enough for throughput tracking without a tokenizer dependency
        approx_tokens = max(1, len(answer) // 4)
        metrics.record("ttft_sec", round(ttft, 4) if ttft is not None else None)
        metrics.record("tokens_generated_approx", approx_tokens)
        metrics.record("tokens_per_sec", round(approx_tokens / total_gen, 2) if total_gen > 0 else None)

    return {
        "answer": answer,
        "sources": [f"{doc.metadata['source']} - Page {doc.metadata['page']}" for doc in retrieved_docs],
    }