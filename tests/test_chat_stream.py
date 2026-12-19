"""Streaming chat endpoint: event order and error handling, with a scripted LLM and fake retrieval."""
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routers import chat


class StubClient:
    def __init__(self, fail=False):
        self.fail = fail

    def complete_stream(self, messages, max_tokens=512, temperature=0.2, use_critic=False):
        if self.fail:
            raise RuntimeError("Groq API rate limit reached. Please try again shortly.")
        yield from ["Hello ", "world [a.pdf - Page 1]."]


@pytest.fixture
def client(monkeypatch):
    doc = SimpleNamespace(page_content="x" * 900, metadata={"source": "a.pdf", "page": 1})
    monkeypatch.setattr(chat, "_prepare", lambda cid, payload: (None, None))
    monkeypatch.setattr(chat, "hybrid_search", lambda *a, **k: [doc])
    monkeypatch.setattr(chat, "save_query_metrics", lambda *a, **k: None)
    app = FastAPI()
    app.include_router(chat.router)
    return TestClient(app)


def events(resp):
    return [json.loads(line) for line in resp.text.splitlines() if line]


def ask(client, **body):
    return client.post("/collections/c1/chat/stream", json={"question": "hi", "verify_citations": False, **body})


def test_stream_emits_status_then_tokens_then_final(client, monkeypatch):
    monkeypatch.setattr(chat, "get_llm_client", lambda: StubClient())
    ev = events(ask(client))
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "status" and kinds[-1] == "final" and kinds.count("token") == 2
    assert "".join(e["text"] for e in ev if e["type"] == "token") == "Hello world [a.pdf - Page 1]."
    final = ev[-1]
    assert final["answer"].startswith("Hello world") and final["sources"] == ["a.pdf - Page 1"]
    assert final["passages"][0]["source"] == "a.pdf" and len(final["passages"][0]["text"]) == chat.PASSAGE_PREVIEW_CHARS


def test_stream_reports_llm_failure_as_error_event(client, monkeypatch):
    monkeypatch.setattr(chat, "get_llm_client", lambda: StubClient(fail=True))
    ev = events(ask(client))
    assert ev[-1]["type"] == "error" and "rate limit" in ev[-1]["detail"]


def test_plain_chat_endpoint_still_returns_full_response_with_passages(client, monkeypatch):
    monkeypatch.setattr(chat, "get_llm_client", lambda: StubClient())
    r = client.post("/collections/c1/chat", json={"question": "hi", "verify_citations": False})
    assert r.status_code == 200 and r.json()["passages"][0]["page"] == 1
