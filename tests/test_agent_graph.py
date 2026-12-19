"""Agent graph tests with a scripted LLM stub: no network, no quota."""
from types import SimpleNamespace

import pytest

from src.agent.graph import MAX_ATTEMPTS, build_agent_graph, run_agent
from src.core.config import settings


class StubClient:
    """Answers each prompt type from a script; records which kinds of calls were made."""

    def __init__(self, critic_replies):
        self.critic_replies = list(critic_replies)
        self.calls = []

    def complete(self, messages, max_tokens=512, temperature=0.2, use_critic=False):
        prompt = messages[0]["content"]
        if prompt.startswith("Generate"):
            self.calls.append("planner")
            return "alternative one\nalternative two"
        if prompt.startswith("Rate 0-1"):
            self.calls.append("critic")
            return self.critic_replies.pop(0) if len(self.critic_replies) > 1 else self.critic_replies[0]
        raise AssertionError(f"unexpected prompt: {prompt[:40]}")

    def complete_stream(self, messages, max_tokens=512, temperature=0.2, use_critic=False):
        self.calls.append("answer")
        yield "The answer is 42 [a.pdf - Page 1]."


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query):
        return self.docs


def doc(text="chunk text", source="a.pdf", page=1):
    return SimpleNamespace(page_content=text, metadata={"source": source, "page": page})


@pytest.fixture(autouse=True)
def no_reranker(monkeypatch):
    monkeypatch.setattr(settings, "reranker_model", "none")  # skip loading the cross-encoder


def run(critic_replies, docs):
    client = StubClient(critic_replies)
    app = build_agent_graph(client, FakeRetriever(docs), None, top_k=3)
    return client, run_agent(app, "what is the answer?")


def test_confident_critic_answers_without_retry():
    client, state = run(["0.9"], [doc("a"), doc("b")])
    assert client.calls == ["planner", "critic", "answer"]
    assert state["metrics"]["retry_count"] == 0 and state["answer"].startswith("The answer is 42")


def test_low_confidence_retries_once_then_answers():
    client, state = run(["0.1"], [doc("a")])
    assert client.calls == ["planner", "critic", "planner", "critic", "answer"]
    assert state["metrics"]["retry_count"] == MAX_ATTEMPTS - 1
    assert state["metrics"]["confidence_history"] == [0.1, 0.1]


def test_retry_can_recover_and_reports_improvement():
    client, state = run(["0.2", "0.8"], [doc("a")])
    assert client.calls.count("planner") == 2 and state["metrics"]["confidence_improvement"] == pytest.approx(0.6)


def test_unparseable_critic_reply_counts_as_zero_and_is_flagged():
    client, state = run(["very confident"], [doc("a")])
    assert state["metrics"]["critic_parse_failures"] == MAX_ATTEMPTS  # one per critic call, none silent
    assert state["metrics"]["retry_count"] == MAX_ATTEMPTS - 1


def test_no_documents_skips_critic_and_declines():
    client, state = run(["0.9"], [])
    assert "critic" not in client.calls and "answer" not in client.calls  # canned reply, no generation call
    assert "could not find" in state["answer"].lower()
