"""Headless UI tests (Streamlit AppTest) against a faked API: no server, no LLM."""
import json
from unittest.mock import MagicMock, patch
from pathlib import Path

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

# Absolute: newer Streamlit resolves relative paths against this file, not the cwd.
APP = Path(__file__).resolve().parent.parent / "ui" / "app.py"

EVENTS = [
    {"type": "status", "text": "Searching your documents…"},
    {"type": "token", "text": "Heads are 8 [a.pdf - Page 1]."},
    {"type": "final", "answer": "Heads are 8 [a.pdf - Page 1] and 64-dim [a.pdf - Page 1]. See [note].", "sources": ["a.pdf - Page 1"],
     "passages": [{"source": "a.pdf", "page": 1, "text": "h = 8 parallel attention layers"}, {"source": "b.pdf", "page": 4, "text": "unrelated"}],
     "metrics": {"total_sec": 1.5, "citations_extracted": 2, "citations_verified": 2, "query_mode": "hybrid"}},
]


def fake_get(url, **kw):
    r = MagicMock(ok=True)
    r.json.return_value = (
        [{"id": "c1", "name": "Demo", "created_at": 0}] if url.endswith("/collections")
        else [{"filename": "a.pdf", "chunk_count": 3}] if url.endswith("/documents")
        else {"total_queries": 0} if "summary" in url else {"available": False}
    )
    return r


def fake_post(url, **kw):
    resp = MagicMock(ok=True)
    resp.iter_lines.return_value = [json.dumps(e).encode() for e in EVENTS]
    resp.__enter__.return_value = resp
    return resp


@pytest.fixture
def app():
    st.cache_data.clear()
    with patch("requests.get", side_effect=fake_get), patch("requests.post", side_effect=fake_post) as post:
        at = AppTest.from_file(str(APP), default_timeout=30).run()
        at.post = post
        yield at


def test_answer_is_streamed_and_citations_become_numbered_sources(app):
    app.chat_input[0].set_value("how many heads?").run()
    assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert ":red-badge[1]" in text and "a.pdf - Page 1" not in text  # tag replaced by footnote
    assert "[note]" in text  # a plain bracketed phrase is not mistaken for a citation
    labels = [e.label for e in app.expander]
    assert "[1] a.pdf · page 1" in labels and "Other retrieved passages (1)" in labels
    assert app.session_state.last_metrics["_question"] == "how many heads?"


def test_changing_a_setting_does_not_ask_the_question_again(app):
    app.chat_input[0].set_value("how many heads?").run()
    asked = app.post.call_count
    app.radio[0].set_value("agentic").run()
    assert app.post.call_count == asked and len(app.chat_message) == 2  # user + assistant, kept


def test_api_down_shows_a_message_not_a_traceback():
    st.cache_data.clear()
    with patch("requests.get", side_effect=requests.ConnectionError("refused")):
        at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception and any("Can't reach the API" in e.value for e in at.error)
