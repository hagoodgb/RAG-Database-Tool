"""API input validation, bounded chat history, and schema-driven status."""

import pytest
from fastapi.testclient import TestClient

from backend.config import settings

AUTH = {"Authorization": "Bearer test-token"}


@pytest.fixture
def client(monkeypatch, db_path):
    from backend import main

    monkeypatch.setattr(settings, "api_token", "test-token")
    # never touch the real Chroma index from these tests
    monkeypatch.setattr(main, "get_index_stats", lambda: {"indexed": False, "count": 0})
    return TestClient(main.app, headers=AUTH)


# --- /api/status ----------------------------------------------------------------

def test_status_lists_whatever_tables_exist(client):
    tables = client.get("/api/status").json()["db_tables"]
    assert tables == {"films": 3, "log": 1, "order items": 2, 'we"ird': 1}


def test_status_reports_missing_database_without_crashing(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "missing.db"))
    body = client.get("/api/status").json()
    assert body["ok"] is True
    assert "not found" in body["db_tables"]["error"].lower()


# --- /api/table ------------------------------------------------------------------

@pytest.mark.parametrize("qs", ["limit=-1", "limit=0", "limit=501", "offset=-1", "limit=abc"])
def test_table_preview_rejects_bad_paging(client, qs):
    # limit=-1 used to mean "unlimited" to SQLite
    assert client.get(f"/api/table/films?{qs}").status_code == 422


def test_table_preview_ok_and_bounded(client):
    r = client.get("/api/table/films?limit=2&offset=1").json()
    assert r["total"] == 3 and len(r["rows"]) == 2 and r["limit"] == 2
    assert client.get("/api/table/films?limit=500").status_code == 200
    assert client.get("/api/table/nope").status_code == 404


def test_table_preview_works_for_awkward_table_names(client):
    assert client.get("/api/table/order items").json()["total"] == 2


# --- /api/sql --------------------------------------------------------------------

def test_sql_length_limit(client):
    assert client.post("/api/sql", json={"sql": "SELECT 1 -- " + "x" * 10_001}).status_code == 422
    assert client.post("/api/sql", json={"sql": "SELECT 1"}).status_code == 200


# --- /api/chat -------------------------------------------------------------------

@pytest.fixture
def seen_by_llm(monkeypatch):
    """Replace the LLM pipeline and record what the endpoint passes to it."""
    from backend import main

    seen = {}

    async def fake_generate(**kwargs):
        seen.update(kwargs)
        yield {"type": "done"}

    monkeypatch.setattr(main, "generate", fake_generate)
    return seen


def test_chat_rejects_oversized_or_invalid_fields(client, seen_by_llm):
    too_long = "x" * (settings.chat_max_query_chars + 1)
    for body in (
        {"query": too_long},
        {"query": "hi", "top_k": 0},
        {"query": "hi", "top_k": 51},
        {"query": "hi", "top_k": -5},
        {"query": "hi", "model": "m" * 201},
        {"query": "hi", "openrouter_key": "k" * 513},
        {"query": "hi", "history": [{"role": "user", "content": "x"}] * 501},
    ):
        assert client.post("/api/chat", json=body).status_code == 422, body
    assert seen_by_llm == {}  # nothing reached the LLM layer


def test_chat_blank_query_is_400(client, seen_by_llm):
    assert client.post("/api/chat", json={"query": "   "}).status_code == 400


def test_chat_accepts_a_query_at_the_limit(client, seen_by_llm):
    r = client.post("/api/chat", json={"query": "x" * settings.chat_max_query_chars, "top_k": 50})
    assert r.status_code == 200
    assert seen_by_llm["top_k"] == 50


def test_chat_history_is_trimmed_and_clipped(client, seen_by_llm, monkeypatch):
    monkeypatch.setattr(settings, "chat_history_messages", 4)
    monkeypatch.setattr(settings, "chat_max_message_chars", 10)
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}:" + "z" * 50}
        for i in range(30)
    ]
    client.post("/api/chat", json={"query": "hi", "history": history})

    sent = seen_by_llm["history"]
    assert [t["content"][:3] for t in sent] == ["26:", "27:", "28:", "29:"]  # newest 4
    assert all(len(t["content"]) == 10 for t in sent)
    assert [t["role"] for t in sent] == ["user", "assistant", "user", "assistant"]


def test_bounded_history_tolerates_junk():
    from backend.main import _bounded_history

    assert _bounded_history(None) == []
    assert _bounded_history([]) == []
    out = _bounded_history(["not a dict", {"role": "user"}, {"role": "user", "content": None}])
    assert out == [{"role": "user", "content": ""}, {"role": "user", "content": "None"}]
