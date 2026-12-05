"""Example values for low-cardinality text columns in the Text-to-SQL schema."""

import asyncio
import sqlite3

import pytest

from backend.config import settings
from backend.database import get_schema_ddl, get_value_hints


@pytest.fixture
def hint_db(tmp_path, monkeypatch):
    path = tmp_path / "hints.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE parents (code TEXT PRIMARY KEY, label TEXT);
        INSERT INTO parents VALUES ('a','Alpha'),('b','Beta');
        CREATE TABLE results (
            id INTEGER PRIMARY KEY, outcome TEXT, title TEXT, category TEXT, notes TEXT,
            score INTEGER, parent TEXT REFERENCES parents(code), tag TEXT
        );
        """
    )
    rows = []
    for i in range(20):
        rows.append((
            i,
            "Winner" if i % 3 else "Nominee",       # 2 values, repeated   -> hint
            f"Title number {i}",                    # all unique           -> no hint
            "Palme d'Or" if i % 2 else "Grand Prix", # apostrophe           -> hint, escaped
            "x" * 60 if i % 2 else "short",         # long value           -> no hint
            i % 3,                                  # numeric              -> no hint
            "a" if i % 2 else "b",                  # foreign key          -> no hint
            None if i % 4 else "t",                 # NULLs ignored        -> hint ['t'] ... see test
        ))
    conn.executemany("INSERT INTO results VALUES (?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "db_path", str(path))
    return path


def test_only_categorical_text_columns_get_hints(hint_db):
    hints = get_value_hints()["results"]
    assert hints["outcome"] == ["Nominee", "Winner"]
    assert hints["category"] == ["Grand Prix", "Palme d'Or"]
    for excluded in ("id", "title", "notes", "score", "parent"):
        assert excluded not in hints, excluded
    assert "parents" not in get_value_hints()  # its text columns are a key and all-unique


def test_hints_appear_in_the_text_to_sql_schema_with_escaping(hint_db):
    ddl = get_schema_ddl(with_values=True)
    assert "outcome TEXT [values: 'Nominee', 'Winner']" in ddl
    assert "category TEXT [values: 'Grand Prix', 'Palme d''Or']" in ddl  # SQL-escaped apostrophe
    assert "title TEXT\n" in ddl or "title TEXT," in ddl  # untouched


def test_answer_prompt_schema_has_no_hints(hint_db):
    assert "[values:" not in get_schema_ddl()
    assert "[values:" not in get_schema_ddl(with_values=False)


def test_limits_and_switch(hint_db, monkeypatch):
    monkeypatch.setattr(settings, "schema_value_hints_max_distinct", 1)
    assert "outcome" not in get_value_hints().get("results", {})  # 2 values > limit of 1
    monkeypatch.setattr(settings, "schema_value_hints_max_distinct", 0)
    assert get_value_hints() == {}
    assert "[values:" not in get_schema_ddl(with_values=True)


def test_big_tables_are_skipped(hint_db, monkeypatch):
    monkeypatch.setattr(settings, "schema_value_hints_max_table_rows", 5)
    assert get_value_hints() == {}


def test_cache_refreshes_when_the_database_changes(hint_db):
    assert get_value_hints()["results"]["outcome"] == ["Nominee", "Winner"]
    conn = sqlite3.connect(hint_db)
    conn.execute("UPDATE results SET outcome = 'Disqualified' WHERE id = 1")
    conn.commit()
    conn.close()
    assert "Disqualified" in get_value_hints()["results"]["outcome"]


def test_text_to_sql_prompt_includes_the_hints(hint_db, monkeypatch):
    from fakes import FakeLLM
    from backend import ai_connector as ac

    llm = FakeLLM(monkeypatch, "NONE")
    asyncio.run(ac._run_text_to_sql("who won?", "http://llm", "m", {}))
    prompt = llm.requests[0]["messages"][0]["content"]
    assert "outcome TEXT [values: 'Nominee', 'Winner']" in prompt
    assert "use exactly those spellings" in prompt
