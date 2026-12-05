"""
Schema-agnostic guarantees.

The app is meant to work on any SQLite database, so these tests run the whole
non-LLM pipeline against a deliberately different database (an HR-style schema with
cryptic column names, an implicit-parent reference, a composite key, a
self-reference and a table with no keys at all), and fail if sample-dataset
vocabulary ever creeps back into the application code.
"""

import importlib.util
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import rag
from backend.ai_connector import (
    SYSTEM_PROMPT_TEMPLATE,
    TEXT_TO_SQL_PROMPT,
    _get_sql_grounding,
    _select_grounding_tables,
)
from backend.config import settings
from backend.database import execute_query, get_foreign_keys, get_schema_ddl
from backend.examples import generate_examples

ROOT = Path(__file__).resolve().parent.parent

# Single source of truth: the same file users run to create data/hr_test.db
_spec = importlib.util.spec_from_file_location("seed_hr", ROOT / "data" / "seed_hr.py")
seed_hr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed_hr)

HR_TABLES = {"departments", "staff", "projects", "assignments", "audit_log", "ledger_a", "ledger_b"}


@pytest.fixture
def hr_db(tmp_path, monkeypatch):
    path = tmp_path / "hr.db"
    seed_hr.build(str(path))
    monkeypatch.setattr(settings, "db_path", str(path))
    return path


# --- no sample-dataset vocabulary in the app ---------------------------------------

SAMPLE_WORDS = re.compile(
    r"\b(films?|directors?|festivals?|actors?|awards?|palme|cannes|venice|kurosawa|bong|bergman)\b",
    re.I,
)


def test_no_sample_dataset_strings_in_application_code():
    """If this fails, something domain-specific crept into code that must stay generic."""
    files = sorted((ROOT / "backend").glob("*.py")) + [
        ROOT / "frontend" / "app.js",
        ROOT / "frontend" / "index.html",
    ]
    offenders = [
        f"{f.relative_to(ROOT)}:{n}: {line.strip()}"
        for f in files
        for n, line in enumerate(f.read_text().splitlines(), 1)
        if SAMPLE_WORDS.search(line)
    ]
    assert not offenders, "sample-dataset words in app code:\n" + "\n".join(offenders)


def test_prompt_templates_are_generic():
    assert not SAMPLE_WORDS.search(TEXT_TO_SQL_PROMPT)
    assert not SAMPLE_WORDS.search(SYSTEM_PROMPT_TEMPLATE)


# --- foreign keys reach the LLM -------------------------------------------------------

def test_schema_text_includes_foreign_keys(hr_db):
    ddl = get_schema_ddl()
    assert "FOREIGN KEY (dept) REFERENCES departments(dept_code)" in ddl  # implicit PK resolved
    assert "FOREIGN KEY (boss) REFERENCES staff(sid)" in ddl  # self-reference
    assert "FOREIGN KEY (ax, ay) REFERENCES ledger_a(x, y)" in ddl  # composite
    assert "FOREIGN KEY (sid) REFERENCES staff(sid)" in ddl
    assert "FOREIGN KEY (pid) REFERENCES projects(pid)" in ddl
    assert "audit_log" in ddl  # table with no keys still listed


def test_foreign_key_structure(hr_db):
    fks = get_foreign_keys()
    assert fks["ledger_b"] == [{"columns": ["ax", "ay"], "to_table": "ledger_a", "to_columns": ["x", "y"]}]
    assert {"columns": ["dept"], "to_table": "departments", "to_columns": ["dept_code"]} in fks["staff"]
    assert "audit_log" not in fks and "departments" not in fks


def test_foreign_keys_appear_in_the_text_to_sql_prompt(hr_db):
    prompt = TEXT_TO_SQL_PROMPT.format(schema=get_schema_ddl(), question="who works where?")
    assert "REFERENCES departments(dept_code)" in prompt
    assert "FOREIGN KEY" in prompt.split("DATABASE SCHEMA:")[1].split("RULES:")[0]


def test_declared_joins_actually_run(hr_db):
    r = execute_query(
        "SELECT d.label, COUNT(*) FROM staff s JOIN departments d ON s.dept = d.dept_code "
        "GROUP BY d.label ORDER BY d.label"
    )
    assert r["rows"] == [["Engineering", 3], ["Operations", 2], ["People", 1]]


# --- generated examples -----------------------------------------------------------------

def test_examples_come_from_this_schema_only(hr_db):
    out = generate_examples()
    qs = out["examples"]
    assert 1 <= len(qs) <= 5 and len(set(qs)) == len(qs)
    for q in qs:
        assert not SAMPLE_WORDS.search(q), q
        assert any(t.replace("_", " ") in q for t in HR_TABLES), q
    assert any("related rows" in q for q in qs)  # built from a declared foreign key
    assert any("salary" in q for q in qs)  # numeric column found (keys excluded)
    assert any("grade" in q for q in qs)  # categorical column; unique-valued 'nm' is not
    assert not any(" nm " in q for q in qs)


def test_example_sql_runs(hr_db):
    sql = generate_examples()["sql_example"]
    assert sql == "SELECT * FROM staff LIMIT 10;"
    assert execute_query(sql)["row_count"] == 6


def test_example_sql_quotes_awkward_names(tmp_path, monkeypatch):
    path = tmp_path / "odd.db"
    conn = sqlite3.connect(path)
    conn.executescript('CREATE TABLE "order items" (id INTEGER PRIMARY KEY, label TEXT); '
                       "INSERT INTO \"order items\" VALUES (1,'a'),(2,'b');")
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "db_path", str(path))
    out = generate_examples()
    assert out["sql_example"] == 'SELECT * FROM "order items" LIMIT 10;'
    assert execute_query(out["sql_example"])["row_count"] == 2
    assert any("order items" in q for q in out["examples"])


def test_examples_for_empty_databases(tmp_path, monkeypatch):
    path = tmp_path / "empty.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE unused_table (id INTEGER PRIMARY KEY)")  # table, but no rows
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "db_path", str(path))
    assert generate_examples() == {"examples": [], "sql_example": "SELECT 1;"}


# --- grounding -----------------------------------------------------------------------------

def test_grounding_works_on_the_other_schema(hr_db):
    def tables(q):
        return [t for t, _ in _select_grounding_tables(q)]

    assert tables("show me the staff") == ["staff"]
    assert tables("which department has the biggest budget") == ["departments"]  # singular/plural
    assert tables("what is the total hours logged") == ["assignments"]  # column + neutral cue
    assert tables("tell me about hours") == []  # column alone, no cue
    out = _get_sql_grounding("list the projects")
    assert "Atlas" in out and "Rows (3 total):" in out


# --- index + API on the other schema ------------------------------------------------------------

def test_index_builds_over_unfamiliar_schema(hr_db, tmp_path, monkeypatch):
    from fakes import FakeEmbedding

    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag, "_client", None)
    fake = FakeEmbedding()
    monkeypatch.setattr(rag, "_get_embedding_function", lambda: fake)

    summary = rag.build_index(progress_callback=lambda m: None)
    rows = 3 + 6 + 3 + 5 + 2 + 2 + 2
    assert summary["documents_indexed"] == rows + len(HR_TABLES)
    ids = rag._get_collection().get()["ids"]
    assert len(ids) == len(set(ids))  # audit_log has no key; assignments has a composite one
    assert rag.retrieve("Atlas", top_k=1)[0]["id"] == "projects__10"
    assert "assignments__1_10" in ids
    rag._client = None


def test_api_serves_the_other_schema(hr_db, monkeypatch):
    from backend import main

    monkeypatch.setattr(settings, "api_token", "t")
    monkeypatch.setattr(main, "get_index_stats", lambda: {"indexed": False, "count": 0})
    c = TestClient(main.app, headers={"Authorization": "Bearer t"})

    assert set(c.get("/api/status").json()["db_tables"]) == HR_TABLES
    schema = c.get("/api/schema").json()
    assert set(schema["schema"]) == HR_TABLES
    assert "REFERENCES departments(dept_code)" in schema["ddl"]
    assert c.get("/api/table/assignments").json()["total"] == 5
    ex = c.get("/api/examples").json()
    assert ex["examples"] and ex["sql_example"] == "SELECT * FROM staff LIMIT 10;"


def test_examples_endpoint_survives_a_missing_database(tmp_path, monkeypatch):
    from backend import main

    monkeypatch.setattr(settings, "api_token", "t")
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "missing.db"))
    r = TestClient(main.app, headers={"Authorization": "Bearer t"}).get("/api/examples")
    assert r.status_code == 200
    assert r.json() == {"examples": [], "sql_example": "SELECT 1;"}
