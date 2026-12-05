"""Tests for backend/database.py: read-only enforcement and identifier quoting."""

import sqlite3
import time

import pytest

from backend.config import settings
from backend.database import (
    execute_query,
    fetch_rows,
    get_connection,
    get_foreign_keys,
    get_row_count,
    get_schema,
    get_schema_ddl,
    quote_ident,
    sql_name,
)


def _count(path, table="films"):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {quote_ident(table)}").fetchone()[0]
    finally:
        conn.close()


# --- read-only enforcement ---------------------------------------------------

# Each of these either worked or was possible before the fix (the first, the
# second and the fourth were confirmed against the old first-word check).
BYPASS_ATTEMPTS = [
    "WITH x AS (SELECT 1) DELETE FROM films",
    "WITH x AS (SELECT 1) INSERT INTO films VALUES (99, 'evil', 2000)",
    "WITH x AS (SELECT 1) UPDATE films SET title = 'pwned'",
    "/* sneaky */ DELETE FROM films",
    "(DELETE FROM films)",
    "INSERT INTO films VALUES (99, 'evil', 2000)",
    "UPDATE films SET title = 'pwned'",
    "DELETE FROM films",
    "DROP TABLE films",
    "CREATE TABLE evil (x)",
    "ALTER TABLE films ADD COLUMN evil TEXT",
    "PRAGMA writable_schema = ON",
    "PRAGMA query_only = OFF",
    "SELECT 1; DELETE FROM films",
    "SELECT 1; DROP TABLE films",
    "VACUUM",
]


@pytest.mark.parametrize("sql", BYPASS_ATTEMPTS)
def test_mutating_sql_is_rejected_and_data_unchanged(db_path, sql):
    before = _count(db_path)
    result = execute_query(sql)
    assert "error" in result, f"expected rejection for: {sql}"
    assert _count(db_path) == before
    assert sqlite3.connect(db_path).execute("SELECT title FROM films WHERE id=1").fetchone()[0] == "Rashomon"


def test_attach_cannot_create_files(db_path, tmp_path):
    evil = tmp_path / "evil.db"
    for sql in (
        f"ATTACH DATABASE '{evil}' AS e",
        f"WITH x AS (SELECT 1) SELECT * FROM x; ATTACH DATABASE '{evil}' AS e",
        f"VACUUM INTO '{evil}'",
    ):
        assert "error" in execute_query(sql)
    assert not evil.exists()


def test_connections_are_read_only_at_the_database_level(db_path):
    # Even code paths that bypass execute_query() cannot write.
    conn = get_connection()
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM films")
    conn.close()
    assert _count(db_path) == 3


def test_friendly_error_message_for_obvious_writes(db_path):
    assert "read-only" in execute_query("DELETE FROM films")["error"].lower()
    # ...and for sneaky ones the message is still clear, not a raw SQLite code
    assert "read-only" in execute_query("WITH x AS (SELECT 1) DELETE FROM films")["error"].lower()


# --- normal queries still work -----------------------------------------------

def test_select_works(db_path):
    r = execute_query("SELECT title FROM films ORDER BY year")
    assert r["columns"] == ["title"]
    assert r["rows"] == [["Rashomon"], ["Persona"], ["Parasite"]]
    assert r["row_count"] == 3
    assert r["truncated"] is False


def test_with_clause_select_and_joins_work(db_path):
    r = execute_query("WITH old AS (SELECT * FROM films WHERE year < 1960) SELECT title FROM old")
    assert r["rows"] == [["Rashomon"]]


def test_empty_sql_does_not_crash(db_path):
    # /api/sql rejects empty input with a 400 before it gets here
    for sql in ("", "   "):
        assert execute_query(sql)["rows"] == []


def test_syntax_error_returns_error(db_path):
    assert "error" in execute_query("SELEC nope")


# --- resource limits ---------------------------------------------------------

def test_row_cap_and_truncated_flag(db_path, monkeypatch):
    monkeypatch.setattr(settings, "sql_max_rows", 2)
    r = execute_query("SELECT * FROM films")
    assert r["row_count"] == 2 and len(r["rows"]) == 2
    assert r["truncated"] is True


def test_row_cap_not_flagged_when_exactly_at_limit(db_path, monkeypatch):
    monkeypatch.setattr(settings, "sql_max_rows", 3)
    r = execute_query("SELECT * FROM films")
    assert r["row_count"] == 3 and r["truncated"] is False


def test_runaway_query_is_stopped_by_timeout(db_path, monkeypatch):
    monkeypatch.setattr(settings, "sql_timeout_seconds", 0.5)
    start = time.monotonic()
    r = execute_query(
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
        "SELECT COUNT(*) FROM n"
    )
    assert time.monotonic() - start < 5
    assert "time limit" in r["error"]


def test_huge_value_is_refused(db_path):
    r = execute_query("SELECT randomblob(900000000)")
    assert "error" in r


# --- missing database --------------------------------------------------------

def test_missing_database_is_an_error_and_is_not_created(tmp_path, monkeypatch):
    missing = tmp_path / "nope.db"
    monkeypatch.setattr(settings, "db_path", str(missing))
    assert "not found" in execute_query("SELECT 1")["error"].lower()
    with pytest.raises(FileNotFoundError):
        get_schema()
    assert not missing.exists()  # the old code silently created an empty DB


# --- identifier quoting / schema ---------------------------------------------

def test_quote_ident():
    assert quote_ident("films") == '"films"'
    assert quote_ident("order items") == '"order items"'
    assert quote_ident('we"ird') == '"we""ird"'
    assert quote_ident('x"; DROP TABLE films; --') == '"x""; DROP TABLE films; --"'


def test_schema_includes_awkward_names_and_hides_internal_tables(db_path):
    schema = get_schema()
    assert {"films", "order items", 'we"ird', "log"} <= set(schema)
    assert not any(t.startswith("sqlite_") for t in schema)  # sqlite_sequence
    assert [c["name"] for c in schema["order items"]] == ["id", "select"]


def test_row_helpers_handle_awkward_names(db_path):
    assert get_row_count("order items") == 2
    assert get_row_count('we"ird') == 1
    assert [r["select"] for r in fetch_rows("order items", limit=10)] == ["a", "b"]


def test_row_helpers_do_not_allow_injection_via_table_name(db_path):
    with pytest.raises(sqlite3.Error):
        get_row_count("films; DROP TABLE films")
    assert _count(db_path) == 3


def test_foreign_keys_runs(db_path):
    assert get_foreign_keys() == {}


# --- names as the model sees them -----------------------------------------------------
# The schema text is what the Text-to-SQL model copies names from, so a name that needs
# quotes in SQL must already be quoted there.

@pytest.mark.parametrize("name, shown", [
    ("films", "films"),            # plain words stay bare
    ("Title", "Title"),
    ("dept_code", "dept_code"),
    ("key", "key"),                # keywords SQLite allows as names stay bare...
    ("text", "text"),
    ("select", '"select"'),        # ...reserved ones do not
    ("order", '"order"'),
    ("group", '"group"'),
    ("limit", '"limit"'),
    ("order items", '"order items"'),
    ("a-b", '"a-b"'),
    ("1abc", '"1abc"'),
    ("caf\u00e9", '"caf\u00e9"'),
    ('we"ird', '"we""ird"'),
    ("x; DROP TABLE t", '"x; DROP TABLE t"'),
    ("", '""'),
])
def test_sql_name_quotes_exactly_when_sql_needs_it(name, shown):
    assert sql_name(name) == shown


def test_sql_name_only_tests_plain_looking_names_against_sqlite(monkeypatch):
    """A hostile or odd name is quoted without ever being run as SQL."""
    import backend.database as database

    opened = []
    real_connect = sqlite3.connect
    monkeypatch.setattr(database.sqlite3, "connect",
                        lambda *a, **kw: opened.append(a) or real_connect(*a, **kw))
    sql_name.cache_clear()
    for odd in ["t (a); ATTACH DATABASE 'x.db' AS x; --", "has space", "a-b", "1abc", ""]:
        sql_name(odd)
    assert opened == []  # none of them touched SQLite
    sql_name("plainword")
    assert len(opened) == 1  # a plain word is checked, once
    sql_name("plainword")
    assert len(opened) == 1  # and the answer is cached


def test_schema_text_quotes_awkward_names_and_leaves_plain_ones(db_path):
    ddl = get_schema_ddl()
    assert "TABLE films (" in ddl and "  title TEXT" in ddl            # plain: unchanged
    assert 'TABLE "order items" (' in ddl and '  "select" TEXT' in ddl  # space / reserved word
    assert 'TABLE "we""ird" (' in ddl                                   # embedded quote


def test_names_copied_from_the_schema_text_run_as_sql(db_path):
    """Take each name exactly as the schema text prints it and use it in a query."""
    ddl = get_schema_ddl()
    assert 'TABLE "order items" (' in ddl and '  "select" TEXT' in ddl
    result = execute_query('SELECT "select" FROM "order items" ORDER BY id')
    assert result["rows"] == [["a"], ["b"]]
    for table in get_schema():
        shown = sql_name(table)
        assert "error" not in execute_query(f"SELECT * FROM {shown} LIMIT 1"), table


def test_foreign_key_lines_quote_names_too(tmp_path, monkeypatch):
    path = tmp_path / "fk.db"
    con = sqlite3.connect(path)
    con.executescript(
        '''
        CREATE TABLE "order" (id INTEGER PRIMARY KEY, "group" TEXT);
        CREATE TABLE "line items" (id INTEGER PRIMARY KEY, "order" INTEGER REFERENCES "order"(id));
        '''
    )
    con.commit()
    con.close()
    monkeypatch.setattr(settings, "db_path", str(path))
    ddl = get_schema_ddl()
    assert 'FOREIGN KEY ("order") REFERENCES "order"(id)' in ddl
    assert "error" not in execute_query(
        'SELECT * FROM "line items" li JOIN "order" o ON li."order" = o.id'
    )


# Every SQLite keyword, to prove the "bare or quoted" decision against what SQLite really accepts.
_KEYWORDS = """ABORT ACTION ADD AFTER ALL ALTER ALWAYS ANALYZE AND AS ASC ATTACH AUTOINCREMENT BEFORE BEGIN BETWEEN BY
CASCADE CASE CAST CHECK COLLATE COLUMN COMMIT CONFLICT CONSTRAINT CREATE CROSS CURRENT CURRENT_DATE CURRENT_TIME
CURRENT_TIMESTAMP DATABASE DEFAULT DEFERRABLE DEFERRED DELETE DESC DETACH DISTINCT DO DROP EACH ELSE END ESCAPE EXCEPT
EXCLUDE EXCLUSIVE EXISTS EXPLAIN FAIL FILTER FIRST FOLLOWING FOR FOREIGN FROM FULL GENERATED GLOB GROUP GROUPS HAVING IF
IGNORE IMMEDIATE IN INDEX INDEXED INITIALLY INNER INSERT INSTEAD INTERSECT INTO IS ISNULL JOIN KEY LAST LEFT LIKE LIMIT
MATCH MATERIALIZED NATURAL NO NOT NOTHING NOTNULL NULL NULLS OF OFFSET ON OR ORDER OTHERS OUTER OVER PARTITION PLAN
PRAGMA PRECEDING PRIMARY QUERY RAISE RANGE RECURSIVE REFERENCES REGEXP REINDEX RELEASE RENAME REPLACE RESTRICT RETURNING
RIGHT ROLLBACK ROW ROWS SAVEPOINT SELECT SET TABLE TEMP TEMPORARY THEN TIES TO TRANSACTION TRIGGER UNBOUNDED UNION UNIQUE
UPDATE USING VACUUM VALUES VIEW VIRTUAL WHEN WHERE WINDOW WITH WITHOUT TRUE FALSE ROWID TEXT DATE VALUE NAME YEAR ID COUNT
""".split()


def _used_in_real_queries(word: str) -> bool:
    """An independent check (it also covers a foreign key), not the code under test."""
    con = sqlite3.connect(":memory:")
    try:
        con.execute(f"CREATE TABLE {word} ({word} INTEGER PRIMARY KEY, other TEXT)")
        con.execute(f"INSERT INTO {word} VALUES (1, 'x')")
        con.execute(f"CREATE TABLE child (cid INTEGER, {word} INTEGER REFERENCES {word}({word}))")
        con.execute("INSERT INTO child VALUES (1, 1)")
        for q in (f"SELECT * FROM child c JOIN {word} p ON c.{word} = p.{word}",
                  f"SELECT {word}.{word} FROM {word}", f"SELECT COUNT(DISTINCT {word}) FROM {word} GROUP BY {word}"):
            con.execute(q).fetchall()
        return True
    except sqlite3.Error:
        return False
    finally:
        con.close()


@pytest.mark.parametrize("word", sorted(set(_KEYWORDS)))
def test_bare_names_really_work_and_quoted_names_are_quoted(word):
    shown = sql_name(word)
    if shown == word:  # decided bare: it must work bare in real queries
        assert _used_in_real_queries(word), f"{word} was left unquoted but fails in SQL"
    else:
        assert shown == f'"{word}"'
        con = sqlite3.connect(":memory:")  # and quoted always works
        con.execute(f"CREATE TABLE {shown} ({shown} INTEGER)")
        con.execute(f"SELECT {shown} FROM {shown}").fetchall()


@pytest.mark.parametrize("word", ["CAST", "CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP", "RAISE", "select", "order", "group"])
def test_words_that_pass_create_table_but_fail_in_queries_are_quoted(word):
    assert sql_name(word) == f'"{word}"'
