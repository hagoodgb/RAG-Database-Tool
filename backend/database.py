"""
Database module: SQLite connection, schema introspection, and query execution.

The app only ever READS the database, and that is enforced by SQLite itself
rather than by inspecting SQL text:

  * every connection is opened read-only (``mode=ro``) with ``query_only`` on
  * user/LLM-supplied SQL additionally runs under an authorizer that permits
    only SELECT-style operations (no ATTACH, PRAGMA, DML or DDL), a time limit,
    a result-size limit and a cap on the size of any single value
"""

import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.config import settings


def quote_ident(name: str) -> str:
    """Quote a table/column name for safe use in SQL (doubles any embedded ")."""
    return '"' + str(name).replace('"', '""') + '"'


_PLAIN_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# How a model will really use a name: as a table, a column, qualified, aliased, in a
# join, filter, grouping and ordering. Creating a table with the name is not enough:
# SQLite accepts a few words (CAST, CURRENT_DATE, RAISE) in CREATE TABLE that then
# fail inside a SELECT.
_NAME_PROBES = (
    "CREATE TABLE {n} ({n} INTEGER, other TEXT)",
    "SELECT {n} FROM {n}",
    "SELECT {n}.{n} FROM {n}",
    "SELECT a.{n}, b.other FROM {n} a JOIN {n} b ON a.{n} = b.{n}",
    "SELECT {n} FROM {n} WHERE {n} IS NOT NULL GROUP BY {n} ORDER BY {n}",
    "SELECT COUNT(DISTINCT {n}) FROM {n}",
)


@lru_cache(maxsize=None)
def sql_name(name: str) -> str:
    """
    How a table/column name must be written in SQL: bare when SQLite accepts it
    that way everywhere, double-quoted otherwise (spaces, punctuation, a leading
    digit, or a reserved word such as "select" or "order"). SQLite itself decides
    what is reserved, by trying the name in a scratch in-memory database. Only names
    that already look like plain words are ever tried, so odd names are never executed.
    """
    name = str(name)
    if _PLAIN_IDENT.fullmatch(name):
        scratch = sqlite3.connect(":memory:")
        try:
            for probe in _NAME_PROBES:
                scratch.execute(probe.format(n=name)).fetchall()
            return name
        except sqlite3.Error:
            pass
        finally:
            scratch.close()
    return quote_ident(name)


def get_connection() -> sqlite3.Connection:
    """Open a read-only connection. Raises FileNotFoundError if the DB is missing."""
    path = Path(settings.db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Database not found at {path}. Run `python data/seed.py` to create the "
            "sample database, or set DB_PATH to your own SQLite file."
        )
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


# Only these operations are allowed for user/LLM-supplied SQL.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}

_MAX_VALUE_BYTES = 1_000_000  # largest single string/blob a query may produce


def _authorizer(action, *_details):  # SQLite passes 5 arguments; only the action matters
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def get_guarded_connection() -> sqlite3.Connection:
    """
    Read-only connection with extra guard rails for untrusted SQL: an authorizer
    that only permits SELECT, a wall-clock timeout, and a cap on value size.
    """
    conn = get_connection()
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_VALUE_BYTES)
    conn.set_authorizer(_authorizer)

    deadline = time.monotonic() + settings.sql_timeout_seconds
    # Called every 10k SQLite VM steps; a non-zero return aborts the query.
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    return conn


# Schema introspection
def _table_names(cur: sqlite3.Cursor) -> list[str]:
    cur.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
        "ORDER BY name"
    )
    return [row[0] for row in cur.fetchall()]


def get_schema() -> dict[str, list[dict]]:
    """Return {table_name: [{name, type, pk, notnull}, ...]} for all tables."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        schema: dict[str, list[dict]] = {}
        for table in _table_names(cur):
            cur.execute(f"PRAGMA table_info({quote_ident(table)})")
            schema[table] = [
                {
                    "name": row["name"],
                    "type": row["type"],
                    "pk": bool(row["pk"]),
                    "notnull": bool(row["notnull"]),
                }
                for row in cur.fetchall()
            ]
        return schema
    finally:
        conn.close()


_TEXT_TYPE = ("TEXT", "CHAR", "CLOB")
_value_hint_cache: dict = {}


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def get_value_hints() -> dict[str, dict[str, list[str]]]:
    """
    {table: {column: [distinct values]}} for low-cardinality text columns, e.g.
    result -> ['Nominee', 'Winner']. Showing these to the LLM stops it guessing
    spellings ('Won', 'winner') that silently match nothing. Skips keys, foreign
    keys, long values, all-unique columns and very large tables; cached until the
    database file changes.
    """
    max_distinct = settings.schema_value_hints_max_distinct
    if max_distinct <= 0:
        return {}

    path = Path(settings.db_path)
    stamp = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    if _value_hint_cache.get("stamp") == stamp:
        return _value_hint_cache["hints"]

    schema = get_schema()
    fks = get_foreign_keys()
    hints: dict[str, dict[str, list[str]]] = {}
    conn = get_connection()
    try:
        for table, cols in schema.items():
            total = conn.execute(f"SELECT COUNT(*) FROM {quote_ident(table)}").fetchone()[0]
            if total == 0 or total > settings.schema_value_hints_max_table_rows:
                continue
            fk_cols = {c for fk in fks.get(table, []) for c in fk["columns"]}
            for c in cols:
                if c["pk"] or c["name"] in fk_cols:
                    continue
                if not any(t in (c["type"] or "").upper() for t in _TEXT_TYPE):
                    continue
                rows = conn.execute(
                    f"SELECT DISTINCT {quote_ident(c['name'])} FROM {quote_ident(table)} "
                    f"WHERE {quote_ident(c['name'])} IS NOT NULL LIMIT ?",
                    (max_distinct + 1,),
                ).fetchall()
                values = sorted(str(r[0]) for r in rows)
                # categorical = few values, repeated across rows, all short
                if (
                    0 < len(values) <= max_distinct
                    and len(values) < total
                    and all(len(v) <= 40 for v in values)
                ):
                    hints.setdefault(table, {})[c["name"]] = values
    finally:
        conn.close()

    _value_hint_cache.update(stamp=stamp, hints=hints)
    return hints


# Return human-readable summary of all tables, including foreign keys so the
# LLM can see how tables join without guessing from column names. With
# with_values=True, low-cardinality text columns also list their possible values.
def get_schema_ddl(with_values: bool = False) -> str:
    schema = get_schema()
    fks = get_foreign_keys()
    hints = get_value_hints() if with_values else {}
    lines: list[str] = []
    for table, cols in schema.items():
        col_defs = []
        for c in cols:
            flags = []
            if c["pk"]:
                flags.append("PK")
            if c["notnull"]:
                flags.append("NOT NULL")
            suffix = f" ({', '.join(flags)})" if flags else ""
            values = hints.get(table, {}).get(c["name"])
            shown = (
                f" [values: {', '.join(_sql_literal(v) for v in values)}]"
                if values
                else ""
            )
            col_defs.append(f"  {sql_name(c['name'])} {c['type']}{shown}{suffix}")
        for fk in fks.get(table, []):
            col_defs.append(
                f"  FOREIGN KEY ({', '.join(sql_name(c) for c in fk['columns'])}) "
                f"REFERENCES {sql_name(fk['to_table'])}"
                f"({', '.join(sql_name(c) for c in fk['to_columns'])})"
            )
        lines.append(f"TABLE {sql_name(table)} (\n" + ",\n".join(col_defs) + "\n)")
    return "\n\n".join(lines)


def _primary_key_columns(cur: sqlite3.Cursor, table: str) -> list[str]:
    cur.execute(f"PRAGMA table_info({quote_ident(table)})")
    keyed = [(row["pk"], row["name"]) for row in cur.fetchall() if row["pk"]]
    return [name for _, name in sorted(keyed)]


# Foreign keys per table:
#   {table: [{"columns": [...], "to_table": str, "to_columns": [...]}, ...]}
# Composite keys come back as one entry with several columns. A reference that
# names only the parent table ("REFERENCES parent") points at the parent's
# primary key, which is resolved here.
def get_foreign_keys() -> dict[str, list[dict]]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        fks: dict[str, list[dict]] = {}
        for table in _table_names(cur):
            cur.execute(f"PRAGMA foreign_key_list({quote_ident(table)})")
            grouped: dict[int, list[sqlite3.Row]] = {}
            for row in cur.fetchall():
                grouped.setdefault(row["id"], []).append(row)

            entries = []
            for parts in grouped.values():
                parts.sort(key=lambda r: r["seq"])
                to_table = parts[0]["table"]
                to_cols = [r["to"] for r in parts]
                if any(c is None for c in to_cols):
                    to_cols = _primary_key_columns(cur, to_table) or ["rowid"]
                entries.append(
                    {
                        "columns": [r["from"] for r in parts],
                        "to_table": to_table,
                        "to_columns": to_cols,
                    }
                )
            if entries:
                fks[table] = entries
        return fks
    finally:
        conn.close()


# Data fetching for RAG chunking
def get_row_count(table: str) -> int:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT COUNT(*) FROM {quote_ident(table)}")
        return cur.fetchone()[0]
    finally:
        conn.close()


# Fetch rows from table as plain dicts
def fetch_rows(table: str, limit: int = 100, offset: int = 0) -> list[dict]:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT * FROM {quote_ident(table)} LIMIT ? OFFSET ?", (limit, offset)
        )
        return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()


# Statements we refuse up front, purely to give a friendlier message than
# SQLite's "not authorized". The real enforcement is the read-only connection
# and authorizer above, so this list is NOT a security boundary.
_FRIENDLY_REJECT = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "replace",
    "truncate",
    "attach",
    "detach",
    "pragma",
    "vacuum",
    "reindex",
}


# Query Execution (SQL panel, text-to-SQL, grounding) -> strictly read-only.
# Returns {"columns", "rows", "row_count", "truncated"} or {"error": "..."}.
def execute_query(sql: str) -> dict[str, Any]:
    first_word = sql.strip().split()[0].lower() if sql.strip() else ""
    if first_word in _FRIENDLY_REJECT:
        return {
            "error": f"'{first_word.upper()}' statements are not permitted. "
            "This interface is read-only."
        }

    max_rows = settings.sql_max_rows
    conn = None
    try:
        conn = get_guarded_connection()
        cur = conn.cursor()
        cur.execute(sql)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [list(row) for row in fetched[:max_rows]]
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
    except FileNotFoundError as e:
        return {"error": str(e)}
    except sqlite3.Error as e:
        msg = str(e)
        if "not authorized" in msg or "readonly" in msg:
            msg = "Only read-only SELECT queries are permitted."
        elif "interrupted" in msg:
            msg = f"Query exceeded the {settings.sql_timeout_seconds:g}s time limit."
        return {"error": msg}
    finally:
        if conn is not None:
            conn.close()
