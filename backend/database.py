"""
Database module: SQLite connection, schema introspection, and query execution.
"""

import sqlite3
from typing import Any

from backend.config import settings


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    return conn


# Schema introspection
def get_schema() -> dict[str, list[dict]]:
    """Return {table_name: [{name, type, pk, notnull}, ...]} for all tables."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cur.fetchall()]

    schema: dict[str, list[dict]] = {}
    for table in tables:
        cur.execute(f"PRAGMA table_info({table})")
        schema[table] = [
            {
                "name": row["name"],
                "type": row["type"],
                "pk": bool(row["pk"]),
                "notnull": bool(row["notnull"]),
            }
            for row in cur.fetchall()
        ]

    conn.close()
    return schema


# Return human-readable summary of all tables
def get_schema_ddl() -> str:
    schema = get_schema()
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
            col_defs.append(f"  {c['name']} {c['type']}{suffix}")
        lines.append(f"TABLE {table} (\n" + ",\n".join(col_defs) + "\n)")
    return "\n\n".join(lines)


# Return foreign key relationships for all tables
def get_foreign_keys() -> dict[str, list[dict]]:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cur.fetchall()]

    fks: dict[str, list[dict]] = {}
    for table in tables:
        cur.execute(f"PRAGMA foreign_key_list({table})")
        rows = cur.fetchall()
        if rows:
            fks[table] = [
                {"from": row["from"], "to_table": row["table"], "to_col": row["to"]}
                for row in rows
            ]

    conn.close()
    return fks


# Data fetching for RAG chunking
def get_row_count(table: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(f"SELECT COUNT(*) FROM {table}")
    count = cur.fetchone()[0]
    conn.close()
    return count


# Fetch rows from table as plain dicts
def fetch_rows(table: str, limit: int = 100, offset: int = 0) -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(f"SELECT * FROM {table} LIMIT ? OFFSET ?", (limit, offset))
    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return rows


# Query Execution (SQL panel in DB Browser -> Execute SQL query and return columns + rows, while rejecting any queries that would mutate data (strictly read-only)
def execute_query(sql: str) -> dict[str, Any]:
    forbidden = {
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "create",
        "replace",
        "truncate",
    }

    first_word = sql.strip().split()[0].lower() if sql.strip() else ""
    if first_word in forbidden:
        return {
            "error": f"'{first_word.upper()}' statements are not permitted in the query panel. "
            "This interface is read-only."
        }

    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(sql)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        rows = [list(row) for row in cur.fetchall()]
        conn.close()
        return {"columns": columns, "rows": rows, "row_count": len(rows)}
    except sqlite3.Error as e:
        return {"error": str(e)}
