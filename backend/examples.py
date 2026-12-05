"""
Example questions generated from the live schema.

The welcome screen needs a few "try asking" suggestions, but a schema-agnostic app
can't hardcode any. These are built from the tables, columns and foreign keys that
actually exist, using wording that reads correctly for any table name. Every
suggestion is answerable by construction (it refers to real, non-empty tables).
"""

import re

from backend.database import (
    execute_query,
    get_foreign_keys,
    get_row_count,
    get_schema,
    quote_ident,
)

MAX_EXAMPLES = 5
_NUMERIC_TYPE = re.compile(r"INT|REAL|FLOA|DOUB|NUM|DEC", re.I)
_TEXT_TYPE = re.compile(r"CHAR|CLOB|TEXT", re.I)
_SIMPLE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_DISTINCT_PROBES = 8  # bounds the extra queries run to find categorical columns


def _label(name: str) -> str:
    return name.replace("_", " ")


def _sql_name(name: str) -> str:
    return name if _SIMPLE_IDENT.fullmatch(name) else quote_ident(name)


def generate_examples(limit: int = MAX_EXAMPLES) -> dict:
    """
    Returns {"examples": [question, ...], "sql_example": "SELECT ..."}.
    Both are empty/neutral when the database has no populated tables.
    """
    schema = get_schema()
    counts = {t: get_row_count(t) for t in schema}
    populated = sorted((t for t in schema if counts[t] > 0), key=lambda t: -counts[t])
    if not populated:
        return {"examples": [], "sql_example": "SELECT 1;"}

    fks = get_foreign_keys()
    fk_cols = {t: {c for fk in fks.get(t, []) for c in fk["columns"]} for t in schema}

    def plain_columns(table):
        """Columns that are neither keys nor foreign keys."""
        return [
            c
            for c in schema[table]
            if not c["pk"]
            and c["name"] not in fk_cols[table]
            and not c["name"].lower().endswith("id")
        ]

    relationships, numeric, categorical = [], [], []

    # 1. Relationships: parent <- child through a declared foreign key
    for child in populated:
        for fk in fks.get(child, []):
            parent = fk["to_table"]
            if parent != child and counts.get(parent, 0) > 0:
                relationships.append(
                    f"Which entries in the {_label(parent)} table have the most "
                    f"related rows in the {_label(child)} table?"
                )

    # 2. Numeric extremes
    for table in populated:
        col = next(
            (c for c in plain_columns(table) if _NUMERIC_TYPE.search(c["type"] or "")),
            None,
        )
        if col:
            numeric.append(
                f"What is the highest {_label(col['name'])} in the {_label(table)} "
                f"table, and which row has it?"
            )

    # 3. Categorical text columns (few distinct values, repeated across rows)
    probes = 0
    for table in populated:
        for col in plain_columns(table):
            if probes >= _MAX_DISTINCT_PROBES:
                break
            if not _TEXT_TYPE.search(col["type"] or ""):
                continue
            probes += 1
            r = execute_query(
                f"SELECT COUNT(DISTINCT {quote_ident(col['name'])}) "
                f"FROM {quote_ident(table)}"
            )
            n = r["rows"][0][0] if r.get("rows") else 0
            if 2 <= n <= 25 and n < counts[table]:  # some repetition, i.e. categorical
                categorical.append(
                    f"What are the different {_label(col['name'])} values in the "
                    f"{_label(table)} table, and how many rows have each?"
                )
                break  # one per table

    examples: list[str] = []
    for group, take in ((relationships, 2), (numeric, 1), (categorical, 1)):
        examples.extend(q for q in group[:take] if q not in examples)

    # 4. Fill the rest with browse/count questions over the biggest tables
    examples.append(f"Show me the first 10 rows of the {_label(populated[0])} table.")
    for table in populated:
        if len(examples) >= limit:
            break
        examples.append(f"How many rows are in the {_label(table)} table?")

    return {
        "examples": examples[:limit],
        "sql_example": f"SELECT * FROM {_sql_name(populated[0])} LIMIT 10;",
    }
