"""
MCP server: exposes the database to any MCP client (Claude Desktop, Claude Code, ...)
as three read-only tools. An optional second entry point; the web app does not use it.

    python -m backend.mcp_server                 # start the server (stdio)
    python -m backend.mcp_server --build-index   # build the search index, then exit

Tools:
  get_schema       the tables, columns, keys and example values
  run_select       run one read-only SELECT query
  semantic_search  find rows/passages by meaning (needs the search index)

Unlike the web app, this server never calls an LLM and never needs an API key: the
MCP client's own model reads the schema, writes the SQL and composes the answer. That
is the difference between the two entry points. The web app does the Text-to-SQL and
answering itself; here the client does, and this server only supplies safe access.

Safety:
  * Same read-only guard as the web app's SQL tab (read-only connection, authorizer,
    time and row limits). A client cannot change the database through this server.
  * stdio only: the client starts this process on your machine and talks to it over
    pipes. There is no network listener, so there is nothing to authenticate and API_TOKEN
    does not apply.
  * stdout belongs to the protocol. Anything else that prints (the app's own log lines,
    libraries) is sent to stderr so it can never corrupt the message stream.

It reads the same settings as the web app (.env, DB_PATH, CHROMA_PATH, SQL_* limits).
Relative paths are taken relative to the project folder, not to wherever the client
happened to launch the process.
"""

# NOTE: do not add `from __future__ import annotations` here. FastMCP builds each tool's
# input schema from the real (non-string) type annotations of the functions below.

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Optional

# Allow `python backend/mcp_server.py` as well as `python -m backend.mcp_server`
# (client configs often have no working-directory setting).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
except ImportError as _e:  # pragma: no cover - exercised only without the package
    raise SystemExit(
        "The MCP server needs the 'mcp' package: pip install -r requirements-mcp.txt"
    ) from _e

from backend import rag
from backend.config import settings
from backend.database import execute_query, get_row_count, get_schema, get_schema_ddl

MAX_TOP_K = 20
DEFAULT_ROWS = 100

_READ_ONLY = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)

mcp = FastMCP(
    "rag-database",
    instructions=(
        "Read-only access to a SQLite database. Call get_schema first to see the tables, "
        "columns, foreign keys and example values; write one SELECT for run_select using "
        "exactly those names. Use semantic_search for fuzzy or descriptive questions "
        "('records that mention delays') and run_select for exact facts, counts and joins. "
        "Never guess values: if the data does not contain the answer, say so."
    ),
)


def _json_safe(value: Any) -> Any:
    """SQLite BLOBs are bytes, which JSON cannot carry; describe them instead."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(value))} bytes of binary data>"
    return value


# ---------------------------------------------------------------------------- tools

@mcp.tool(name="get_schema", annotations=_READ_ONLY)
def describe_schema() -> dict[str, Any]:
    """
    Describe the database: every table with its row count, plus a schema listing with
    column types, primary keys, foreign-key relationships and example values for
    low-cardinality text columns (written as [values: 'a', 'b']). Call this before
    writing a query. A name shown in double quotes (it contains a space or is a
    reserved word) must keep its double quotes in SQL.
    """
    try:
        tables = [{"name": t, "rows": get_row_count(t)} for t in get_schema()]
        ddl = get_schema_ddl(with_values=True)
    except FileNotFoundError as e:
        raise ValueError(str(e)) from None
    return {"database": Path(settings.db_path).name, "tables": tables, "schema": ddl}


@mcp.tool(annotations=_READ_ONLY)
def run_select(sql: str, max_rows: int = DEFAULT_ROWS) -> dict[str, Any]:
    """
    Run ONE read-only SQL SELECT (or WITH ... SELECT) query and return its rows.

    Anything that would change the database is rejected. Queries are time-limited,
    and results are cut at max_rows (default 100); `truncated` says whether rows were
    dropped, so use ORDER BY / LIMIT / aggregates rather than pulling whole tables.
    Quote identifiers that contain spaces or reserved words with double quotes.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("sql must be a non-empty SELECT statement.")
    limit = max(1, min(int(max_rows), settings.sql_max_rows))
    result = execute_query(sql)
    if "error" in result:
        raise ValueError(result["error"])
    rows = result["rows"][:limit]
    return {
        "columns": result["columns"],
        "rows": [[_json_safe(v) for v in row] for row in rows],
        "row_count": len(rows),
        "truncated": result["truncated"] or len(rows) < len(result["rows"]),
    }


@mcp.tool(annotations=_READ_ONLY)
def semantic_search(query: str, top_k: int = 5) -> dict[str, Any]:
    """
    Find the rows and table summaries most similar in MEANING to the query, using the
    vector index. Good for descriptive or fuzzy questions; for exact facts, counts and
    joins use run_select instead. Lower `distance` means a closer match. The index must
    have been built first (web app: Build Index, or `python -m backend.mcp_server --build-index`).
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("query must not be empty.")
    if len(query) > settings.chat_max_query_chars:
        raise ValueError(f"query is too long (max {settings.chat_max_query_chars} characters).")
    k = max(1, min(int(top_k), MAX_TOP_K))
    try:
        chunks = rag.retrieve(query, top_k=k)
    except RuntimeError:
        raise ValueError(
            "The search index has not been built yet. Build it from the web app "
            "(Build Index) or run: python -m backend.mcp_server --build-index"
        ) from None
    return {
        "results": [
            {"text": c["text"], "distance": c["distance"], "source": c["metadata"]}
            for c in chunks
        ]
    }


# ---------------------------------------------------------------------------- startup

def _absolute(path: str) -> str:
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else _PROJECT_ROOT / p)


def _prepare_settings() -> None:
    """Resolve DB_PATH / CHROMA_PATH against the project folder, not the client's cwd."""
    settings.db_path = _absolute(settings.db_path)
    settings.chroma_path = _absolute(settings.chroma_path)


def _claim_stdout():
    """
    Give the protocol its own copy of the real stdout and point everything else at
    stderr, so a stray print() (ours or a library's) cannot corrupt the stream.
    Returns the file the MCP transport must write to.
    """
    sys.stdout.flush()
    protocol_out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)  # fd 1 -> stderr: covers print(), C libraries and child processes
    return protocol_out


async def _serve(protocol_out) -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    server = mcp._mcp_server  # the low-level server behind FastMCP
    async with stdio_server(stdout=anyio.wrap_file(protocol_out)) as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only MCP server for the RAG Database tool.")
    ap.add_argument("--build-index", action="store_true",
                    help="build the semantic-search index for the configured database, then exit")
    args = ap.parse_args(argv)

    _prepare_settings()
    if not Path(settings.db_path).exists():
        print(f"Database not found: {settings.db_path}\nSet DB_PATH (in .env or the "
              "environment) to your SQLite file.", file=sys.stderr)
        return 1

    if args.build_index:
        summary = rag.build_index(progress_callback=lambda m: print(m, file=sys.stderr))
        print(f"Index built: {summary}", file=sys.stderr)
        return 0

    protocol_out = _claim_stdout()
    print(f"[MCP] rag-database serving {Path(settings.db_path).name} over stdio", file=sys.stderr)
    try:
        asyncio.run(_serve(protocol_out))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
