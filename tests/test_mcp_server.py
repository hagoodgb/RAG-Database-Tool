"""
The optional MCP server: three read-only tools, spoken to through a real MCP client
session (in memory) and, once, through a real subprocess over stdio.
"""

import asyncio
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from backend import mcp_server, rag  # noqa: E402
from backend.config import settings  # noqa: E402
from fakes import FakeEmbedding  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = ROOT / "backend" / "mcp_server.py"


def call(tool, args=None):
    """Call a tool through a real client session; returns the CallToolResult."""
    async def go():
        async with create_connected_server_and_client_session(mcp_server.mcp._mcp_server) as client:
            return await client.call_tool(tool, args or {})
    return asyncio.run(go())


def error_text(result) -> str:
    assert result.isError, "expected the tool to report an error"
    return result.content[0].text


def film_count(path) -> int:
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT COUNT(*) FROM films").fetchone()[0]
    finally:
        con.close()


@pytest.fixture
def indexed(db_path, tmp_path, monkeypatch):
    """The throwaway database, with a search index built using the fake embedder."""
    FakeEmbedding.fail = False
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag, "_client", None)
    fake = FakeEmbedding()
    monkeypatch.setattr(rag, "_get_embedding_function", lambda: fake)
    rag.build_index()
    yield db_path
    rag._client = None


# ------------------------------------------------------------------ the tool list

def test_exactly_three_tools_all_marked_read_only():
    async def go():
        async with create_connected_server_and_client_session(mcp_server.mcp._mcp_server) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(go())
    assert sorted(t.name for t in tools) == ["get_schema", "run_select", "semantic_search"]
    for t in tools:
        assert t.annotations.readOnlyHint is True and t.annotations.destructiveHint is False
        assert t.description


def test_the_tool_inputs_are_described_to_the_client():
    async def go():
        async with create_connected_server_and_client_session(mcp_server.mcp._mcp_server) as client:
            return {t.name: t.inputSchema for t in (await client.list_tools()).tools}

    schemas = asyncio.run(go())
    assert schemas["run_select"]["required"] == ["sql"]
    assert schemas["semantic_search"]["required"] == ["query"]
    assert schemas["get_schema"]["properties"] == {}


# ------------------------------------------------------------------ get_schema

def test_get_schema_lists_tables_with_row_counts_and_a_schema_listing(db_path):
    r = call("get_schema")
    assert not r.isError
    data = r.structuredContent
    assert data["database"] == "test.db"
    counts = {t["name"]: t["rows"] for t in data["tables"]}
    assert counts["films"] == 3 and counts["order items"] == 2
    assert "sqlite_sequence" not in counts  # internal tables stay hidden
    assert "TABLE films (" in data["schema"] and "title TEXT" in data["schema"]


def test_get_schema_reports_a_missing_database(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "nope.db"))
    assert "nope.db" in error_text(call("get_schema"))


# ------------------------------------------------------------------ run_select

def test_run_select_returns_columns_and_rows(db_path):
    r = call("run_select", {"sql": "SELECT title, year FROM films ORDER BY year"})
    assert not r.isError
    assert r.structuredContent == {
        "columns": ["title", "year"],
        "rows": [["Rashomon", 1950], ["Persona", 1966], ["Parasite", 2019]],
        "row_count": 3,
        "truncated": False,
    }


def test_run_select_handles_awkward_identifiers_and_cte(db_path):
    r = call("run_select", {"sql": 'SELECT "select" FROM "order items" ORDER BY id'})
    assert r.structuredContent["rows"] == [["a"], ["b"]]
    r = call("run_select", {"sql": "WITH o AS (SELECT * FROM films WHERE year < 1960) SELECT title FROM o"})
    assert r.structuredContent["rows"] == [["Rashomon"]]


def test_max_rows_truncates_and_says_so(db_path):
    r = call("run_select", {"sql": "SELECT title FROM films ORDER BY id", "max_rows": 2})
    assert r.structuredContent["row_count"] == 2 and r.structuredContent["truncated"] is True
    full = call("run_select", {"sql": "SELECT title FROM films", "max_rows": 3})
    assert full.structuredContent["truncated"] is False


@pytest.mark.parametrize("asked, got", [(0, 1), (-5, 1), (10**9, 3)])
def test_max_rows_is_clamped(db_path, asked, got):
    r = call("run_select", {"sql": "SELECT title FROM films", "max_rows": asked})
    assert r.structuredContent["row_count"] == got


def test_the_server_cap_applies_even_if_the_client_asks_for_more(db_path, monkeypatch):
    monkeypatch.setattr(settings, "sql_max_rows", 2)
    r = call("run_select", {"sql": "SELECT title FROM films", "max_rows": 1000})
    assert r.structuredContent["row_count"] == 2 and r.structuredContent["truncated"] is True


def test_binary_values_are_described_not_crashed_on(db_path):
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE pics (id INTEGER PRIMARY KEY, data BLOB)")
    con.execute("INSERT INTO pics VALUES (1, x'0102030405')")
    con.commit()
    con.close()
    r = call("run_select", {"sql": "SELECT id, data FROM pics"})
    assert not r.isError and r.structuredContent["rows"] == [[1, "<5 bytes of binary data>"]]


@pytest.mark.parametrize("sql", [
    "DROP TABLE films",
    "DELETE FROM films",
    "UPDATE films SET title = 'x'",
    "INSERT INTO films (title) VALUES ('x')",
    "SELECT * FROM films; DELETE FROM films",
    "WITH x AS (SELECT 1) DELETE FROM films",
    "PRAGMA query_only = OFF",
    "ATTACH DATABASE ':memory:' AS other",
    "CREATE TABLE evil (x)",
    "",
    "   ",
])
def test_nothing_that_changes_the_database_gets_through(db_path, sql):
    before = film_count(db_path)
    assert call("run_select", {"sql": sql}).isError
    assert film_count(db_path) == before == 3
    tables = sqlite3.connect(db_path).execute("SELECT name FROM sqlite_master").fetchall()
    assert ("evil",) not in tables


def test_sql_errors_come_back_as_tool_errors_with_the_reason(db_path):
    assert "no such column: nope" in error_text(call("run_select", {"sql": "SELECT nope FROM films"}))
    assert "no such table" in error_text(call("run_select", {"sql": "SELECT * FROM ghosts"}))


def test_a_runaway_query_is_stopped(db_path, monkeypatch):
    monkeypatch.setattr(settings, "sql_timeout_seconds", 0.2)
    slow = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
            "SELECT COUNT(*) FROM c")
    assert "time limit" in error_text(call("run_select", {"sql": slow}))


# ------------------------------------------------------------------ semantic_search

def test_semantic_search_before_the_index_exists_explains_how_to_build_it(db_path, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "empty_chroma"))
    monkeypatch.setattr(rag, "_client", None)
    fake = FakeEmbedding()
    monkeypatch.setattr(rag, "_get_embedding_function", lambda: fake)
    msg = error_text(call("semantic_search", {"query": "old films"}))
    assert "--build-index" in msg and "not been built" in msg


def test_semantic_search_returns_ranked_passages(indexed):
    r = call("semantic_search", {"query": "Rashomon 1950", "top_k": 3})
    assert not r.isError
    results = r.structuredContent["results"]
    assert len(results) == 3
    distances = [x["distance"] for x in results]
    assert distances == sorted(distances)
    assert "Rashomon" in results[0]["text"] and results[0]["source"]["table"] == "films"


def test_semantic_search_clamps_top_k(indexed):
    total = rag.get_index_stats()["count"]
    r = call("semantic_search", {"query": "films", "top_k": 10**6})
    assert len(r.structuredContent["results"]) == min(mcp_server.MAX_TOP_K, total)
    r = call("semantic_search", {"query": "films", "top_k": 0})
    assert len(r.structuredContent["results"]) == 1


@pytest.mark.parametrize("query", ["", "   "])
def test_semantic_search_rejects_an_empty_query(indexed, query):
    assert "empty" in error_text(call("semantic_search", {"query": query}))


def test_semantic_search_rejects_an_oversized_query(indexed, monkeypatch):
    monkeypatch.setattr(settings, "chat_max_query_chars", 20)
    assert "too long" in error_text(call("semantic_search", {"query": "x" * 21}))


# ------------------------------------------------------------------ startup

def test_relative_paths_resolve_against_the_project_not_the_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "db_path", "data/other.db")
    monkeypatch.setattr(settings, "chroma_path", "chroma_store_hr")
    mcp_server._prepare_settings()
    assert settings.db_path == str(ROOT / "data" / "other.db")
    assert settings.chroma_path == str(ROOT / "chroma_store_hr")


def test_absolute_paths_are_left_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "x.db"))
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "c"))
    mcp_server._prepare_settings()
    assert settings.db_path == str(tmp_path / "x.db")


def test_main_refuses_to_start_without_a_database(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "missing.db"))
    assert mcp_server.main([]) == 1
    assert "missing.db" in capsys.readouterr().err


def test_build_index_flag_builds_and_exits(db_path, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag, "_client", None)
    fake = FakeEmbedding()
    monkeypatch.setattr(rag, "_get_embedding_function", lambda: fake)
    assert mcp_server.main(["--build-index"]) == 0
    assert rag.index_exists()
    captured = capsys.readouterr()
    assert captured.out == "" and "Index built" in captured.err  # nothing on stdout
    rag._client = None


# ------------------------------------------------------------------ a real subprocess over stdio

def test_stdout_claim_keeps_stray_output_off_the_protocol_stream():
    """print() and raw fd-1 writes must land on stderr; only the protocol's own file gets stdout."""
    code = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from backend import mcp_server\n"
        "proto = mcp_server._claim_stdout()\n"
        "print('stray print')\n"
        "os.write(1, b'stray raw write\\n')\n"
        "proto.write('PROTOCOL\\n'); proto.flush()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.stdout == "PROTOCOL\n"
    assert "stray print" in done.stderr and "stray raw write" in done.stderr


def test_end_to_end_over_stdio_from_an_unrelated_working_directory(db_path, tmp_path):
    """Launch the server the way a client would (script path, foreign cwd, own env)."""
    workdir = tmp_path / "elsewhere"
    workdir.mkdir()
    errlog = tmp_path / "server_stderr.txt"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path / "home"),  # no cached models: nothing can be downloaded or loaded
        "HF_HUB_OFFLINE": "1",
        "DB_PATH": str(db_path),
        "CHROMA_PATH": str(tmp_path / "chroma"),
    }
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)], env=env, cwd=str(workdir))

    async def go():
        with open(errlog, "w") as err:
            async with stdio_client(params, errlog=err) as (read, write):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    tools = [t.name for t in (await client.list_tools()).tools]
                    schema = await client.call_tool("get_schema", {})
                    rows = await client.call_tool("run_select", {"sql": "SELECT COUNT(*) AS n FROM films"})
                    refused = await client.call_tool("run_select", {"sql": "DROP TABLE films"})
                    # this path prints log lines and progress output inside the server
                    search = await client.call_tool("semantic_search", {"query": "old films"})
                    return tools, schema, rows, refused, search

    tools, schema, rows, refused, search = asyncio.run(go())
    assert sorted(tools) == ["get_schema", "run_select", "semantic_search"]
    assert not schema.isError and schema.structuredContent["database"] == "test.db"
    assert rows.structuredContent["rows"] == [[3]]
    assert refused.isError and film_count(db_path) == 3
    assert search.isError and "not been built" in search.content[0].text  # a clean reply, not a broken stream
    assert "[RAG] Loading embedding model" in errlog.read_text()  # the noise went to stderr
