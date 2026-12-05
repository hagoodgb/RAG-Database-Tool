"""Index building (backend/rag.py), using a fake embedder so no model is downloaded."""

import sqlite3

import pytest

from backend import rag
from backend.config import settings
from fakes import FakeEmbedding


def run_sql(db, script):
    conn = sqlite3.connect(db)
    conn.executescript(script)
    conn.commit()
    conn.close()


FILMS = """
CREATE TABLE films (id INTEGER PRIMARY KEY, title TEXT, year INTEGER);
INSERT INTO films VALUES (1,'Rashomon',1950),(2,'Parasite',2019),(3,'Persona',1966);
CREATE TABLE directors (id INTEGER PRIMARY KEY, name TEXT);
INSERT INTO directors VALUES (1,'Kurosawa'),(2,'Bong'),(3,'Bergman');
"""


def collection_names():
    return sorted(c.name for c in rag._get_client().list_collections())


# --- basic build + retrieval ----------------------------------------------------

def test_build_indexes_every_row_plus_one_summary_per_table(index_env):
    run_sql(index_env, FILMS)
    summary = rag.build_index(progress_callback=lambda m: None)
    assert summary["documents_indexed"] == 8  # 3 + 3 rows, 2 summaries
    assert summary["chunks_by_type"] == {"row": 6, "summary": 2}
    assert summary["truncated_tables"] == {}
    assert rag.index_exists()
    assert rag.get_index_stats()["count"] == 8


def test_retrieval_finds_the_right_row(index_env):
    run_sql(index_env, FILMS)
    rag.build_index(progress_callback=lambda m: None)
    top = rag.retrieve("Rashomon 1950", top_k=1)[0]
    assert top["id"] == "films__1"
    assert "Rashomon" in top["text"]
    assert "Rashomon" in rag.build_context_block([top])


def test_retrieve_before_any_build_raises(index_env):
    with pytest.raises(RuntimeError, match="empty"):
        rag.retrieve("anything")
    assert not rag.index_exists()
    assert rag.get_index_stats() == {"indexed": False, "count": 0}


# --- unique IDs -------------------------------------------------------------------

def test_duplicate_and_null_primary_keys_do_not_break_the_build(index_env):
    run_sql(
        index_env,
        """
        CREATE TABLE tags (k TEXT PRIMARY KEY, v TEXT);          -- TEXT pk may be NULL, repeatedly
        INSERT INTO tags VALUES (NULL,'a'),(NULL,'b'),(NULL,'c'),('SUMMARY','d');
        CREATE TABLE loose (a TEXT, b TEXT);                      -- no primary key at all
        INSERT INTO loose VALUES ('x','1'),('x','1');             -- identical rows
        """,
    )
    summary = rag.build_index(progress_callback=lambda m: None)
    assert summary["documents_indexed"] == 4 + 2 + 2  # rows + summaries
    ids = rag._get_collection().get()["ids"]
    assert len(ids) == len(set(ids)) == 8


# --- large tables -------------------------------------------------------------------

def test_tables_larger_than_one_page_are_fully_indexed(index_env):
    run_sql(index_env, "CREATE TABLE big (id INTEGER PRIMARY KEY, n INTEGER);")
    conn = sqlite3.connect(index_env)
    conn.executemany("INSERT INTO big (n) VALUES (?)", [(i,) for i in range(2500)])
    conn.commit()
    conn.close()

    assert rag.build_index(progress_callback=lambda m: None)["documents_indexed"] == 2501


def test_row_cap_warns_and_summary_reports_the_true_total(index_env, monkeypatch):
    monkeypatch.setattr(settings, "rag_max_rows_per_table", 5)
    run_sql(index_env, "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT);")
    conn = sqlite3.connect(index_env)
    conn.executemany("INSERT INTO t (v) VALUES (?)", [(f"v{i}",) for i in range(12)])
    conn.commit()
    conn.close()

    messages = []
    summary = rag.build_index(progress_callback=messages.append)

    assert summary["documents_indexed"] == 5 + 1
    assert summary["truncated_tables"] == {"t": 12}
    assert any("WARNING" in m and "12 rows" in m and "5" in m for m in messages)
    got = rag._get_collection().get(ids=["t__SUMMARY"])
    assert "Total rows: 12" in got["documents"][0]  # not "5"
    assert got["metadatas"][0]["row_count"] == "12"


# --- rebuild safety --------------------------------------------------------------------

def test_rebuild_replaces_content_and_leaves_no_temp_collection(index_env):
    run_sql(index_env, FILMS)
    rag.build_index(progress_callback=lambda m: None)
    run_sql(index_env, "INSERT INTO films VALUES (4,'Ikiru',1952);")

    assert rag.build_index(progress_callback=lambda m: None)["documents_indexed"] == 9
    assert rag.get_index_stats()["count"] == 9
    assert collection_names() == [settings.rag_collection_name]
    assert rag._get_collection().metadata["hnsw:space"] == "cosine"
    assert rag.retrieve("Ikiru", top_k=1)[0]["id"] == "films__4"


def test_failed_rebuild_keeps_the_previous_index(index_env):
    run_sql(index_env, FILMS)
    rag.build_index(progress_callback=lambda m: None)
    run_sql(index_env, "INSERT INTO films VALUES (4,'Ikiru',1952);")

    FakeEmbedding.fail = True
    with pytest.raises(RuntimeError, match="exploded"):
        rag.build_index(progress_callback=lambda m: None)
    FakeEmbedding.fail = False

    assert rag.get_index_stats()["count"] == 8  # old index, not 0 and not 9
    assert collection_names() == [settings.rag_collection_name]  # temp cleaned up
    assert rag.retrieve("Rashomon", top_k=1)[0]["id"] == "films__1"


def test_unreadable_database_leaves_index_alone(index_env, tmp_path, monkeypatch):
    run_sql(index_env, FILMS)
    rag.build_index(progress_callback=lambda m: None)

    monkeypatch.setattr(settings, "db_path", str(tmp_path / "gone.db"))
    with pytest.raises(FileNotFoundError):
        rag.build_index(progress_callback=lambda m: None)
    assert rag.get_index_stats()["count"] == 8


def test_database_with_no_tables_keeps_existing_index(index_env):
    run_sql(index_env, FILMS)
    rag.build_index(progress_callback=lambda m: None)
    run_sql(index_env, "DROP TABLE films; DROP TABLE directors;")

    messages = []
    summary = rag.build_index(progress_callback=messages.append)
    assert summary["documents_indexed"] == 0
    assert any("keeping the existing index" in m for m in messages)
    assert rag.get_index_stats()["count"] == 8


def test_leftover_temp_collection_from_a_crash_is_cleaned_up(index_env):
    run_sql(index_env, FILMS)
    client = rag._get_client()
    stale = client.create_collection(settings.rag_collection_name + rag._BUILDING_SUFFIX)
    stale.add(ids=["junk"], documents=["junk"], embeddings=[[0.0] * FakeEmbedding.DIM])

    rag.build_index(progress_callback=lambda m: None)
    assert collection_names() == [settings.rag_collection_name]
    assert "junk" not in rag._get_collection().get()["ids"]
