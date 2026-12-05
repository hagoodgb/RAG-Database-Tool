"""Keyword grounding: which tables get injected, and how much."""

import sqlite3

import pytest

from backend.ai_connector import _get_sql_grounding, _name_regex, _select_grounding_tables
from backend.config import settings


@pytest.fixture
def film_db(tmp_path, monkeypatch):
    path = tmp_path / "films.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE directors (id INTEGER PRIMARY KEY, name TEXT, nationality TEXT);
        CREATE TABLE films (id INTEGER PRIMARY KEY, title TEXT, year INTEGER, country TEXT);
        CREATE TABLE awards (id INTEGER PRIMARY KEY, category TEXT, result TEXT, year INTEGER);
        CREATE TABLE film_cast (film_id INTEGER, actor TEXT, role TEXT);
        CREATE TABLE "order items" (id INTEGER PRIMARY KEY, label TEXT);
        CREATE TABLE big (id INTEGER PRIMARY KEY, note TEXT);
        INSERT INTO directors VALUES (1,'Akira Kurosawa','Japanese'),(2,'Bong Joon-ho','Korean');
        INSERT INTO films VALUES (1,'Rashomon',1950,'Japan'),(2,'Parasite',2019,'South Korea');
        INSERT INTO awards VALUES (1,'Palme d''Or','Winner',2019);
        INSERT INTO film_cast VALUES (1,'Toshiro Mifune','Tajomaru');
        INSERT INTO "order items" VALUES (1,'widget');
        """
    )
    conn.executemany("INSERT INTO big (note) VALUES (?)", [(f"row number {i} " + "x" * 40,) for i in range(300)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "db_path", str(path))
    return path


def tables(question):
    return [t for t, _ in _select_grounding_tables(question)]


# --- name matching -------------------------------------------------------------

@pytest.mark.parametrize(
    "name, text, expected",
    [
        ("directors", "who is the director here", True),
        ("directors", "list all directors", True),
        ("film", "show me every films", True),
        ("film_cast", "who is in the film cast", True),
        ("film_cast", "film_cast rows", True),
        ("order items", "the order_items table", True),
        ("directors", "redirectors", False),  # word boundary
        ("films", "filmography", False),
        ("cast", "a forecast", False),
    ],
)
def test_name_regex(name, text, expected):
    assert bool(_name_regex(name).search(text)) is expected


# --- table selection -------------------------------------------------------------

def test_table_mentioned_by_name_is_grounded_without_any_cue_words(film_db):
    assert tables("tell me about the directors") == ["directors"]
    assert tables("films") == ["films"]
    assert tables("what is in order items?") == ["order items"]


def test_generic_question_words_alone_ground_nothing(film_db):
    for q in ("what is the meaning of life", "which one is best", "show me everything",
              "list all", "how many are there", "hello"):
        assert tables(q) == [], q


def test_column_only_match_needs_a_neutral_cue(film_db):
    # "nationality" is a column of directors, but no table is named and no cue is present
    assert tables("tell me about a certain nationality") == []
    assert tables("tell me about this title") == []
    # superlative / comparison / year cues make a column-only match count
    assert tables("which nationality is the most common") == ["directors"]
    assert tables("which title is the most famous") == ["films"]
    assert tables("what is the average title length") == ["films"]
    assert tables("which title appeared before 1970") == ["films"]
    assert tables("which title came out in 1999") == ["films"]


def test_cues_are_domain_neutral():
    """No award/country/language/etc. vocabulary: that was film-festival specific."""
    from backend.ai_connector import _COLUMN_MATCH_TRIGGERS

    for word in ("won", "winner", "award", "prize", "nominated", "country",
                 "language", "nationality", "origin"):
        assert not any(p.search(f"the {word} here") for p in _COLUMN_MATCH_TRIGGERS), word


def test_table_match_outranks_column_matches_and_is_capped(film_db, monkeypatch):
    q = "which country has the most awards, films and directors in 2019"
    monkeypatch.setattr(settings, "grounding_max_tables", 2)
    picked = tables(q)
    assert len(picked) == 2
    assert set(picked) <= {"awards", "films", "directors"}  # table-name matches win
    monkeypatch.setattr(settings, "grounding_max_tables", 10)
    assert {"awards", "films", "directors"} <= set(tables(q))


def test_selection_reflects_current_schema_without_restart(film_db, tmp_path, monkeypatch):
    assert tables("movies") == []
    other = tmp_path / "other.db"
    conn = sqlite3.connect(other)
    conn.execute("CREATE TABLE movies (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO movies VALUES (1, 'x')")
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "db_path", str(other))  # swap databases in-process
    assert tables("movies") == ["movies"]  # the old code cached the first schema forever


# --- rendered block ----------------------------------------------------------------

def test_small_table_is_rendered_complete(film_db):
    out = _get_sql_grounding("tell me about the directors")
    assert "VERIFIED SQL RESULTS" in out
    assert 'FROM "directors" LIMIT 50' in out
    assert "Rows (2 total):" in out
    assert "Akira Kurosawa | Japanese" in out
    assert "TRUNCATED" not in out


def test_nothing_to_ground_returns_empty_string(film_db):
    assert _get_sql_grounding("hello there") == ""


def test_large_table_is_truncated_and_labelled_with_true_total(film_db):
    out = _get_sql_grounding("describe the big table")
    assert "Rows (50 of 300 shown" in out
    assert "NOT the complete table" in out
    assert out.count("row number") == 50


def test_row_cap_is_configurable(film_db, monkeypatch):
    monkeypatch.setattr(settings, "grounding_max_rows", 5)
    out = _get_sql_grounding("describe the big table")
    assert "Rows (5 of 300 shown" in out and out.count("row number") == 5


def test_character_budget_is_respected_and_labelled(film_db, monkeypatch):
    monkeypatch.setattr(settings, "grounding_max_chars", 1000)
    out = _get_sql_grounding("describe the big table")
    body = out.split("Rows (", 1)[1]
    assert body.count("row number") < 50
    assert "TRUNCATED" in out
    assert len(out) < 1000 + 600  # budget covers rows; header/SQL text is small


def test_budget_exhausted_skips_remaining_tables(film_db, monkeypatch):
    monkeypatch.setattr(settings, "grounding_max_chars", 450)
    out = _get_sql_grounding("the big table, then films and directors")
    assert 'FROM "big"' in out or 'FROM "films"' in out
    assert out.count("SQL: SELECT") < 3


def test_awkward_table_names_work_end_to_end(film_db):
    out = _get_sql_grounding("what is in order items?")
    assert 'FROM "order items"' in out and "widget" in out
