import sqlite3
import sys
from pathlib import Path

import pytest

# Make `backend` importable when pytest is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import rag  # noqa: E402
from backend.config import settings  # noqa: E402
from fakes import FakeEmbedding  # noqa: E402


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    """A small throwaway database; the real data/sample.db is never touched."""
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE films (id INTEGER PRIMARY KEY, title TEXT NOT NULL, year INTEGER);
        INSERT INTO films VALUES (1, 'Rashomon', 1950), (2, 'Parasite', 2019),
                                 (3, 'Persona', 1966);

        -- awkward identifiers: a space, a reserved word, an embedded quote
        CREATE TABLE "order items" (id INTEGER PRIMARY KEY, "select" TEXT);
        INSERT INTO "order items" VALUES (1, 'a'), (2, 'b');
        CREATE TABLE "we""ird" (id INTEGER PRIMARY KEY);
        INSERT INTO "we""ird" VALUES (1);

        -- AUTOINCREMENT creates the internal sqlite_sequence table
        CREATE TABLE log (id INTEGER PRIMARY KEY AUTOINCREMENT, msg TEXT);
        INSERT INTO log (msg) VALUES ('x');
        """
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "db_path", str(path))
    return path


@pytest.fixture
def index_env(tmp_path, monkeypatch):
    """Empty throwaway DB + throwaway Chroma dir + fake embedder."""
    FakeEmbedding.fail = False
    db = tmp_path / "data.db"
    sqlite3.connect(db).close()
    monkeypatch.setattr(settings, "db_path", str(db))
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag, "_client", None)
    fake = FakeEmbedding()
    monkeypatch.setattr(rag, "_get_embedding_function", lambda: fake)
    yield db
    FakeEmbedding.fail = False
    rag._client = None
