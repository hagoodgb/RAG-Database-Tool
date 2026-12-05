"""
RAG Pipeline: Converts any SQLite database into searchable vector chunks.

This module is fully schema-agnostic. It introspects whatever tables exist
at runtime and builds documents automatically — no hardcoded table or column
names anywhere in this file. Swap the database, rebuild the index, done.

Flow:
  1. Schema introspection discovers all tables and their columns
  2. Each row is serialised into a human-readable text document
  3. Per-table summary documents are also generated (all rows condensed)
  4. Documents are embedded with a local sentence-transformer model
  5. Embeddings are stored in ChromaDB (persisted to disk)
  6. At query time, the top-K most relevant chunks are retrieved
     and returned as grounding context for the LLM prompt

Rebuilds are safe: the new index is built under a temporary name and swapped
in only once it is complete, so a failed build never leaves you without an index.
"""

import logging
import os
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

from backend.config import settings
from backend.database import (
    fetch_rows,
    get_row_count,
    get_schema,
)

_PAGE_SIZE = 1000  # rows read from SQLite at a time while building
_UPSERT_BATCH = 50  # documents embedded and stored at a time
_BUILDING_SUFFIX = "__building"  # temp collection name while a rebuild runs

# Singleton helpers  (embedding model + client loaded once per process)
_client: Optional[chromadb.PersistentClient] = None
_embedding_function = None


def _get_embedding_function():
    """
    The shared embedding function. Chroma caches the loaded model by name, so
    this loads the model once. (Tests replace this to avoid the model download.)
    """
    global _embedding_function
    if _embedding_function is None:
        print(f"[RAG] Loading embedding model: {settings.embedding_model}")
        _embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
    return _embedding_function


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        # Chroma 0.5.x calls posthog with an old signature that newer posthog
        # releases reject, logging an error on every event even though telemetry is
        # off (anonymized_telemetry=False below keeps it from ever being sent).
        # Silence just that logger.
        logging.getLogger("chromadb.telemetry.product.posthog").setLevel(
            logging.CRITICAL
        )
        os.makedirs(settings.chroma_path, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=settings.chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def _get_collection():
    """Return the live ChromaDB collection, or None if it hasn't been built yet."""
    try:
        return _get_client().get_collection(
            name=settings.rag_collection_name,
            embedding_function=_get_embedding_function(),
        )
    except Exception:
        return None


def _delete_collection_if_exists(client, name: str) -> None:
    try:
        client.delete_collection(name)
    except Exception:
        pass  # nothing to delete


def _row_to_document(table: str, row: dict, columns: list[str]) -> str:
    """
    Convert a single database row into a human-readable text document.
    Works with any table/column structure — no schema assumptions.

    Format:
      TABLE: <table_name>
      <column>: <value>
      <column>: <value>
      ...
    """
    lines = [f"TABLE: {table.upper()}"]
    for col in columns:
        value = row.get(col)
        if value is not None and value != "":
            lines.append(f"{col}: {value}")
    return "\n".join(lines)


def _table_summary_document(
    table: str, rows: list[dict], columns: list[str], total_rows: int
) -> str:
    """
    Produce a single condensed summary document for an entire table.
    Useful for queries like "what tables/entities exist?" and gives the
    retriever a high-level document to match against broad queries.

    `rows` may be only the indexed subset of a very large table; `total_rows`
    is the real row count.

    Format:
      SUMMARY OF TABLE: <table_name>
      Total rows: N
      Columns: col1, col2, col3
      Sample values:
        col1: val1, val2, val3 ...
        col2: val1, val2, val3 ...
    """
    lines = [
        f"SUMMARY OF TABLE: {table.upper()}",
        f"Total rows: {total_rows}",
        f"Columns: {', '.join(columns)}",
        "Sample values (up to 10 rows):",
    ]
    for row in rows[:10]:
        row_str = " | ".join(
            f"{col}={row.get(col)}"
            for col in columns
            if row.get(col) is not None and row.get(col) != ""
        )
        lines.append(f"  {row_str}")

    # Also collect unique values per column for small-cardinality columns
    lines.append("Distinct values per column (up to 20 per column):")
    for col in columns:
        vals = list({str(row.get(col)) for row in rows if row.get(col) is not None})
        if 1 < len(vals) <= 20:
            lines.append(f"  {col}: {', '.join(sorted(vals)[:20])}")

    return "\n".join(lines)


def _read_rows(table: str, total: int, cap: int) -> list[dict]:
    """Read up to `cap` rows of a table, a page at a time."""
    wanted = min(total, cap)
    rows: list[dict] = []
    while len(rows) < wanted:
        page = fetch_rows(
            table, limit=min(_PAGE_SIZE, wanted - len(rows)), offset=len(rows)
        )
        if not page:
            break
        rows.extend(page)
    return rows


def _collect_documents(progress) -> tuple[list[str], list[str], list[dict], dict]:
    """
    Read the database and build every document. Touches only SQLite, never the
    index, so a database problem can't damage an existing index.

    Returns (ids, texts, metadatas, truncated_tables) where truncated_tables maps
    table name -> real row count for tables larger than RAG_MAX_ROWS_PER_TABLE.
    """
    schema = get_schema()  # {table_name: [{name, type, pk, notnull}, ...]}

    ids: list[str] = []
    texts: list[str] = []
    metas: list[dict] = []
    used_ids: set[str] = set()
    truncated: dict[str, int] = {}

    def unique_id(base: str) -> str:
        # Chroma rejects a whole batch if an ID repeats (e.g. NULL primary keys,
        # or a pk value that happens to equal "SUMMARY"), so never reuse one.
        candidate, n = base, 1
        while candidate in used_ids:
            n += 1
            candidate = f"{base}__dup{n}"
        used_ids.add(candidate)
        return candidate

    cap = settings.rag_max_rows_per_table
    total_tables = len(schema)
    for t_idx, (table, col_defs) in enumerate(schema.items(), 1):
        columns = [c["name"] for c in col_defs]
        pk_cols = [c["name"] for c in col_defs if c["pk"]]

        total = get_row_count(table)
        rows = _read_rows(table, total, cap)
        if total > len(rows):
            truncated[table] = total
            progress(
                f"WARNING: {table} has {total} rows; indexing only the first "
                f"{len(rows)} (raise RAG_MAX_ROWS_PER_TABLE to index more)."
            )
        progress(f"[{t_idx}/{total_tables}] Chunking {table} ({len(rows)} rows)...")

        for r_idx, row in enumerate(rows):
            if pk_cols:
                pk_val = "_".join(str(row.get(c)) for c in pk_cols)
            else:
                pk_val = str(r_idx)

            ids.append(unique_id(f"{table}__{pk_val}"))
            texts.append(_row_to_document(table, row, columns))
            metas.append(
                {
                    "type": "row",
                    "table": table,
                    "pk": pk_val,
                    # Store up to 5 column values as metadata for filtering/display
                    **{
                        f"col_{col}": str(row[col])[:64]
                        for col in columns[:5]
                        if row.get(col) is not None
                    },
                }
            )

        # Table summary document
        ids.append(unique_id(f"{table}__SUMMARY"))
        texts.append(_table_summary_document(table, rows, columns, total))
        metas.append({"type": "summary", "table": table, "row_count": str(total)})

    return ids, texts, metas, truncated


def build_index(progress_callback=None) -> dict:
    """
    (Re-)build the entire ChromaDB index.

    Fully generic: introspects the live schema, iterates every table,
    and produces two document types per table:
      - One document per row  (granular, for specific lookups)
      - One summary document  (broad, for overview queries)

    The database is read first; the new index is then built under a temporary
    name and swapped in only on success, so a failure at any point (unreadable
    database, embedding error, ...) leaves the previous index untouched.

    Returns a summary dict: {documents_indexed, chunks_by_type, truncated_tables}.
    """

    def _progress(msg: str):
        if progress_callback:
            progress_callback(msg)
        else:
            print(f"[RAG] {msg}")

    _progress("Starting index build — this may take a moment on first run...")

    ids, texts, metas, truncated = _collect_documents(_progress)

    counts: dict[str, int] = {}
    for m in metas:
        counts[m["type"]] = counts.get(m["type"], 0) + 1
    summary = {
        "documents_indexed": len(ids),
        "chunks_by_type": counts,
        "truncated_tables": truncated,
    }

    if not ids:
        _progress("No tables found in the database; keeping the existing index.")
        return summary

    client = _get_client()
    live_name = settings.rag_collection_name
    temp_name = live_name + _BUILDING_SUFFIX

    _delete_collection_if_exists(client, temp_name)  # leftover from a crashed build
    building = client.create_collection(
        name=temp_name,
        embedding_function=_get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    try:
        _progress(f"Embedding and storing {len(ids)} documents...")
        for i in range(0, len(ids), _UPSERT_BATCH):
            building.upsert(
                ids=ids[i : i + _UPSERT_BATCH],
                documents=texts[i : i + _UPSERT_BATCH],
                metadatas=metas[i : i + _UPSERT_BATCH],
            )
    except BaseException:
        _delete_collection_if_exists(client, temp_name)
        raise

    # Swap: the new index is complete, so retire the old one and take its name.
    _delete_collection_if_exists(client, live_name)
    building.modify(name=live_name)

    _progress(f"Index complete: {len(ids)} documents stored.")
    return summary


# Returns True if non-empty index already exists
def index_exists() -> bool:
    try:
        col = _get_collection()
        return col is not None and col.count() > 0
    except Exception:
        return False


# Retrieve top-K most relevant documents for query. Returns list of dicts: {id, text, metadata, distance}
def retrieve(query: str, top_k: Optional[int] = None) -> list[dict]:
    col = _get_collection()
    if col is None or col.count() == 0:
        raise RuntimeError("Index is empty — run build_index() first.")

    k = top_k or settings.rag_top_k
    results = col.query(
        query_texts=[query],
        n_results=min(k, col.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append(
            {
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": round(results["distances"][0][i], 4),
            }
        )

    return chunks


# Format retrieved chunks into context block -> inject into system prompt
def build_context_block(chunks: list[dict]) -> str:
    lines = ["=== RETRIEVED DATABASE CONTEXT ===\n"]
    for i, chunk in enumerate(chunks, 1):
        meta_type = chunk["metadata"].get("type", "?").upper()
        meta_table = chunk["metadata"].get("table", chunk["id"])
        lines.append(
            f"--- Source {i} ({meta_type} from {meta_table}: {chunk['id']}) ---"
        )
        lines.append(chunk["text"])
        lines.append("")
    lines.append("=== END OF CONTEXT ===")
    return "\n".join(lines)


# Return basic stats about the current index
def get_index_stats() -> dict:
    try:
        col = _get_collection()
        if col is None:
            return {"indexed": False, "count": 0}
        count = col.count()
        return {
            "indexed": count > 0,
            "count": count,
            "path": settings.chroma_path,
            "model": settings.embedding_model,
        }
    except Exception as e:
        return {"indexed": False, "count": 0, "error": str(e)}
