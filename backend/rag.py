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
"""

import os
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

from backend.config import settings
from backend.database import (
    fetch_rows,
    get_row_count,
    get_schema,
)

# Singleton helpers  (model + client loaded once per process)
_model: Optional[SentenceTransformer] = None
_client: Optional[chromadb.PersistentClient] = None
_collection = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[RAG] Loading embedding model: {settings.embedding_model}")
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        os.makedirs(settings.chroma_path, exist_ok=True)
        _client = chromadb.PersistentClient(path=settings.chroma_path)
    return _client


# Return and (create -> optional) ChromaDB collection
def _get_collection(create: bool = False):
    global _collection
    client = _get_client()
    _get_model()  # ensure model is loaded

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model
    )

    if create:
        try:
            client.delete_collection(settings.rag_collection_name)
        except Exception:
            pass
        _collection = client.create_collection(
            name=settings.rag_collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
    else:
        try:
            _collection = client.get_collection(
                name=settings.rag_collection_name,
                embedding_function=ef,
            )
        except Exception:
            _collection = None

    return _collection

    """
    Document Serialisation ->
    Convert a single database row into a human-readable text document.
    Works with any table/column structure — no schema assumptions.

    Format:
      TABLE: <table_name>
      <column>: <value>
      <column>: <value>
      ...
    """


def _row_to_document(table: str, row: dict, columns: list[str]) -> str:

    lines = [f"TABLE: {table.upper()}"]
    for col in columns:
        value = row.get(col)
        if value is not None and value != "":
            lines.append(f"{col}: {value}")
    return "\n".join(lines)

    """
    Produce a single condensed summary document for an entire table.
    Useful for queries like "what tables/entities exist?" and gives the
    retriever a high-level document to match against broad queries.

    Format:
      SUMMARY OF TABLE: <table_name>
      Total rows: N
      Columns: col1, col2, col3
      Sample values:
        col1: val1, val2, val3 ...
        col2: val1, val2, val3 ...
    """


def _table_summary_document(table: str, rows: list[dict], columns: list[str]) -> str:

    lines = [
        f"SUMMARY OF TABLE: {table.upper()}",
        f"Total rows: {len(rows)}",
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

    """
    (Re-)build the entire ChromaDB index from scratch.

    Fully generic: introspects the live schema, iterates every table,
    and produces two document types per table:
      - One document per row  (granular, for specific lookups)
      - One summary document  (broad, for overview queries)

    Returns a summary dict: {documents_indexed, chunks_by_type}.
    """


def build_index(progress_callback=None) -> dict:

    def _progress(msg: str):
        if progress_callback:
            progress_callback(msg)
        else:
            print(f"[RAG] {msg}")

    _progress("Starting index build — this may take a moment on first run...")

    collection = _get_collection(create=True)
    schema = get_schema()  # {table_name: [{name, type, pk, notnull}, ...]}

    all_ids: list[str] = []
    all_texts: list[str] = []
    all_metas: list[dict] = []

    total_tables = len(schema)
    for t_idx, (table, col_defs) in enumerate(schema.items(), 1):
        columns = [c["name"] for c in col_defs]

        # cap -> adjust higher if DB is very large
        rows = fetch_rows(table, limit=10_000)

        _progress(f"[{t_idx}/{total_tables}] Chunking {table} ({len(rows)} rows)...")

        # Build a stable ID: table_rowindex
        for r_idx, row in enumerate(rows):
            pk_cols = [c["name"] for c in col_defs if c["pk"]]
            if pk_cols:
                pk_val = "_".join(str(row.get(c, r_idx)) for c in pk_cols)
            else:
                pk_val = str(r_idx)

            doc_id = f"{table}__{pk_val}"
            text = _row_to_document(table, row, columns)
            meta = {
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
            all_ids.append(doc_id)
            all_texts.append(text)
            all_metas.append(meta)

        # Table summary document
        summary_id = f"{table}__SUMMARY"
        summary_text = _table_summary_document(table, rows, columns)
        summary_meta = {
            "type": "summary",
            "table": table,
            "row_count": str(len(rows)),
        }
        all_ids.append(summary_id)
        all_texts.append(summary_text)
        all_metas.append(summary_meta)

    # Upsert into ChromaDB in batches
    _progress(f"Embedding and storing {len(all_ids)} documents...")
    batch_size = 50
    for i in range(0, len(all_ids), batch_size):
        collection.upsert(
            ids=all_ids[i : i + batch_size],
            documents=all_texts[i : i + batch_size],
            metadatas=all_metas[i : i + batch_size],
        )

    counts = {}
    for m in all_metas:
        counts[m["type"]] = counts.get(m["type"], 0) + 1

    _progress(f"Index complete: {len(all_ids)} documents stored.")

    return {
        "documents_indexed": len(all_ids),
        "chunks_by_type": counts,
    }


# Returns True if non-empty index already exists
def index_exists() -> bool:
    try:
        col = _get_collection(create=False)
        if col is None:
            return False
        return col.count() > 0
    except Exception:
        return False


# Retrieve top-K most relevant documents for query. Returns list of dicts: {id, text, metadata, distance}
def retrieve(query: str, top_k: Optional[int] = None) -> list[dict]:
    col = _get_collection(create=False)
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
        col = _get_collection(create=False)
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
