"""
FastAPI backend: wires together the database, RAG pipeline, and AI connector,
and serves the frontend static files.

Endpoints:
  GET  /                        → serves frontend/index.html
  GET  /api/status              → health check + index stats
  POST /api/index/build         → (re)build the RAG vector index
  GET  /api/models              → list available models for a provider
  POST /api/chat                → SSE streaming chat with RAG
  POST /api/sql                 → execute a read-only SQL query
  GET  /api/schema              → return DB schema as JSON
  GET  /api/table/{name}        → return first N rows of a table
"""

import json
import os
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.ai_connector import (
    check_ollama,
    check_openrouter,
    generate,
    list_ollama_models,
    list_openrouter_models,
)
from backend.config import settings
from backend.database import (
    execute_query,
    fetch_rows,
    get_row_count,
    get_schema,
    get_schema_ddl,
)
from backend.rag import build_index, get_index_stats, index_exists

# App setup
app = FastAPI(title="AI Database Interface", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

# Serve static assets (css, js) from the frontend folder
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# Chat request and response models, configured from within the GUI
class ChatRequest(BaseModel):
    query: str
    history: Optional[list[dict]] = []
    provider: Optional[str] = None
    model: Optional[str] = None
    openrouter_key: Optional[str] = None
    top_k: Optional[int] = None


class SqlRequest(BaseModel):
    sql: str


class BuildIndexRequest(BaseModel):
    force: bool = False


class ModelsRequest(BaseModel):
    provider: str
    openrouter_key: Optional[str] = None


# Frontend serving
@app.get("/")
async def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse(
        {"message": "Frontend not found — place index.html in frontend/"}
    )


# Status / health displaying -> Database reachable, index state, and config summary
@app.get("/api/status")
async def status():
    try:
        row_counts = {}
        for table in [
            "films",
            "directors",
            "festivals",
            "awards",
            "actors",
            "film_cast",
        ]:
            row_counts[table] = get_row_count(table)
    except Exception as e:
        row_counts = {"error": str(e)}

    index_stats = get_index_stats()

    return {
        "ok": True,
        "db_path": settings.db_path,
        "db_tables": row_counts,
        "index": index_stats,
        "provider": settings.ai_provider,
        "ollama_url": settings.ollama_base_url,
        "embedding_model": settings.embedding_model,
    }


# Retrieval-Augmented Generation (RAG) index
async def _index_progress_stream(force: bool) -> AsyncIterator[str]:

    if not force and index_exists():
        stats = get_index_stats()
        yield f"data: {json.dumps({'type': 'already_indexed', 'stats': stats})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'stats': stats})}\n\n"
        return

    messages = []

    def on_progress(msg: str):
        messages.append(msg)

    import asyncio

    loop = asyncio.get_event_loop()

    progress_queue: asyncio.Queue = asyncio.Queue()

    def sync_progress(msg: str):
        loop.call_soon_threadsafe(progress_queue.put_nowait, msg)

    async def run_build():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as pool:
            result = await loop.run_in_executor(
                pool,
                lambda: build_index(progress_callback=sync_progress),
            )
            await progress_queue.put(None)
            return result

    build_task = asyncio.create_task(run_build())

    # Stream progress messages as they arrive
    while True:
        msg = await progress_queue.get()
        if msg is None:
            break
        yield f"data: {json.dumps({'type': 'progress', 'message': msg})}\n\n"

    summary = await build_task
    yield f"data: {json.dumps({'type': 'done', 'summary': summary})}\n\n"


@app.post("/api/index/build")
async def build_rag_index(req: BuildIndexRequest):
    """
    Build (or rebuild) the RAG vector index.
    Returns an SSE stream of progress messages.
    """
    return StreamingResponse(
        _index_progress_stream(req.force),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Model listing via ollama (local) or OpenRouter (external API)
@app.post("/api/models")
async def get_models(req: ModelsRequest):
    """List available models for the given provider."""
    if req.provider == "ollama":
        models = await list_ollama_models()
        connected = len(models) > 0 and models[0].get("id") != "error"
        return {"provider": "ollama", "connected": connected, "models": models}

    elif req.provider == "openrouter":
        if not req.openrouter_key:
            raise HTTPException(400, "openrouter_key is required")
        result = await check_openrouter(req.openrouter_key)
        return {"provider": "openrouter", **result}

    raise HTTPException(400, f"Unknown provider: {req.provider}")


@app.get("/api/ollama/status")
async def ollama_status():
    return await check_ollama()


# Chat (SSE streaming)
async def _chat_stream(req: ChatRequest) -> AsyncIterator[str]:

    # SSE generator that wraps ai_connector.generate()
    async for event in generate(
        user_query=req.query,
        history=req.history,
        provider=req.provider,
        model=req.model,
        openrouter_key=req.openrouter_key,
        top_k=req.top_k,
    ):
        yield f"data: {json.dumps(event)}\n\n"


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    Stream a RAG-augmented AI response over SSE.

    Event types emitted:
      {"type": "context",  "chunks": [...]}   — retrieved DB chunks (emitted first)
      {"type": "token",    "text":   "..."}   — streamed token
      {"type": "error",    "message":"..."}   — on failure
      {"type": "done"}                        — stream complete

    """

    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    return StreamingResponse(
        _chat_stream(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Panel to browse database manually and run raw SQL queries -> testing and validation purposes
@app.post("/api/sql")
async def run_sql(req: SqlRequest):

    # Execute a read-only SQL query against the database
    if not req.sql.strip():
        raise HTTPException(400, "SQL cannot be empty")
    result = execute_query(req.sql)

    # Error handling with status code of 200
    if "error" in result:
        return JSONResponse(result, status_code=200)
    return result


# Schema + table browser
@app.get("/api/schema")
async def get_db_schema():

    # Return the full DB schema as structured string.
    schema = get_schema()
    ddl = get_schema_ddl()
    tables = {}
    for table in schema:
        tables[table] = get_row_count(table)
    return {
        "schema": schema,
        "ddl": ddl,
        "row_counts": tables,
    }


@app.get("/api/table/{table_name}")
async def get_table_preview(table_name: str, limit: int = 100, offset: int = 0):

    # Return a preview of rows from a table.
    schema = get_schema()
    if table_name not in schema:
        raise HTTPException(404, f"Table '{table_name}' not found")
    if limit > 500:
        limit = 500

    rows = fetch_rows(table_name, limit=limit, offset=offset)
    columns = [c["name"] for c in schema[table_name]]
    total = get_row_count(table_name)

    return {
        "table": table_name,
        "columns": columns,
        "rows": [[row.get(c) for c in columns] for row in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


# main -> Run the app server on localhost, port 8000
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
