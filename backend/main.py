"""
FastAPI backend: wires together the database, RAG pipeline, and AI connector,
and serves the frontend static files.

Endpoints:
  GET  /                        → serves frontend/index.html
  GET  /api/auth                → is a token required? (the only /api endpoint open without one)
  GET  /api/status              → health check + index stats
  GET  /api/examples            → example questions generated from the schema
  POST /api/index/build         → (re)build the RAG vector index
  POST /api/models              → list available models for a provider
  GET  /api/ollama/status       → is Ollama reachable?
  POST /api/chat                → SSE streaming chat with RAG
  POST /api/sql                 → execute a read-only SQL query
  GET  /api/schema              → return DB schema as JSON
  GET  /api/table/{name}        → return first N rows of a table
"""

import json
from pathlib import Path
from typing import AsyncIterator, Optional

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.ai_connector import (
    check_ollama,
    check_openrouter,
    generate,
    list_ollama_models,
)
from backend.config import settings
from backend.database import (
    execute_query,
    fetch_rows,
    get_row_count,
    get_schema,
    get_schema_ddl,
)
from backend.examples import generate_examples
from backend.rag import build_index, get_index_stats, index_exists
from backend.security import (
    require_api_access,
    token_required,
    validate_startup_config,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_startup_config()  # refuses to start if exposed without a token
    print(
        f"[Security] host={settings.host} port={settings.port} "
        f"token auth={'on' if token_required() else 'off (localhost only)'}"
    )
    yield


# App setup. require_api_access guards every /api/* route (see security.py).
app = FastAPI(
    title="AI Database Interface",
    version="1.0.0",
    dependencies=[Depends(require_api_access)],
    lifespan=lifespan,
)

# The UI is served by this same app (same origin), so CORS only matters for
# other origins you explicitly list in CORS_ORIGINS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

# Serve static assets (css, js) from the frontend folder
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# Chat request and response models, configured from within the GUI
class ChatRequest(BaseModel):
    query: str = Field(max_length=settings.chat_max_query_chars)
    # Loosely typed on purpose (extra roles/keys are ignored downstream); the
    # list is trimmed and clipped in _chat_stream before it reaches the LLM.
    history: Optional[list[dict]] = Field(default=[], max_length=500)
    provider: Optional[str] = Field(default=None, max_length=32)
    model: Optional[str] = Field(default=None, max_length=200)
    openrouter_key: Optional[str] = Field(default=None, max_length=512)
    top_k: Optional[int] = Field(default=None, ge=1, le=50)


class SqlRequest(BaseModel):
    sql: str = Field(max_length=10_000)


class BuildIndexRequest(BaseModel):
    force: bool = False


class ModelsRequest(BaseModel):
    provider: str = Field(max_length=32)
    openrouter_key: Optional[str] = Field(default=None, max_length=512)


# Frontend serving
@app.get("/")
async def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse(
        {"message": "Frontend not found — place index.html in frontend/"}
    )


# Public: tells the UI whether it must ask for an access token
@app.get("/api/auth")
async def auth_info():
    return {"required": token_required()}


# Status / health displaying -> Database reachable, index state, and config summary
@app.get("/api/status")
async def status():
    try:
        row_counts = {table: get_row_count(table) for table in get_schema()}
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


# Suggested questions for the welcome screen, generated from the live schema
@app.get("/api/examples")
async def examples():
    try:
        return generate_examples()
    except Exception:
        return {"examples": [], "sql_example": "SELECT 1;"}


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

        try:
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return await loop.run_in_executor(
                    pool,
                    lambda: build_index(progress_callback=sync_progress),
                )
        finally:
            # Always release the reader loop below, even if the build failed
            await progress_queue.put(None)

    build_task = asyncio.create_task(run_build())

    # Stream progress messages as they arrive
    while True:
        msg = await progress_queue.get()
        if msg is None:
            break
        yield f"data: {json.dumps({'type': 'progress', 'message': msg})}\n\n"

    try:
        summary = await build_task
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        return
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
def _bounded_history(history: Optional[list[dict]]) -> list[dict]:
    """Keep only the most recent messages, each clipped, to bound prompt size."""
    limit = settings.chat_max_message_chars
    recent = (history or [])[-settings.chat_history_messages :]
    return [
        {**turn, "content": str(turn.get("content", ""))[:limit]}
        for turn in recent
        if isinstance(turn, dict)
    ]


async def _chat_stream(req: ChatRequest) -> AsyncIterator[str]:

    # SSE generator that wraps ai_connector.generate()
    async for event in generate(
        user_query=req.query,
        history=_bounded_history(req.history),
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
async def get_table_preview(
    table_name: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):

    # Return a preview of rows from a table.
    schema = get_schema()
    if table_name not in schema:
        raise HTTPException(404, f"Table '{table_name}' not found")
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


# main -> Run the app server (HOST/PORT from settings; localhost:8000 by default)
if __name__ == "__main__":
    import sys

    import uvicorn

    # Fail fast and exit. (The same check also runs in the app's lifespan, but with
    # reload on, uvicorn's supervisor process would otherwise keep running.)
    try:
        validate_startup_config()
    except RuntimeError as e:
        sys.exit(f"ERROR: {e}")

    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
