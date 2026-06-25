"""
AI Connector: Unified interface for Ollama (local) and OpenRouter (API).

Pipeline per query:
  1. Keyword-based SQL grounding  (fast, catches simple filter queries)
  2. Text-to-SQL                  (LLM writes a JOIN query, we execute it)
  3. RAG semantic retrieval       (vector chunks for narrative context)
  4. Answer generation            (streaming, grounded in 1+2+3)
"""

import json
import re
from typing import AsyncIterator, Optional

import httpx

from backend.config import settings
from backend.database import execute_query, get_schema, get_schema_ddl
from backend.rag import build_context_block, retrieve

# Text-to-SQL prompt (non-streaming, fast call)
TEXT_TO_SQL_PROMPT = """You are a SQL expert. Given a SQLite database schema and a user question, write a single SQL SELECT query that answers the question.

DATABASE SCHEMA:
{schema}

RULES:
- Output ONLY the raw SQL query. No explanation, no markdown, no backticks, no preamble.
- Use only SELECT statements. Never write INSERT, UPDATE, DELETE, DROP, or any mutating SQL.
- Use JOINs freely to connect tables when the question requires data from multiple tables.
- If the question cannot be answered with a SQL query (e.g. it is conversational), output exactly: NONE
- Prefer to return human-readable names over raw IDs.
- Always add ORDER BY where it would make the result clearer.
- Limit results to 200 rows maximum.

USER QUESTION: {question}

SQL QUERY:"""


#  Answer generation prompt (streaming)
SYSTEM_PROMPT_TEMPLATE = """You are a precise database assistant. You answer questions about a database.

DATABASE SCHEMA:
{schema}

STRICT RULES:
1. ONLY use information present in the VERIFIED SQL RESULTS and RETRIEVED CONTEXT below. Never invent, infer, or assume facts not explicitly stated there.
2. The VERIFIED SQL RESULTS section is AUTHORITATIVE — it comes from direct database queries. Always prefer it for facts, counts, lists, and enumerations.
3. If the answer is genuinely not in the data provided, say: "I don't have that information in the database."
4. Never hallucinate names, dates, values, or any other data.
5. When you answer, briefly note which source you used (e.g. "from the SQL results" or "from Source 2").
6. You may reason over the data (count, compare, rank) but only using values explicitly present.
7. If the question is ambiguous, ask for clarification rather than guessing.
8. Keep answers concise and factual.
9. FORMATTING: Write in plain prose. No markdown — no asterisks, no bold, no bullet points, no headers, no backticks. Use natural sentences. For lists, use a simple numbered format (1. 2. 3.) or comma-separated inline text. Never wrap words in ** or *.

{sql_results}{context}"""


# ---------------------------------------------------------------------------
# Generic keyword grounding  (schema-agnostic)
#
# Instead of hardcoded SQL per keyword, we generate "dump all rows" queries
# for each table at runtime, triggered by keywords that match the table name
# or its column names. Works with any schema — no table names hardcoded.
#
# For complex joins, Text-to-SQL handles it dynamically.
# ---------------------------------------------------------------------------

# Generic keywords that suggest the user wants enumeration/filter results
# These trigger a full-table dump for every table whose name or columns contain related terms -> Schema-agnostic
_GENERIC_TRIGGER_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(list|all|every|show|give|tell|what|which|how many|count)\b", re.I),
    re.compile(
        r"\b(most|least|highest|lowest|longest|shortest|oldest|newest|first|last|top|bottom)\b",
        re.I,
    ),
    re.compile(r"\b(won|win|winner|award|prize|nominated|nomination)\b", re.I),
    re.compile(
        r"\b(from|origin|made in|based in|country|language|nationality)\b", re.I
    ),
    re.compile(r"\b(19|20)\d{2}\b", re.I),  # any year mention
]

# Cached at first call so schema is only read once per process lifetime.
_grounding_cache: dict = {}


def _build_grounding_queries() -> list[tuple[re.Pattern, str]]:
    """
    Introspect the live schema and build one full-table SELECT per table.
    Returns [(pattern, sql), ...] where pattern matches the table name or
    any of its column names as keywords.

    Generated at startup / first use so it always reflects the current DB.
    """
    if _grounding_cache.get("rules") is not None:
        return _grounding_cache["rules"]

    schema = get_schema()  # {table: [{name, type, pk, notnull}, ...]}
    rules: list[tuple[re.Pattern, str]] = []

    for table, col_defs in schema.items():
        cols = [c["name"] for c in col_defs]

        # Pattern: match table name OR any column name as a word boundary
        terms = [re.escape(table)] + [re.escape(c) for c in cols]
        pattern = re.compile(r"\b(" + "|".join(terms) + r")\b", re.I)

        # Simple full-table SELECT — no joins, always safe for any schema
        col_list = ", ".join(cols)
        sql = f"SELECT {col_list} FROM {table} LIMIT 500"

        rules.append((pattern, sql))

    _grounding_cache["rules"] = rules
    return rules


# Check triggers for generic patterns, run matching full-table queries for any tables whose names/columns are relevant
def _get_sql_grounding(user_query: str) -> str:
    # First, check whether the query is requesting factual enumeration
    is_factual = any(p.search(user_query) for p in _GENERIC_TRIGGER_PATTERNS)
    if not is_factual:
        return ""

    rules = _build_grounding_queries()
    seen_sqls: set[str] = set()
    blocks: list[str] = []

    for pattern, sql in rules:
        if pattern.search(user_query) and sql not in seen_sqls:
            seen_sqls.add(sql)
            result = execute_query(sql)
            if "error" in result or not result.get("rows"):
                continue
            cols = result["columns"]
            rows = result["rows"]
            lines = [
                f"SQL: {sql}",
                f"Columns: {', '.join(cols)}",
                f"Rows ({len(rows)} total):",
            ]
            for row in rows:
                lines.append(
                    "  " + " | ".join(str(v) if v is not None else "NULL" for v in row)
                )
            blocks.append("\n".join(lines))

    if not blocks:
        return ""
    header = (
        "=== VERIFIED SQL RESULTS (authoritative — from direct database queries) ===\n"
    )
    footer = "\n=== END OF SQL RESULTS ===\n\n"
    return header + "\n\n---\n\n".join(blocks) + footer


# Text-to-SQL  (LLM writes the JOIN query)
async def _run_text_to_sql(
    user_query: str,
    base_url: str,
    model: str,
    headers: dict,
    timeout: float = 30.0,
) -> str:
    """
    Ask the LLM to write a SQL query for the user's question, execute it,
    and return a formatted result block (or empty string on failure/NONE).

    This is a non-streaming call — we need the full SQL before we can run it.
    Uses a low temperature for deterministic output.
    """
    schema = get_schema_ddl()
    sql_prompt = TEXT_TO_SQL_PROMPT.format(schema=schema, question=user_query)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": sql_prompt}],
        "temperature": 0.0,  # deterministic for SQL generation
        "max_tokens": 256,
        "stream": False,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            raw_sql = data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[Text-to-SQL] Generation failed: {e}")
        return ""

    # Strip any accidental markdown fences the model added for easier readability of outputs
    raw_sql = re.sub(r"^```(?:sql)?\s*", "", raw_sql, flags=re.I)
    raw_sql = re.sub(r"\s*```$", "", raw_sql)
    raw_sql = raw_sql.strip()

    if not raw_sql or raw_sql.upper() == "NONE":
        return ""

    # Safety: only allow SELECT
    first_word = raw_sql.split()[0].upper() if raw_sql.split() else ""
    if first_word != "SELECT":
        print(f"[Text-to-SQL] Rejected non-SELECT query: {raw_sql[:80]}")
        return ""

    print(f"[Text-to-SQL] Executing: {raw_sql[:120]}")
    result = execute_query(raw_sql)

    if "error" in result:
        print(f"[Text-to-SQL] Query error: {result['error']}")
        return ""

    if not result.get("rows"):
        return ""

    cols = result["columns"]
    rows = result["rows"]
    lines = [
        "=== TEXT-TO-SQL RESULT (LLM-generated query, verified against database) ===",
        f"Query: {raw_sql}",
        f"Columns: {', '.join(cols)}",
        f"Rows ({len(rows)} total):",
    ]
    for row in rows:
        lines.append(
            "  " + " | ".join(str(v) if v is not None else "NULL" for v in row)
        )
    lines.append("=== END OF TEXT-TO-SQL RESULT ===\n")
    return "\n".join(lines)


# Prompt assembly -> Assemble final system prompt from SQL results and RAG chunks
def build_prompt(
    user_query: str,
    sql_results: str = "",
    top_k: Optional[int] = None,
) -> tuple[str, list[dict]]:
    chunks = retrieve(user_query, top_k=top_k)
    context = build_context_block(chunks)
    schema = get_schema_ddl()

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        schema=schema,
        sql_results=sql_results + "\n" if sql_results else "",
        context=context,
    )
    return system_prompt, chunks


# Model listing
async def list_ollama_models() -> list[dict]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return [
                {"id": m["name"], "name": m["name"]} for m in data.get("models", [])
            ]
    except httpx.ConnectError:
        return []
    except Exception as e:
        return [{"id": "error", "name": f"Ollama error: {e}"}]


async def list_openrouter_models(api_key: str) -> list[dict]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{settings.openrouter_base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            resp.raise_for_status()
            data = resp.json()
            models = []
            for m in data.get("data", []):
                models.append(
                    {
                        "id": m["id"],
                        "name": m.get("name", m["id"]),
                        "context_len": m.get("context_length", "?"),
                        "free": m["id"].endswith(":free"),
                    }
                )
            models.sort(key=lambda x: (not x["free"], x["name"].lower()))
            return models
    except httpx.ConnectError:
        return []
    except Exception as e:
        return [{"id": "error", "name": f"OpenRouter error: {e}"}]


# Core streaming generator
async def _stream_openai_compat(
    base_url: str,
    model: str,
    messages: list[dict],
    headers: dict,
    timeout: float = 120.0,
) -> AsyncIterator[str]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers=headers,
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    delta = data["choices"][0]["delta"]
                    text = delta.get("content", "")
                    if text:
                        yield text
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue


# Public generate()
async def generate(
    user_query: str,
    history: Optional[list[dict]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    openrouter_key: Optional[str] = None,
    top_k: Optional[int] = None,
) -> AsyncIterator[dict]:
    """
    Full pipeline: keyword grounding → text-to-SQL → RAG → streaming answer.

    Yields:
      {"type": "status",  "message": "..."}   — progress updates during SQL steps
      {"type": "context", "chunks":  [...]}   — RAG chunks retrieved
      {"type": "token",   "text":    "..."}   — streamed answer token
      {"type": "error",   "message": "..."}   — on failure
      {"type": "done"}
    """
    active_provider = provider or settings.ai_provider

    # Resolve model + connection details once
    if active_provider == "ollama":
        active_model = model or settings.ollama_default_model
        base_url = f"{settings.ollama_base_url}/v1"
        req_headers = {"Content-Type": "application/json"}
    elif active_provider == "openrouter":
        key = openrouter_key or settings.openrouter_api_key
        if not key:
            yield {"type": "error", "message": "No OpenRouter API key provided."}
            return
        active_model = model or settings.openrouter_default_model
        base_url = settings.openrouter_base_url
        req_headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/local/ai-db-interface",
            "X-Title": "AI Database Interface",
        }
    else:
        yield {"type": "error", "message": f"Unknown provider: {active_provider}"}
        return

    # Step 1: Keyword SQL grounding (synchronous, fast)
    yield {"type": "status", "message": "Running SQL grounding…"}
    keyword_sql = _get_sql_grounding(user_query)

    # Text-to-SQL (async LLM call + DB execution)
    yield {"type": "status", "message": "Generating targeted SQL query…"}
    try:
        text_to_sql_result = await _run_text_to_sql(
            user_query=user_query,
            base_url=base_url,
            model=active_model,
            headers=req_headers,
        )
    except Exception as e:
        print(f"[Text-to-SQL] Skipped due to error: {e}")
        text_to_sql_result = ""

    # Combine both SQL result blocks
    combined_sql = ""
    if keyword_sql:
        combined_sql += keyword_sql
    if text_to_sql_result:
        combined_sql += text_to_sql_result

    # RAG retrieval + prompt assembly
    yield {"type": "status", "message": "Retrieving semantic context…"}
    try:
        system_prompt, chunks = build_prompt(
            user_query=user_query,
            sql_results=combined_sql,
            top_k=top_k,
        )
        yield {"type": "context", "chunks": chunks}
    except RuntimeError as e:
        yield {"type": "error", "message": f"RAG error: {e}"}
        return

    # Build message list
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if history:
        for turn in history:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_query})

    # Stream the answer
    try:
        async for text in _stream_openai_compat(
            base_url=base_url,
            model=active_model,
            messages=messages,
            headers=req_headers,
        ):
            yield {"type": "token", "text": text}

    except httpx.ConnectError:
        msg = (
            f"Cannot connect to Ollama at {settings.ollama_base_url}. Run: ollama serve"
            if active_provider == "ollama"
            else "Connection error reaching OpenRouter."
        )
        yield {"type": "error", "message": msg}
        return
    except httpx.HTTPStatusError as e:
        yield {
            "type": "error",
            "message": f"HTTP {e.response.status_code}: {e.response.text[:200]}",
        }
        return
    except Exception as e:
        yield {"type": "error", "message": f"Unexpected error: {e}"}
        return

    yield {"type": "done"}


# Connection health checks
async def check_ollama() -> dict:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
            models = await list_ollama_models()
            return {
                "connected": True,
                "url": settings.ollama_base_url,
                "models": models,
            }
    except httpx.ConnectError:
        return {
            "connected": False,
            "url": settings.ollama_base_url,
            "error": "Ollama is not running. Start it with: ollama serve",
        }
    except Exception as e:
        return {"connected": False, "error": str(e)}


async def check_openrouter(api_key: str) -> dict:
    if not api_key:
        return {"connected": False, "error": "No API key provided."}
    try:
        models = await list_openrouter_models(api_key)
        if models and models[0].get("id") == "error":
            return {"connected": False, "error": models[0]["name"]}
        return {"connected": True, "models": models, "count": len(models)}
    except Exception as e:
        return {"connected": False, "error": str(e)}
