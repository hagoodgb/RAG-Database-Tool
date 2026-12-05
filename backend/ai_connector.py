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
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import httpx

from backend.config import settings
from backend.database import (
    execute_query,
    get_row_count,
    get_schema,
    get_schema_ddl,
    quote_ident,
)
from backend.rag import build_context_block, retrieve

# Text-to-SQL prompt (non-streaming, fast call)
TEXT_TO_SQL_PROMPT = """You are a SQL expert. Given a SQLite database schema and a user question, write a single SQL query that answers the question.

DATABASE SCHEMA:
{schema}

RULES:
- Output ONLY the raw SQL query. No explanation, no markdown, no backticks, no preamble.
- Read-only: the query must be a SELECT (it may start with a WITH clause). Never write INSERT, UPDATE, DELETE, DROP, or any mutating SQL.
- Use only table and column names that appear in the schema above, written exactly as they appear there. A name shown in double quotes (because it contains a space or is a reserved word) must keep its double quotes in your query.
- Use JOINs freely to connect tables when the question requires data from multiple tables. Use the FOREIGN KEY lines in the schema to decide how tables join.
- Where a column lists its possible values as [values: ...], use exactly those spellings.
- When filtering on a text value, prefer LIKE with wildcards (e.g. column LIKE '%value%', which is case-insensitive) unless an exact match is clearly intended.
- When asked about "different" or "distinct" things, or about how many of something are linked to another, use COUNT(DISTINCT ...) so repeated links are not double-counted.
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
2. The VERIFIED SQL RESULTS section is AUTHORITATIVE — it comes from direct database queries. Always prefer it for facts, counts, lists, and enumerations. If a result is marked TRUNCATED it is only a sample: do not treat it as the complete data, and say the list may be incomplete unless another result covers it.
3. If the answer is genuinely not in the data provided, say: "I don't have that information in the database."
4. Never hallucinate names, dates, values, or any other data.
5. When you answer, briefly note which source you used (e.g. "from the SQL results" or "from Source 2").
6. You may reason over the data (count, compare, rank) but only using values explicitly present.
7. If the question is ambiguous, ask for clarification rather than guessing.
8. Keep answers concise and factual.
9. Earlier messages in this conversation were answered from their own data lookups, which are NOT repeated below. Never repeat, re-verify, doubt or retract them. Answer only the current question, using the data below.
10. FORMATTING: Write in plain prose. No markdown — no asterisks, no bold, no bullet points, no headers, no backticks. Use natural sentences. For lists, use a simple numbered format (1. 2. 3.) or comma-separated inline text. Never wrap words in ** or *.

{sql_results}{context}"""


# ---------------------------------------------------------------------------
# Keyword grounding  (schema-agnostic)
#
# Cheap, no-LLM grounding: if the question mentions a table by name, that table's
# rows are injected as verified facts. A *column*-name match alone is weaker
# evidence (columns like "name" or "year" appear everywhere), so it only counts
# when the question also contains a specific cue such as a superlative or a year.
# Anything harder (joins, aggregates) is left to Text-to-SQL.
#
# Output is bounded by GROUNDING_MAX_TABLES / _ROWS / _CHARS so a large table can't
# flood the prompt, and truncated tables are labelled as such.
# ---------------------------------------------------------------------------

# Domain-neutral cues that make a column-only match worth grounding: superlatives,
# aggregation/comparison wording, and any four-digit year.
_COLUMN_MATCH_TRIGGERS: list[re.Pattern] = [
    re.compile(
        r"\b(most|least|highest|lowest|longest|shortest|oldest|newest|first|last|"
        r"top|bottom|best|worst|biggest|smallest|largest|fewest|maximum|minimum)\b",
        re.I,
    ),
    re.compile(
        r"\b(average|avg|total|sum|count|number of|between|before|after|since|"
        r"more than|less than|fewer|greater|at least|at most|above|below)\b",
        re.I,
    ),
    re.compile(r"\b(19|20)\d{2}\b"),  # any year mention
]

_TABLE_MATCH_SCORE = 10  # a table-name match always outranks column-only matches


def _name_regex(name: str) -> re.Pattern:
    """
    Word-bounded, case-insensitive regex for a table/column name. "_" and spaces
    are interchangeable, and the last word may be singular or plural
    ("items" also matches "item").
    """
    words = [w for w in re.split(r"[_\s]+", name.strip()) if w] or [name]
    last = words[-1]
    stem = last[:-1] if len(last) > 3 and last.lower().endswith("s") else last
    parts = [re.escape(w) for w in words[:-1]] + [re.escape(stem) + "s?"]
    return re.compile(r"\b" + r"[ _]+".join(parts) + r"\b", re.I)


def _select_grounding_tables(user_query: str) -> list[tuple[str, list[str]]]:
    """Pick up to GROUNDING_MAX_TABLES (table, columns) pairs relevant to the question."""
    column_cue = any(p.search(user_query) for p in _COLUMN_MATCH_TRIGGERS)
    scored: list[tuple[int, int, str, list[str]]] = []

    for order, (table, col_defs) in enumerate(get_schema().items()):
        cols = [c["name"] for c in col_defs]
        table_hit = bool(_name_regex(table).search(user_query))
        col_hits = sum(
            1
            for c in cols
            if len(c) >= 3 and c.lower() != "id" and _name_regex(c).search(user_query)
        )
        if table_hit or (column_cue and col_hits):
            score = (_TABLE_MATCH_SCORE if table_hit else 0) + col_hits
            scored.append((score, order, table, cols))

    scored.sort(key=lambda t: (-t[0], t[1]))  # best first; schema order breaks ties
    return [(t, cols) for _, _, t, cols in scored[: settings.grounding_max_tables]]


# Run grounding queries for the tables the question mentions
def _get_sql_grounding(user_query: str) -> str:
    blocks: list[str] = []
    budget = settings.grounding_max_chars

    for table, cols in _select_grounding_tables(user_query):
        if budget < 200:  # no room left for even a header and a row
            break

        sql = (
            f"SELECT {', '.join(quote_ident(c) for c in cols)} "
            f"FROM {quote_ident(table)} LIMIT {settings.grounding_max_rows}"
        )
        result = execute_query(sql)
        if "error" in result or not result.get("rows"):
            continue

        rows = result["rows"]
        total = get_row_count(table)

        body: list[str] = []
        for row in rows:
            line = "  " + " | ".join(str(v) if v is not None else "NULL" for v in row)
            if len(line) + 1 > budget:
                break
            body.append(line)
            budget -= len(line) + 1

        if len(body) < total:
            rows_header = (
                f"Rows ({len(body)} of {total} shown — TRUNCATED: this is only a "
                "sample, NOT the complete table):"
            )
        else:
            rows_header = f"Rows ({total} total):"

        blocks.append(
            "\n".join(
                [f"SQL: {sql}", f"Columns: {', '.join(result['columns'])}", rows_header]
                + body
            )
        )

    if not blocks:
        return ""
    header = (
        "=== VERIFIED SQL RESULTS (authoritative — from direct database queries) ===\n"
    )
    footer = "\n=== END OF SQL RESULTS ===\n\n"
    return header + "\n\n---\n\n".join(blocks) + footer


# Token / cost accounting
@dataclass
class Usage:
    """
    Token counts and cost for everything one question sent to the LLM.

    Numbers are exactly what the provider reported; nothing is estimated and no
    price table is kept. A provider that reports no usage (or no cost, like a local
    Ollama model) leaves that part as "not reported" instead of a made-up zero.
    """

    calls: int = 0  # LLM requests that completed (a failed request has no usage)
    reported_calls: int = 0  # how many of them came back with a usage block
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0  # already included in completion_tokens
    cost: Optional[float] = None  # provider-reported charge (OpenRouter: credits)

    def add(self, raw: Optional[dict]) -> None:
        """Record one request's `usage` object (None if the provider sent none)."""
        self.calls += 1
        if not isinstance(raw, dict):
            return
        self.reported_calls += 1
        self.prompt_tokens += int(raw.get("prompt_tokens") or 0)
        self.completion_tokens += int(raw.get("completion_tokens") or 0)
        details = raw.get("completion_tokens_details") or {}
        self.reasoning_tokens += int(details.get("reasoning_tokens") or 0)
        cost = raw.get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            self.cost = (self.cost or 0.0) + float(cost)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_event(self) -> dict:
        return {
            "type": "usage",
            "calls": self.calls,
            "reported_calls": self.reported_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost": self.cost,
        }

    def summary(self) -> str:
        if not self.reported_calls:
            return f"{self.calls} call(s), provider reported no usage"
        cost = "not reported" if self.cost is None else f"{self.cost:.6f}"
        partial = (
            f" ({self.calls - self.reported_calls} of {self.calls} calls reported nothing)"
            if self.reported_calls < self.calls
            else ""
        )
        return (
            f"{self.calls} call(s), {self.prompt_tokens} prompt + "
            f"{self.completion_tokens} completion tokens "
            f"(incl. {self.reasoning_tokens} reasoning), cost {cost}{partial}"
        )


# Text-to-SQL  (LLM writes the JOIN query)
@dataclass
class TextToSqlOutcome:
    """What happened in the Text-to-SQL step (also reported to the UI)."""

    block: str = ""  # formatted result for the answer prompt; "" if nothing usable
    sql: Optional[str] = None  # the last query that was run
    rows: Optional[int] = None  # rows it returned
    error: Optional[str] = None  # why there is no usable result (None on success)
    attempts: int = 0
    not_applicable: bool = False  # the model answered NONE (e.g. small talk)
    attempt_log: list = field(default_factory=list)  # what went wrong on each try
    usage: Usage = field(default_factory=Usage)  # tokens/cost of this step's LLM calls


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCED = re.compile(r"```(?:sql|sqlite)?[ \t]*\n?(.*?)```", re.S | re.I)
_SQL_START = re.compile(r"^[ \t]*(?:with|select)\b", re.I | re.M)


def _first_statement(text: str) -> str:
    """Cut at the first ';' that is not inside a quoted string."""
    quote = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ";":
            return text[:i]
    return text


def _extract_sql(raw: str) -> Optional[str]:
    """
    Pull one SELECT/WITH statement out of an LLM reply. Models routinely wrap the
    SQL in prose, markdown fences, comments or <think> blocks even when told not to.
    Returns None if the reply contains no SQL.
    """
    text = _THINK_BLOCK.sub("", raw)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S | re.I)  # stray closing tag

    for block in _FENCED.findall(text):  # prefer a fenced block that holds SQL
        if _SQL_START.search(block):
            text = block
            break
    else:
        text = text.replace("```sql", "").replace("```", "")

    m = _SQL_START.search(text)  # skips leading prose and "-- comment" lines
    if not m:
        return None
    sql = _first_statement(text[m.start():]).strip()
    return sql or None


def _format_sql_block(sql: str, result: dict) -> str:
    lines = [
        "=== TEXT-TO-SQL RESULT (LLM-generated query, verified against database) ===",
        f"Query: {sql}",
        f"Columns: {', '.join(result['columns'])}",
        f"Rows ({len(result['rows'])} total):",
    ]
    for row in result["rows"]:
        lines.append(
            "  " + " | ".join(str(v) if v is not None else "NULL" for v in row)
        )
    lines.append("=== END OF TEXT-TO-SQL RESULT ===\n")
    return "\n".join(lines)


async def _chat_once(
    client: httpx.AsyncClient,
    base_url: str,
    headers: dict,
    payload: dict,
    usage: Optional[Usage] = None,
) -> tuple[str, Optional[str]]:
    """One non-streaming completion -> (text, finish_reason). Tokens/cost go to `usage`."""
    resp = await client.post(
        f"{base_url}/chat/completions", headers=headers, json=payload
    )
    resp.raise_for_status()
    body = resp.json()
    if usage is not None:
        usage.add(body.get("usage"))
    choice = body["choices"][0]
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):  # some APIs return a list of content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return (content or ""), choice.get("finish_reason")


async def _run_text_to_sql(
    user_query: str,
    base_url: str,
    model: str,
    headers: dict,
    timeout: Optional[float] = None,
    extra_payload: Optional[dict] = None,
) -> TextToSqlOutcome:
    """
    Ask the LLM to write a SQL query for the user's question and run it.

    If the query fails, or returns nothing, the model is shown exactly what went
    wrong and gets another try (up to TEXT_TO_SQL_ATTEMPTS in total). A reply that
    was cut off at the token limit is never run; it is retried with double the
    budget. Always returns an outcome describing every attempt; it never raises for
    LLM/SQL problems.
    """
    messages = [
        {
            "role": "user",
            "content": TEXT_TO_SQL_PROMPT.format(
                schema=get_schema_ddl(with_values=True), question=user_query
            ),
        }
    ]
    out = TextToSqlOutcome()
    budget = settings.text_to_sql_max_tokens
    attempts = settings.text_to_sql_attempts

    def problem(attempt: int, text: str) -> None:
        out.error = text
        out.attempt_log.append(f"Attempt {attempt}: {text}")
        print(f"[Text-to-SQL] Attempt {attempt} failed: {text}")

    async with httpx.AsyncClient(
        timeout=timeout or settings.text_to_sql_timeout_seconds
    ) as client:
        for attempt in range(1, attempts + 1):
            out.attempts = attempt
            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.0,  # deterministic for SQL generation
                "max_tokens": budget,
                "stream": False,
                **(extra_payload or {}),
            }
            try:
                raw, finish = await _chat_once(client, base_url, headers, payload, out.usage)
            except httpx.HTTPStatusError as e:
                problem(attempt, f"LLM request failed: HTTP {e.response.status_code}: {e.response.text[:150]}")
                break
            except Exception as e:
                problem(attempt, f"LLM request failed: {type(e).__name__}: {e}")
                break

            visible = _THINK_BLOCK.sub("", raw).strip()
            print(f"[Text-to-SQL] Attempt {attempt}: finish={finish}, reply={len(raw)} chars")

            # Cut off at the token limit (thinking models share the budget with their
            # reasoning). Never run half a query; retry once with a bigger budget.
            if finish == "length" or not visible:
                what = (
                    "the reply was cut off at the token limit"
                    if visible
                    else "the model returned no text"
                    + (" (token limit hit, probably while 'thinking')" if finish == "length" else "")
                )
                problem(
                    attempt,
                    f"{what} (max_tokens={budget}; raise TEXT_TO_SQL_MAX_TOKENS, set "
                    "TEXT_TO_SQL_REASONING_EFFORT, or use a non-reasoning model)",
                )
                if finish == "length" and attempt < attempts:
                    budget = min(budget * 2, 8192)
                    continue
                break

            if visible.strip("` \n").upper() == "NONE":
                out.not_applicable, out.error = True, None
                break

            sql = _extract_sql(raw)
            if sql is None:
                out.sql, out.rows = None, None
                problem(attempt, "the model's reply contained no SQL query")
                feedback = (
                    "Your reply did not contain a SQL query. Reply with ONLY one SQL "
                    "SELECT statement, or NONE if the question cannot be answered with SQL."
                )
            else:
                out.sql = sql
                print(f"[Text-to-SQL] Attempt {attempt} SQL: {sql[:200]}")
                result = execute_query(sql)
                if "error" in result:
                    out.rows = None
                    problem(attempt, f"the query failed: {result['error']}")
                    feedback = (
                        f"That query failed with: {result['error']}\n"
                        "Fix it. Reply with ONLY the corrected SQL query."
                    )
                elif not result["rows"]:
                    out.rows = 0
                    problem(attempt, "the query ran but returned no rows")
                    feedback = (
                        "That query ran but returned no rows. Check the table and column "
                        "names, the join conditions, and the exact spelling/case of text "
                        "values (prefer LIKE '%value%'). Reply with ONLY a corrected SQL "
                        "query, or repeat the same one if you are sure it is right."
                    )
                else:
                    out.rows, out.error = len(result["rows"]), None
                    out.block = _format_sql_block(sql, result)
                    break

            if attempt < attempts:  # set up the retry
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": feedback},
                ]

    if out.error:
        print(f"[Text-to-SQL] No usable result after {out.attempts} attempt(s): {out.error}")
    return out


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
    usage: Optional[Usage] = None,
) -> AsyncIterator[str]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "stream": True,
        # Ask for a final usage chunk. OpenRouter always sends one (and ignores this);
        # OpenAI-compatible servers such as Ollama only send it when asked.
        "stream_options": {"include_usage": True},
    }
    seen_usage = None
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
                    if isinstance(data.get("usage"), dict):
                        seen_usage = data["usage"]  # arrives on the last chunk
                    delta = data["choices"][0]["delta"]
                    text = delta.get("content", "")
                    if text:
                        yield text
                except (json.JSONDecodeError, KeyError, IndexError, AttributeError):
                    continue
    if usage is not None:
        usage.add(seen_usage)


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
      {"type": "sql",     "query": ..., "rows": ..., "error": ...} — Text-to-SQL outcome
      {"type": "context", "chunks":  [...]}   — RAG chunks retrieved
      {"type": "token",   "text":    "..."}   — streamed answer token
      {"type": "usage",   "prompt_tokens": ..., "completion_tokens": ..., "cost": ...}
                                                 — tokens/cost for the whole question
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

    # Text-to-SQL (async LLM call + DB execution, with one retry on failure)
    yield {"type": "status", "message": "Generating targeted SQL query…"}
    try:
        t2s = await _run_text_to_sql(
            user_query=user_query,
            base_url=base_url,
            model=active_model,
            headers=req_headers,
            extra_payload=(
                {"reasoning": {"effort": settings.text_to_sql_reasoning_effort}}
                if active_provider == "openrouter" and settings.text_to_sql_reasoning_effort
                else None
            ),
        )
    except Exception as e:  # defensive: the step must never take the chat down
        print(f"[Text-to-SQL] Skipped due to error: {e}")
        t2s = TextToSqlOutcome(error=f"unexpected error: {e}")

    # Tell the UI what happened so a failure is visible, not silent
    yield {
        "type": "sql",
        "query": t2s.sql,
        "rows": t2s.rows,
        "attempts": t2s.attempts,
        "error": t2s.error,
        "not_applicable": t2s.not_applicable,
        "attempt_log": t2s.attempt_log,
    }

    usage = t2s.usage  # the answer call below is added to the same running total

    # Combine both SQL result blocks
    combined_sql = (keyword_sql or "") + t2s.block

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
            usage=usage,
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

    print(f"[Usage] {usage.summary()}")
    yield usage.as_event()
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
