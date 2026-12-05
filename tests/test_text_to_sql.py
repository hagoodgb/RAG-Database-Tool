"""
Text-to-SQL step: SQL extraction from messy LLM replies, retry-with-feedback,
failure reporting, and how generate() surfaces the outcome.

The LLM is replaced by a scripted fake, so no network or API key is involved.
"""

import asyncio
import sqlite3

import httpx
import pytest

from backend import ai_connector as ac
from backend.config import settings
from fakes import FakeLLM

GOOD_SQL = "SELECT title FROM films WHERE year < 1960"


def run_t2s(question="old films?"):
    return asyncio.run(ac._run_text_to_sql(question, "http://llm", "m", {}))


# --- extracting SQL from replies -------------------------------------------------------

@pytest.mark.parametrize(
    "reply, expected",
    [
        (GOOD_SQL, GOOD_SQL),
        (GOOD_SQL + ";", GOOD_SQL),
        (f"```sql\n{GOOD_SQL}\n```", GOOD_SQL),
        (f"```SQL\n{GOOD_SQL};\n```", GOOD_SQL),
        (f"```\n{GOOD_SQL}\n```", GOOD_SQL),
        (f"Here is the query:\n```sql\n{GOOD_SQL}\n```\nIt filters by year.", GOOD_SQL),
        (f"Sure! The query is:\n{GOOD_SQL}", GOOD_SQL),
        (f"-- old films\n{GOOD_SQL}", GOOD_SQL),
        (f"<think>I need the films table</think>\n{GOOD_SQL}", GOOD_SQL),
        (f"reasoning that never opened a tag</think>{GOOD_SQL}", GOOD_SQL),
        (f"```sql\n{GOOD_SQL}", GOOD_SQL),  # fence never closed
        (f"{GOOD_SQL}; DROP TABLE films;", GOOD_SQL),  # only the first statement
        ("SELECT 'a;b' AS x", "SELECT 'a;b' AS x"),  # ';' inside a string literal
        ("WITH o AS (SELECT * FROM films) SELECT title FROM o",
         "WITH o AS (SELECT * FROM films) SELECT title FROM o"),
        ("select title\nfrom films\nwhere year < 1960", "select title\nfrom films\nwhere year < 1960"),
        ("I'm not able to write that query.", None),
        ("", None),
        ("NONE", None),
    ],
)
def test_extract_sql(reply, expected):
    assert ac._extract_sql(reply) == expected


# --- outcomes ----------------------------------------------------------------------------

def test_success_on_first_try(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, GOOD_SQL)
    out = run_t2s()
    assert (out.error, out.attempts, out.rows, out.sql) == (None, 1, 1, GOOD_SQL)
    assert "Rashomon" in out.block and "Rows (1 total)" in out.block
    assert len(llm.requests) == 1


@pytest.mark.parametrize(
    "reply",
    [
        f"Here you go:\n{GOOD_SQL}",
        f"```sql\n{GOOD_SQL}\n```\nThis returns old films.",
        "WITH old AS (SELECT * FROM films WHERE year < 1960) SELECT title FROM old",
        f"<think>hmm</think>{GOOD_SQL}",
    ],
)
def test_replies_that_used_to_be_dropped_now_work(db_path, monkeypatch, reply):
    FakeLLM(monkeypatch, reply)
    out = run_t2s()
    assert out.error is None and out.rows == 1 and "Rashomon" in out.block


def test_request_uses_configured_token_budget_and_schema(db_path, monkeypatch):
    monkeypatch.setattr(settings, "text_to_sql_max_tokens", 777)
    llm = FakeLLM(monkeypatch, GOOD_SQL)
    run_t2s("what are old films?")
    sent = llm.requests[0]
    assert sent["max_tokens"] == 777 and sent["temperature"] == 0.0 and sent["stream"] is False
    prompt = sent["messages"][0]["content"]
    assert "TABLE films" in prompt and "what are old films?" in prompt


def test_prompt_shows_awkward_names_quoted_and_tells_the_model_to_keep_the_quotes(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, GOOD_SQL)
    run_t2s()
    prompt = llm.requests[0]["messages"][0]["content"]
    assert 'TABLE "order items" (' in prompt and '  "select" TEXT' in prompt
    assert "keep its double quotes" in prompt


def test_sql_error_is_fed_back_and_fixed(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, "SELECT nope FROM films", GOOD_SQL)
    out = run_t2s()
    assert out.error is None and out.attempts == 2 and out.rows == 1

    retry = llm.requests[1]["messages"]
    assert [m["role"] for m in retry] == ["user", "assistant", "user"]
    assert retry[1]["content"] == "SELECT nope FROM films"
    assert "no such column: nope" in retry[2]["content"]


def test_empty_result_triggers_a_retry(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, "SELECT title FROM films WHERE title = 'rashomon!'", GOOD_SQL)
    out = run_t2s()
    assert out.error is None and out.attempts == 2 and "Rashomon" in out.block
    assert "returned no rows" in llm.requests[1]["messages"][2]["content"]


def test_gives_up_after_the_configured_attempts_and_says_why(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, "SELECT nope FROM films", "SELECT also_nope FROM films")
    out = run_t2s()
    assert out.attempts == 2 and out.block == ""
    assert "no such column: also_nope" in out.error and out.sql == "SELECT also_nope FROM films"
    assert llm.replies == []


def test_attempts_setting_is_respected(db_path, monkeypatch):
    monkeypatch.setattr(settings, "text_to_sql_attempts", 1)
    llm = FakeLLM(monkeypatch, "SELECT nope FROM films")
    out = run_t2s()
    assert out.attempts == 1 and len(llm.requests) == 1 and out.error


def test_zero_rows_after_retries_is_reported_not_called_a_failure_of_the_llm(db_path, monkeypatch):
    FakeLLM(monkeypatch, "SELECT title FROM films WHERE year > 3000", "SELECT title FROM films WHERE year > 3000")
    out = run_t2s()
    assert out.rows == 0 and "no rows" in out.error and out.block == ""


def test_reply_without_sql_gets_a_nudge(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, "I think the answer is probably Rashomon.", GOOD_SQL)
    out = run_t2s()
    assert out.error is None and out.attempts == 2
    assert "did not contain a SQL query" in llm.requests[1]["messages"][2]["content"]


def test_model_saying_none_is_not_an_error(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, "NONE")
    out = run_t2s("hello!")
    assert out.not_applicable and out.error is None and out.block == "" and len(llm.requests) == 1


def test_thinking_model_that_ran_out_of_tokens_is_explained(db_path, monkeypatch):
    monkeypatch.setattr(settings, "text_to_sql_max_tokens", 1000)
    empty = ({"content": "", "reasoning_content": "let me think..."}, "length")
    llm = FakeLLM(monkeypatch, empty, empty)
    out = run_t2s()
    assert "TEXT_TO_SQL_MAX_TOKENS" in out.error and out.block == ""
    assert [r["max_tokens"] for r in llm.requests] == [1000, 2000]  # second try gets double
    assert len(out.attempt_log) == 2 and "max_tokens=1000" in out.attempt_log[0]


def test_null_content_does_not_crash(db_path, monkeypatch):
    # this exact case raised AttributeError ('NoneType' has no attribute 'strip') before
    nothing = ({"content": None, "reasoning": "..."}, "length")
    FakeLLM(monkeypatch, nothing, nothing)
    out = run_t2s()
    # the specific, actionable message, not a swallowed AttributeError
    assert "the model returned no text" in out.error and "TEXT_TO_SQL_MAX_TOKENS" in out.error
    assert "AttributeError" not in out.error and out.block == ""


def test_empty_reply_that_was_not_a_token_limit_is_not_retried(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, ({"content": ""}, "stop"))
    out = run_t2s()
    assert out.error.startswith("the model returned no text")
    assert "probably while 'thinking'" not in out.error  # not a token-limit problem
    assert len(llm.requests) == 1


def test_thinking_model_recovers_when_the_retry_gets_more_tokens(db_path, monkeypatch):
    monkeypatch.setattr(settings, "text_to_sql_max_tokens", 500)
    llm = FakeLLM(monkeypatch, ({"content": ""}, "length"), GOOD_SQL)
    out = run_t2s()
    assert out.error is None and out.rows == 1 and out.attempts == 2
    assert [r["max_tokens"] for r in llm.requests] == [500, 1000]
    # nothing to show the model (it said nothing), so the conversation is unchanged
    assert llm.requests[0]["messages"] == llm.requests[1]["messages"]
    assert out.attempt_log == [out.attempt_log[0]] and "no text" in out.attempt_log[0]


def test_a_cut_off_query_is_never_executed(db_path, monkeypatch):
    """A reply truncated mid-query (the bare `SELECT` seen with GLM) must not be run:
    it would only produce a misleading 'incomplete input' SQL error."""
    monkeypatch.setattr(settings, "text_to_sql_max_tokens", 300)
    llm = FakeLLM(monkeypatch, ("SELECT", "length"), GOOD_SQL)
    out = run_t2s()
    assert out.error is None and out.rows == 1
    assert [r["max_tokens"] for r in llm.requests] == [300, 600]
    assert "cut off at the token limit" in out.attempt_log[0]
    assert "incomplete input" not in " ".join(out.attempt_log)


def test_cut_off_every_time_reports_it_clearly(db_path, monkeypatch):
    FakeLLM(monkeypatch, ("SELECT", "length"), ("SELECT", "length"))
    out = run_t2s()
    assert "cut off at the token limit" in out.error and out.block == ""


def test_token_budget_escalation_is_capped(db_path, monkeypatch):
    monkeypatch.setattr(settings, "text_to_sql_max_tokens", 6000)
    llm = FakeLLM(monkeypatch, ("SELECT", "length"), ("SELECT", "length"))
    run_t2s()
    assert [r["max_tokens"] for r in llm.requests] == [6000, 8192]


def test_every_attempt_is_recorded(db_path, monkeypatch):
    FakeLLM(monkeypatch, "SELECT nope FROM films", "SELECT title FROM films WHERE year > 3000", GOOD_SQL)
    monkeypatch.setattr(settings, "text_to_sql_attempts", 3)
    out = run_t2s()
    assert out.error is None and out.attempts == 3
    assert out.attempt_log[0].startswith("Attempt 1: the query failed: no such column: nope")
    assert out.attempt_log[1] == "Attempt 2: the query ran but returned no rows"


def test_list_style_content_parts_are_supported(db_path, monkeypatch):
    FakeLLM(monkeypatch, ({"content": [{"type": "text", "text": GOOD_SQL}]}, "stop"))
    assert run_t2s().rows == 1


def test_http_errors_are_reported_with_the_status(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, httpx.Response(429, text='{"error": "rate limited"}'))
    out = run_t2s()
    assert "HTTP 429" in out.error and "rate limited" in out.error
    assert len(llm.requests) == 1  # transport problems are not retried


def test_network_errors_are_reported(db_path, monkeypatch):
    FakeLLM(monkeypatch, httpx.ConnectError("refused"))
    assert "ConnectError" in run_t2s().error


def test_llm_written_writes_are_blocked_and_reported(db_path, monkeypatch):
    llm = FakeLLM(monkeypatch, "WITH x AS (SELECT 1) DELETE FROM films", GOOD_SQL)
    out = run_t2s()
    assert out.error is None and out.attempts == 2  # recovered on the retry
    assert "read-only" in llm.requests[1]["messages"][2]["content"].lower()
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM films").fetchone()[0] == 3
    conn.close()


# --- generate() reports the outcome ---------------------------------------------------------

def collect(question="old films?"):
    async def go():
        return [e async for e in ac.generate(user_query=question, provider="ollama", model="m")]
    return asyncio.run(go())


@pytest.fixture
def stubbed_answer_stage(monkeypatch):
    """Skip the vector index and the streamed answer; record the prompt inputs."""
    seen = {}

    def fake_build_prompt(user_query, sql_results="", top_k=None):
        seen["sql_results"] = sql_results
        return "SYSTEM", []

    async def fake_stream(**kwargs):
        yield "ok"

    monkeypatch.setattr(ac, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(ac, "_stream_openai_compat", fake_stream)
    return seen


def test_generate_reports_a_successful_query(db_path, monkeypatch, stubbed_answer_stage):
    FakeLLM(monkeypatch, "SELECT nope FROM films", GOOD_SQL)
    events = collect()
    sql = next(e for e in events if e["type"] == "sql")
    assert sql == {"type": "sql", "query": GOOD_SQL, "rows": 1, "attempts": 2,
                   "error": None, "not_applicable": False,
                   "attempt_log": ["Attempt 1: the query failed: no such column: nope"]}
    assert [e["type"] for e in events if e["type"] != "status"] == ["sql", "context", "token", "usage", "done"]
    assert "TEXT-TO-SQL RESULT" in stubbed_answer_stage["sql_results"]
    assert "Rashomon" in stubbed_answer_stage["sql_results"]


def test_generate_reports_a_failure_and_still_answers(db_path, monkeypatch, stubbed_answer_stage):
    FakeLLM(monkeypatch, httpx.Response(401, text="bad key"))
    events = collect()
    sql = next(e for e in events if e["type"] == "sql")
    assert sql["query"] is None and "HTTP 401" in sql["error"]
    assert events[-1] == {"type": "done"}  # the chat carries on with table lookups + retrieval
    assert "TEXT-TO-SQL RESULT" not in stubbed_answer_stage["sql_results"]


def test_generate_marks_small_talk_as_not_applicable(db_path, monkeypatch, stubbed_answer_stage):
    FakeLLM(monkeypatch, "NONE")
    sql = next(e for e in collect("hello there") if e["type"] == "sql")
    assert sql["not_applicable"] is True and sql["error"] is None


# --- provider-specific reasoning control --------------------------------------------------

def sent_payload(monkeypatch, provider, **kw):
    llm = FakeLLM(monkeypatch, "NONE")
    asyncio.run(_drain(ac.generate(user_query="hi", provider=provider, model="m", **kw)))
    return llm.requests[0]


async def _drain(agen):
    return [e async for e in agen]


@pytest.fixture
def no_answer_stage(monkeypatch):
    monkeypatch.setattr(ac, "build_prompt", lambda *a, **k: ("SYSTEM", []))

    async def fake_stream(**kwargs):
        yield "ok"

    monkeypatch.setattr(ac, "_stream_openai_compat", fake_stream)


def test_reasoning_effort_is_sent_only_to_openrouter_and_only_when_set(db_path, monkeypatch, no_answer_stage):
    assert "reasoning" not in sent_payload(monkeypatch, "openrouter", openrouter_key="k")  # default: off

    monkeypatch.setattr(settings, "text_to_sql_reasoning_effort", "low")
    assert sent_payload(monkeypatch, "openrouter", openrouter_key="k")["reasoning"] == {"effort": "low"}
    assert "reasoning" not in sent_payload(monkeypatch, "ollama")  # other providers never get it


# --- the answer prompt no longer lets the model retract earlier turns ------------------

def test_system_prompt_forbids_retracting_earlier_answers():
    rule = ac.SYSTEM_PROMPT_TEMPLATE
    assert "Earlier messages in this conversation" in rule
    assert "Never repeat, re-verify, doubt or retract them" in rule
    assert "Answer only the current question" in rule
