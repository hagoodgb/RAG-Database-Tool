"""
Token and cost accounting. The numbers must be exactly what the provider reported:
summed over every LLM call for a question, and "not reported" (never a made-up zero)
when the provider says nothing.
"""

import asyncio

import pytest

from backend import ai_connector as ac
from fakes import FakeLLM, Reply

GOOD_SQL = "SELECT title FROM films WHERE year < 1960"

OPENROUTER_USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 50,
    "total_tokens": 1050,
    "completion_tokens_details": {"reasoning_tokens": 20},
    "cost": 0.0012,
}


# --- the accumulator --------------------------------------------------------------------

def test_usage_sums_calls_and_reads_reasoning_and_cost():
    u = ac.Usage()
    u.add(OPENROUTER_USAGE)
    u.add({"prompt_tokens": 200, "completion_tokens": 30, "cost": 0.0003})
    assert (u.calls, u.reported_calls) == (2, 2)
    assert (u.prompt_tokens, u.completion_tokens, u.total_tokens) == (1200, 80, 1280)
    assert u.reasoning_tokens == 20
    assert u.cost == pytest.approx(0.0015)


def test_usage_without_cost_stays_not_reported():
    u = ac.Usage()
    u.add({"prompt_tokens": 10, "completion_tokens": 5})  # e.g. a local Ollama model
    assert u.cost is None and u.total_tokens == 15
    assert "cost not reported" in u.summary()


@pytest.mark.parametrize("junk", [None, "nope", 7, [], {"cost": True}, {"cost": "free"}])
def test_usage_ignores_malformed_blocks(junk):
    u = ac.Usage()
    u.add(junk)
    assert u.calls == 1 and u.total_tokens == 0 and u.cost is None


def test_usage_tolerates_null_fields():
    u = ac.Usage()
    u.add({"prompt_tokens": None, "completion_tokens": None, "completion_tokens_details": None})
    assert u.total_tokens == 0 and u.reported_calls == 1


def test_partly_reported_usage_says_so():
    u = ac.Usage()
    u.add(OPENROUTER_USAGE)
    u.add(None)
    assert "1 of 2 calls reported nothing" in u.summary()


# --- through the real code paths --------------------------------------------------------

@pytest.fixture
def stubbed_retrieval(monkeypatch):
    """No vector index needed; the LLM calls themselves are NOT stubbed."""
    monkeypatch.setattr(ac, "build_prompt", lambda user_query, sql_results="", top_k=None: ("SYSTEM", []))


def collect(question="old films?"):
    async def go():
        return [e async for e in ac.generate(user_query=question, provider="ollama", model="m")]
    return asyncio.run(go())


def test_every_call_for_a_question_is_counted(db_path, monkeypatch, stubbed_retrieval):
    llm = FakeLLM(
        monkeypatch,
        Reply("SELECT nope FROM films", {"prompt_tokens": 400, "completion_tokens": 10, "cost": 0.0001}),
        Reply(GOOD_SQL, {"prompt_tokens": 450, "completion_tokens": 12, "cost": 0.0001}),
        Reply("Rashomon", OPENROUTER_USAGE),  # the streamed answer
    )
    events = collect()
    usage = [e for e in events if e["type"] == "usage"]
    assert len(usage) == 1 and events[-1] == {"type": "done"} and events[-2] is usage[0]
    u = usage[0]
    assert u["calls"] == 3 and u["reported_calls"] == 3
    assert u["prompt_tokens"] == 400 + 450 + 1000
    assert u["completion_tokens"] == 10 + 12 + 50
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    assert u["reasoning_tokens"] == 20
    assert u["cost"] == pytest.approx(0.0014)
    assert len(llm.requests) == 3


def test_the_streamed_answer_still_arrives_next_to_the_usage_chunk(db_path, monkeypatch, stubbed_retrieval):
    FakeLLM(monkeypatch, GOOD_SQL, Reply("It was Rashomon in 1950", OPENROUTER_USAGE))
    events = collect()
    assert "".join(e["text"] for e in events if e["type"] == "token") == "It was Rashomon in 1950"


def test_the_stream_asks_for_usage(db_path, monkeypatch, stubbed_retrieval):
    llm = FakeLLM(monkeypatch, GOOD_SQL, "answer")
    collect()
    sql_call, answer_call = llm.requests
    assert answer_call["stream"] is True and answer_call["stream_options"] == {"include_usage": True}
    assert "stream_options" not in sql_call  # only the streamed call needs it


def test_a_provider_that_reports_nothing_gives_not_reported(db_path, monkeypatch, stubbed_retrieval):
    FakeLLM(monkeypatch, GOOD_SQL, "answer")  # no usage anywhere
    u = next(e for e in collect() if e["type"] == "usage")
    assert u["calls"] == 2 and u["reported_calls"] == 0
    assert u["total_tokens"] == 0 and u["cost"] is None


def test_usage_survives_a_failed_sql_step(db_path, monkeypatch, stubbed_retrieval):
    import httpx

    FakeLLM(monkeypatch, httpx.Response(500, text="boom"), Reply("an answer", OPENROUTER_USAGE))
    u = next(e for e in collect() if e["type"] == "usage")
    # the request that failed with HTTP 500 never completed, so it has no usage to count
    assert u["calls"] == 1 and u["reported_calls"] == 1 and u["prompt_tokens"] == 1000
