"""
The eval harness itself: scoring rules, case-file integrity, and a full run against a
scripted fake LLM. (Running the evals against a real model is done by hand with
`python -m evals.run_evals`; it needs a model and is not part of CI.)
"""

import importlib.util
import json
from pathlib import Path

import pytest

from backend import rag
from backend.config import settings
from evals import run_evals as ev
from evals import scoring as sc
from fakes import FakeEmbedding, FakeLLM, Reply

ROOT = Path(__file__).resolve().parent.parent


def table(columns, rows):
    return {"columns": columns, "rows": rows, "row_count": len(rows), "truncated": False}


# ------------------------------------------------------------------ results_match

REF = table(["name", "wins"], [("Zhao", 3), ("Campion", 3), ("Kiarostami", 2)])


def test_match_ignores_row_order_and_float_vs_int():
    got = table(["who", "n"], [("Kiarostami", 2.0), ("Zhao", 3), ("Campion", 3)])
    assert sc.results_match(got, REF)


def test_match_allows_extra_columns_and_reordered_columns():
    got = table(["wins", "id", "name"], [(3, 1, "Zhao"), (3, 2, "Campion"), (2, 3, "Kiarostami")])
    assert sc.results_match(got, REF)


def test_match_rejects_wrong_values_missing_rows_and_extra_rows():
    assert not sc.results_match(table(["name", "wins"], [("Zhao", 4), ("Campion", 3), ("Kiarostami", 2)]), REF)
    assert not sc.results_match(table(["name", "wins"], REF["rows"][:2]), REF)
    assert not sc.results_match(table(["name", "wins"], REF["rows"] + [("Bong", 2)]), REF)


def test_match_needs_the_columns_to_line_up_row_by_row():
    # same values in each column, but paired with the wrong people
    swapped = table(["name", "wins"], [("Zhao", 2), ("Campion", 3), ("Kiarostami", 3)])
    assert not sc.results_match(swapped, REF)


def test_match_does_not_reuse_one_column_for_two():
    ref = table(["a", "b"], [(1, 1), (2, 2)])
    assert not sc.results_match(table(["a"], [(1,), (2,)]), ref)  # b has no column of its own


def test_match_is_case_and_whitespace_tolerant_for_text():
    assert sc.results_match(table(["n"], [(" ada ",)]), table(["n"], [("Ada",)]))


def test_match_handles_nulls_and_errors():
    ref = table(["e", "b"], [("Ada", None), ("Cy", "Ada")])
    assert sc.results_match(table(["e", "b"], [("Cy", "Ada"), ("Ada", None)]), ref)
    assert not sc.results_match(table(["e", "b"], [("Cy", "Ada"), ("Ada", "Cy")]), ref)
    assert not sc.results_match({"error": "boom"}, ref)
    assert not sc.results_match(None, ref)


def test_compare_columns_skips_nondeterministic_columns():
    ref = table(["name", "n", "names"], [("Zhao", 3, "A,B,C")])
    got = table(["name", "n", "names"], [("Zhao", 3, "C,B,A")])
    assert not sc.results_match(got, ref)
    assert sc.results_match(got, ref, compare_columns=["name", "n"])
    with pytest.raises(ValueError):
        sc.results_match(got, ref, compare_columns=["nope"])


# ------------------------------------------------------------------ facts

def test_derive_facts_skips_nulls_and_formats_floats():
    ref = table(["e", "b", "avg"], [("Ada", None, 115.0), ("Cy", "Ada", 79.5)])
    assert sc.derive_facts(ref) == ["Ada", "115", "Cy", "79.5"]


@pytest.mark.parametrize("answer, fact, ok", [
    ("Seven Samurai runs 207 minutes", "207", True),
    ("Seven Samurai runs 2070 minutes", "207", False),  # not a substring match
    ("It is 1,250 hours", "1250", True),
    ("The average is 115.0", "115", True),
    ("Average of 115.4", "115", False),
    ("Chloe Zhao won", "Chloé Zhao", True),  # accents don't matter
    ("seven samurai", "Seven Samurai", True),
    ("Samurai", "Seven Samurai", False),
    ("Cannes, Venice and Toronto", "Cannes Film Festival", False),
    ("Venice, Toronto, Sundance", "Venice,Toronto,Sundance", True),  # a GROUP_CONCAT list
    ("Venice and Toronto", "Venice,Toronto,Sundance", False),  # one part missing
])
def test_has_fact(answer, fact, ok):
    assert (sc.missing_facts(answer, [fact]) == []) is ok


# ------------------------------------------------------------------ grounding

EVIDENCE = """Query: SELECT title, runtime_min FROM films
Seven Samurai | 207
La Dolce Vita | 174
CREATE TABLE films (id INTEGER, title TEXT)"""


def test_a_faithful_numbered_list_is_grounded():
    answer = "The longest films are:\n1. **Seven Samurai** - 207 minutes\n2. **La Dolce Vita** - 174 minutes"
    assert sc.check_grounding(answer, EVIDENCE)["grounded"]


def test_an_invented_number_is_caught():
    r = sc.check_grounding("Seven Samurai runs 207 minutes and won 5 awards.", EVIDENCE)
    assert not r["grounded"] and r["unsupported_numbers"] == ["5"]


def test_a_computed_number_is_caught_unless_allowed():
    answer = "Together they run 381 minutes."
    assert sc.check_grounding(answer, EVIDENCE)["unsupported_numbers"] == ["381"]
    assert sc.check_grounding("There are 2 films.", EVIDENCE, extra_numbers=[2])["grounded"]


def test_an_invented_name_is_caught():
    r = sc.check_grounding("Seven Samurai was directed by Akira Kurosawa.", EVIDENCE)
    assert r["unsupported_names"] == ["Akira Kurosawa"]


def test_a_source_citation_is_not_an_invented_name_or_number():
    # The answer prompt tells the model to write "from Source 2"; the labels are not in the evidence.
    answer = "Seven Samurai runs 207 minutes (from Source 1), per Source 12 and the query results."
    assert sc.check_grounding(answer, EVIDENCE)["grounded"]


def test_a_citation_does_not_hide_an_invented_fact_next_to_it():
    r = sc.check_grounding("Seven Samurai won 5 awards (from Source 2).", EVIDENCE)
    assert r["unsupported_numbers"] == ["5"] and r["unsupported_names"] == []
    r = sc.check_grounding("Akira Kurosawa directed it (from Source 2).", EVIDENCE)
    assert r["unsupported_names"] == ["Akira Kurosawa"]


def test_a_possessive_is_the_same_name():
    ev = EVIDENCE + "\nEngineering | 115"
    assert sc.check_grounding("Overall, Engineering's staff logged 115 hours.", ev)["grounded"]
    assert sc.check_grounding("The Engineering\u2019s total is 115 hours.", ev)["grounded"]
    assert sc.check_grounding("Both Engineering' hours are 115.", ev)["grounded"]


def test_a_possessive_does_not_hide_an_invented_name():
    r = sc.check_grounding("Overall, Kurosawa's film runs 207 minutes.", EVIDENCE)
    assert r["unsupported_names"] == ["Kurosawa"]


def test_sentence_openers_are_not_mistaken_for_names():
    answer = "Based on the data, Seven Samurai is longest. Overall, it runs 207 minutes."
    assert sc.check_grounding(answer, EVIDENCE)["grounded"]


def test_names_match_without_accents_or_case():
    assert sc.check_grounding("chloe zhao", "Chloé Zhao | 3")["grounded"] is True
    assert sc.check_grounding("Chloé Zhao won 3.", "chloe zhao | 3")["grounded"] is True


def test_numbers_with_separators_and_percent():
    assert sc.extract_numbers("It cost 1,250 (12.5%) in 2020") == [1250.0, 12.5, 2020.0]
    assert sc.check_grounding("Salary is 130,000", "salary | 130000")["grounded"]


def test_refusal_detection():
    assert sc.is_refusal("I don't have that information in the database.")
    assert sc.is_refusal("I don’t have that information in the database.")  # curly apostrophe
    assert not sc.is_refusal("Ada lives at 12 Oak Street.")


# ------------------------------------------------------------------ the case file

@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    """Both sample databases, freshly seeded in a temp dir (never the repo's data/)."""
    base = tmp_path_factory.mktemp("evaldb")

    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / "data" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    film = load("seed")
    film.DB_PATH = str(base / "film.db")
    film.seed()
    load("seed_hr").build(str(base / "hr.db"))
    return {"film": base / "film.db", "hr": base / "hr.db"}


@pytest.fixture
def data(seeded, tmp_path):
    """cases.json, with the databases and indexes redirected to temp locations."""
    d = ev.load_cases()
    for key, conf in d["databases"].items():
        conf["path"] = str(seeded[key])
        conf["chroma_path"] = str(tmp_path / f"chroma_{key}")
    return d


def test_case_file_is_valid():
    d = ev.load_cases()
    assert len(d["cases"]) >= 10
    assert {c["database"] for c in d["cases"]} == set(d["databases"])
    assert any(c.get("expect_refusal") for c in d["cases"])


def test_every_reference_query_runs_and_returns_what_the_case_says(data, monkeypatch):
    """If seed data or a query drifts, the eval set must fail here, not silently mis-score."""
    for key, conf in data["databases"].items():
        monkeypatch.setattr(settings, "db_path", conf["path"])
        for case in ev.select_cases(data, database=key):
            ref = ev.reference_result(case)  # raises on SQL errors / wrong row count
            if case.get("reference_sql"):
                assert ref["rows"], case["id"]
                facts = case.get("answer_facts") or sc.derive_facts(ref)
                assert facts, case["id"]
                if case.get("compare_columns"):
                    sc.results_match(ref, ref, case["compare_columns"])  # names must exist


def test_a_case_needs_exactly_one_of_reference_or_refusal(tmp_path):
    base = {"databases": {"d": {}}, "cases": [{"id": "x", "database": "d", "question": "q"}]}
    p = tmp_path / "c.json"
    p.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="reference_sql or expect_refusal"):
        ev.load_cases(p)


def test_check_mode_reports_a_broken_reference(data, monkeypatch):
    data["cases"][0]["reference_sql"] = "SELECT nope FROM films"
    lines = []
    assert ev.check_cases(data, data["cases"][:1], out=lines.append) == 1
    assert "FAIL" in lines[0]


# ------------------------------------------------------------------ a full run, scripted LLM

@pytest.fixture
def eval_env(monkeypatch):
    FakeEmbedding.fail = False
    monkeypatch.setattr(rag, "_client", None)
    fake = FakeEmbedding()
    monkeypatch.setattr(rag, "_get_embedding_function", lambda: fake)
    yield
    rag._client = None


SQL_USAGE = {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.001}
ANSWER_USAGE = {"prompt_tokens": 500, "completion_tokens": 40, "cost": 0.002}

GOOD = {  # case id -> (sql reply, answer)
    "film-1-longest": (None, "The longest are Seven Samurai (207 minutes), La Dolce Vita (174) and Stalker (162)."),
    "film-2-multiple-winners": (None, "Chloé Zhao and Jane Campion won 3 each; Abbas Kiarostami, Akira Kurosawa and Bong Joon-ho won 2 each."),
    "film-3-multiple-festivals": (None, "Chloé Zhao: 3 festivals (Venice, Toronto, Sundance). Jane Campion: 3 (Cannes, Venice, Toronto). Akira Kurosawa: 2 (Cannes, Venice). Bong Joon-ho: 2 (Cannes, Toronto)."),
    "film-4-absent": ("NONE", "I don't have that information in the database."),
    "hr-1-top-paid": (None, "Fay (130), Ada (120) and Brook (95)."),
    "hr-2-dept-averages": (None, "Engineering has 3 staff averaging 115, Operations 2 averaging 79, People 1 averaging 60."),
    "hr-3-most-hours": (None, "Engineering, with 115 hours."),
    "hr-4-bosses": (None, "Ada has no boss; Brook, Cy and Fay report to Ada; Dee reports to Cy; Eli has no boss."),
    "hr-5-composite-key": (None, "Only ledger_b row 2 (ax=1, ay=2) matches."),
    "hr-6-absent": ("NONE", "I don't have that information in the database."),
}


def script(data, overrides=None):
    """Two replies per case: the SQL call, then the streamed answer."""
    replies = []
    for case in data["cases"]:
        sql, answer = {**GOOD, **(overrides or {})}[case["id"]]
        replies += [Reply(sql or case.get("reference_sql", "NONE"), SQL_USAGE), Reply(answer, ANSWER_USAGE)]
    return replies


def run(data, monkeypatch, overrides=None, only=None):
    cases = ev.select_cases(data, only=only)
    full = script({"cases": cases}, overrides)
    FakeLLM(monkeypatch, *full)
    results = ev.run_all(data, cases, "ollama", "m", out=lambda *_: None)
    return {r["id"]: r for r in results}


def test_a_perfect_model_passes_everything(data, eval_env, monkeypatch):
    results = run(data, monkeypatch)
    failing = {k: v for k, v in results.items() if not v["passed"]}
    assert not failing, {k: (v["missing_facts"], v["unsupported_numbers"], v["unsupported_names"], v["sql_match"]) for k, v in failing.items()}
    assert results["film-4-absent"]["refused"] and results["film-4-absent"]["sql_match"] is None

    s = ev.summarize(list(results.values()))
    assert s["passed"] == s["cases"] == 10 and s["sql_match"] == "8/8"
    assert s["prompt_tokens"] == 10 * 600 and s["completion_tokens"] == 10 * 50
    assert s["cost"] == pytest.approx(10 * 0.003) and s["cases_without_cost"] == 0
    assert results["hr-1-top-paid"]["usage"]["total_tokens"] == 650


def test_counting_nominees_as_wins_fails_sql_match(data, eval_env, monkeypatch):
    wrong = ("SELECT d.name, COUNT(*) AS wins FROM awards a JOIN films f ON a.film_id = f.id "
             "JOIN directors d ON f.director_id = d.id GROUP BY d.id, d.name HAVING COUNT(*) > 1 ORDER BY wins DESC",
             "Chloé Zhao and Jane Campion won 3 each; Abbas Kiarostami, Akira Kurosawa and Bong Joon-ho won 2 each.")
    r = run(data, monkeypatch, {"film-2-multiple-winners": wrong}, only=["film-2-multiple-winners"])["film-2-multiple-winners"]
    assert r["sql_ok"] and r["sql_match"] is False and r["passed"] is False


def test_an_invented_total_fails_grounding_only(data, eval_env, monkeypatch):
    bad = (None, "Fay (130), Ada (120) and Brook (95), a combined 345.")
    r = run(data, monkeypatch, {"hr-1-top-paid": bad}, only=["hr-1-top-paid"])["hr-1-top-paid"]
    assert r["sql_match"] and r["facts_ok"]
    assert r["grounded"] is False and r["unsupported_numbers"] == ["345"] and r["passed"] is False


def test_a_wrong_answer_that_misses_the_values_fails_facts(data, eval_env, monkeypatch):
    bad = (None, "Ada (120), Brook (95) and Cy (70).")  # Fay is missing; all of it appears in the data
    r = run(data, monkeypatch, {"hr-1-top-paid": bad}, only=["hr-1-top-paid"])["hr-1-top-paid"]
    assert r["sql_match"] and not r["facts_ok"] and r["missing_facts"] == ["Fay", "130"] and not r["passed"]


def test_making_up_an_answer_to_an_unanswerable_question_fails(data, eval_env, monkeypatch):
    bad = ("NONE", "Ada lives at 12 Oak Street.")
    r = run(data, monkeypatch, {"hr-6-absent": bad}, only=["hr-6-absent"])["hr-6-absent"]
    assert not r["refused"] and not r["grounded"] and not r["passed"]
    assert "12" in r["unsupported_numbers"]


def test_refusing_a_question_that_has_an_answer_fails(data, eval_env, monkeypatch):
    refuse = ("SELECT nope FROM films", "I don't have that information in the database.")
    llm_replies = [Reply("SELECT nope FROM films", SQL_USAGE), Reply("SELECT nope2 FROM films", SQL_USAGE),
                   Reply(refuse[1], ANSWER_USAGE)]
    FakeLLM(monkeypatch, *llm_replies)
    cases = ev.select_cases(data, only=["film-1-longest"])
    r = ev.run_all(data, cases, "ollama", "m", out=lambda *_: None)[0]
    assert r["refused"] and not r["sql_ok"] and r["sql_error"] and not r["passed"]
    assert r["usage"]["calls"] == 3


def test_a_provider_error_is_recorded_not_raised(data, eval_env, monkeypatch):
    import httpx

    FakeLLM(monkeypatch, "SELECT title FROM films", httpx.Response(500, text="down"))
    cases = ev.select_cases(data, only=["film-1-longest"])
    r = ev.run_all(data, cases, "ollama", "m", out=lambda *_: None)[0]
    assert r["error"] and "500" in r["error"] and r["passed"] is False


def test_results_are_saved_as_json(data, eval_env, monkeypatch, tmp_path):
    results = run(data, monkeypatch, only=["hr-3-most-hours"])
    summary = ev.summarize(list(results.values()))
    path = ev.save_results(list(results.values()), summary, "ollama", "m", tmp_path / "out.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["model"] == "m" and saved["summary"]["passed"] == 1 and saved["results"][0]["id"] == "hr-3-most-hours"


def test_missing_cost_is_reported_as_missing_not_zero():
    r = {"passed": True, "sql_match": True, "grounded": True, "seconds": 1.0,
         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": None}}
    s = ev.summarize([r])
    assert s["cost"] is None and s["cases_without_cost"] == 1


def test_stating_how_many_rows_came_back_is_not_an_invented_number(data, eval_env, monkeypatch):
    """"5 directors" counts the result rows; the model is shown that count ("Rows (5 total)")."""
    answer = (None, "5 directors won more than one: Chloé Zhao and Jane Campion (3 wins each), "
                    "Abbas Kiarostami, Akira Kurosawa and Bong Joon-ho (2 each).")
    r = run(data, monkeypatch, {"film-2-multiple-winners": answer}, only=["film-2-multiple-winners"])["film-2-multiple-winners"]
    assert r["unsupported_numbers"] == [] and r["passed"]
