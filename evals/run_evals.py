"""
Eval runner: asks the real pipeline (grounding -> text-to-SQL -> RAG -> answer) the
questions in evals/cases.json and scores what comes back.

    python -m evals.run_evals --provider openrouter --model z-ai/glm-5-turbo
    python -m evals.run_evals --database hr            # only the HR cases
    python -m evals.run_evals --only film-2-multiple-winners
    python -m evals.run_evals --check                  # no LLM: just validate the cases

This calls a real LLM, so it needs a model: Ollama running, or an OpenRouter key in
your .env / environment (the app's own settings are used). It is NOT part of CI; CI
tests the harness itself with a scripted fake LLM (tests/test_evals.py).

Per question it reports: did the generated SQL return the reference data (sql_match),
does the answer state the reference values (facts), is every number/name in the
answer supported by what the model was shown (grounded), plus tokens, cost and time.
See evals/scoring.py for exactly what each check does and does not catch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import ai_connector, rag  # noqa: E402
from backend.config import settings  # noqa: E402
from backend.database import execute_query, get_schema_ddl  # noqa: E402
from evals import scoring  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "cases.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ------------------------------------------------------------------ cases

def load_cases(path: Path = CASES_FILE) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [c["id"] for c in data["cases"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in " + str(path))
    for c in data["cases"]:
        if c["database"] not in data["databases"]:
            raise ValueError(f"{c['id']}: unknown database {c['database']!r}")
        if bool(c.get("expect_refusal")) == bool(c.get("reference_sql")):
            raise ValueError(f"{c['id']}: give either reference_sql or expect_refusal, not both/neither")
    return data


def select_cases(data: dict, database: Optional[str] = None, only: Optional[list[str]] = None) -> list[dict]:
    cases = data["cases"]
    if database:
        cases = [c for c in cases if c["database"] == database]
    if only:
        unknown = set(only) - {c["id"] for c in data["cases"]}
        if unknown:
            raise ValueError(f"unknown case id(s): {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c["id"] in only]
    return cases


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def use_database(conf: dict, progress=print) -> None:
    """Point the app's settings at one database, seeding and indexing it if needed."""
    db = _resolve(conf["path"])
    if not db.exists():
        progress(f"  {db.name} not found, creating it with {conf['seed_script']}")
        subprocess.run([sys.executable, str(_resolve(conf["seed_script"]))], check=True, cwd=ROOT)
        if not db.exists():
            raise FileNotFoundError(f"{conf['seed_script']} did not create {db}")
    settings.db_path = str(db)
    settings.chroma_path = str(_resolve(conf["chroma_path"]))
    rag._client = None  # re-open Chroma at the new location
    if not rag.index_exists():
        progress(f"  building the search index for {db.name} (first run only)...")
        rag.build_index()


def reference_result(case: dict) -> Optional[dict]:
    if not case.get("reference_sql"):
        return None
    result = execute_query(case["reference_sql"])
    if "error" in result:
        raise RuntimeError(f"{case['id']}: reference SQL failed: {result['error']}")
    if "expect_rows" in case and len(result["rows"]) != case["expect_rows"]:
        raise RuntimeError(
            f"{case['id']}: reference SQL returned {len(result['rows'])} rows, "
            f"expected {case['expect_rows']} (did the seed data change?)"
        )
    return result


# ------------------------------------------------------------------ running one case

async def _collect(question: str, provider: Optional[str], model: Optional[str]) -> list[dict]:
    return [e async for e in ai_connector.generate(user_query=question, provider=provider, model=model)]


def _evidence(question: str, events: list[dict], generated: Optional[dict], sql: Optional[str]) -> str:
    """Everything the answering model was shown, as one searchable text."""
    parts = [question, get_schema_ddl(), ai_connector._get_sql_grounding(question) or ""]
    if generated and sql and "error" not in generated and generated["rows"]:
        parts.append(ai_connector._format_sql_block(sql, generated))
    for e in events:
        if e["type"] == "context":
            parts.extend(chunk.get("text", "") for chunk in e["chunks"])
    return "\n".join(parts)


def score_case(case: dict, reference: Optional[dict], events: list[dict], seconds: float) -> dict:
    answer = "".join(e["text"] for e in events if e["type"] == "token").strip()
    sql_event = next((e for e in events if e["type"] == "sql"), {})
    usage = next((e for e in events if e["type"] == "usage"), None)
    error = next((e["message"] for e in events if e["type"] == "error"), None)

    sql = sql_event.get("query")
    generated = execute_query(sql) if sql else None
    sql_ok = bool(generated) and "error" not in generated and bool(generated["rows"])
    evidence = _evidence(case["question"], events, generated if sql_ok else None, sql)
    grounding = scoring.check_grounding(answer, evidence) if answer else {
        "grounded": False, "unsupported_numbers": [], "unsupported_names": []}
    refused = scoring.is_refusal(answer)

    result = {
        "id": case["id"],
        "database": case["database"],
        "question": case["question"],
        "answer": answer,
        "sql": sql,
        "sql_attempts": sql_event.get("attempts"),
        "sql_error": sql_event.get("error"),
        "sql_ok": sql_ok,
        "refused": refused,
        **grounding,
        "usage": {k: usage[k] for k in ("calls", "prompt_tokens", "completion_tokens",
                                        "reasoning_tokens", "total_tokens", "cost")} if usage else None,
        "seconds": round(seconds, 2),
        "error": error,
    }

    if case.get("expect_refusal"):
        result.update(sql_match=None, facts_ok=None, missing_facts=[])
        result["passed"] = bool(answer) and refused and grounding["grounded"] and not error
    else:
        facts = case.get("answer_facts") or scoring.derive_facts(reference)
        missing = scoring.missing_facts(answer, facts) if answer else list(facts)
        sql_match = bool(sql_ok) and scoring.results_match(generated, reference, case.get("compare_columns"))
        result.update(sql_match=sql_match, facts_ok=not missing, missing_facts=missing)
        result["passed"] = sql_match and not missing and grounding["grounded"] and not error
    return result


async def run_case(case: dict, reference: Optional[dict], provider: Optional[str], model: Optional[str]) -> dict:
    start = time.perf_counter()
    events = await _collect(case["question"], provider, model)
    return score_case(case, reference, events, time.perf_counter() - start)


# ------------------------------------------------------------------ whole run

def run_all(data: dict, cases: list[dict], provider: Optional[str], model: Optional[str], out=print) -> list[dict]:
    results: list[dict] = []
    current_db = None
    for case in cases:
        if case["database"] != current_db:
            current_db = case["database"]
            out(f"\n== database: {current_db}")
            use_database(data["databases"][current_db], progress=out)
        reference = reference_result(case)
        out(f"-- {case['id']}: {case['question']}")
        res = asyncio.run(run_case(case, reference, provider, model))
        results.append(res)
        out("   " + _one_line(res))
    return results


def _fmt_cost(cost) -> str:
    return "n/a" if cost is None else f"{cost:.5f}"


def _flag(value) -> str:
    return "-" if value is None else ("yes" if value else "NO")


def _one_line(r: dict) -> str:
    u = r["usage"] or {}
    return (
        f"{'PASS' if r['passed'] else 'FAIL'}  sql_match={_flag(r['sql_match'])} facts={_flag(r['facts_ok'])} "
        f"grounded={_flag(r['grounded'])}  tokens={u.get('total_tokens', 'n/a')} cost={_fmt_cost(u.get('cost'))} "
        f"{r['seconds']}s"
    )


def summarize(results: list[dict]) -> dict:
    n = len(results)
    scored_sql = [r for r in results if r["sql_match"] is not None]
    usage = [r["usage"] for r in results if r["usage"]]
    costs = [u["cost"] for u in usage if u["cost"] is not None]
    return {
        "cases": n,
        "passed": sum(r["passed"] for r in results),
        "sql_match": f"{sum(r['sql_match'] for r in scored_sql)}/{len(scored_sql)}",
        "grounded": f"{sum(r['grounded'] for r in results)}/{n}",
        "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
        "completion_tokens": sum(u["completion_tokens"] for u in usage),
        "total_tokens": sum(u["total_tokens"] for u in usage),
        "cost": sum(costs) if costs else None,
        "cases_without_usage": n - len(usage),
        "cases_without_cost": n - len(costs),
        "seconds": round(sum(r["seconds"] for r in results), 1),
    }


def print_report(results: list[dict], summary: dict, out=print) -> None:
    failures = [r for r in results if not r["passed"]]
    if failures:
        out("\n== failures")
        for r in failures:
            out(f"\n{r['id']}: {r['question']}")
            if r["error"]:
                out(f"  error: {r['error']}")
            if r["sql_error"]:
                out(f"  sql step: {r['sql_error']}")
            if r["sql"]:
                out(f"  sql: {r['sql']}")
            if r["sql_match"] is False:
                out("  sql_match: the generated query did not return the reference data")
            if r["missing_facts"]:
                out(f"  answer is missing: {', '.join(r['missing_facts'])}")
            if r["unsupported_numbers"]:
                out(f"  numbers not in the evidence: {', '.join(r['unsupported_numbers'])}")
            if r["unsupported_names"]:
                out(f"  names not in the evidence: {', '.join(r['unsupported_names'])}")
            out(f"  answer: {r['answer'][:300]!r}")
    out("\n== summary")
    out(f"  passed {summary['passed']}/{summary['cases']}   sql_match {summary['sql_match']}   grounded {summary['grounded']}")
    out(f"  tokens {summary['total_tokens']} ({summary['prompt_tokens']} prompt + {summary['completion_tokens']} completion)")
    cost = _fmt_cost(summary["cost"])
    missing = summary["cases_without_cost"]
    out(f"  cost {cost}" + (f"  ({missing} case(s) reported no cost, so this is a lower bound)" if missing and summary["cost"] is not None else ""))
    out(f"  time {summary['seconds']}s")


def save_results(results: list[dict], summary: dict, provider: str, model: str, path: Optional[Path] = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if path is None:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{provider}_{model}")
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{stamp}_{slug}.json"
    payload = {"run_at": stamp, "provider": provider, "model": model, "summary": summary, "results": results}
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return Path(path)


# ------------------------------------------------------------------ command line

def check_cases(data: dict, cases: list[dict], out=print) -> int:
    """No LLM: every reference query must run on its database and return what the case says."""
    bad = 0
    current_db, db_ready = None, False
    for case in cases:
        if case["database"] != current_db:
            current_db = case["database"]
            conf = data["databases"][current_db]
            db = _resolve(conf["path"])
            db_ready = db.exists()
            if db_ready:
                settings.db_path = str(db)
            else:
                out(f"{current_db}: {db} is missing (run {conf['seed_script']})")
                bad += 1
        if not db_ready:
            continue
        try:
            ref = reference_result(case)
            note = "refusal case" if ref is None else f"{len(ref['rows'])} row(s)"
            out(f"ok    {case['id']}: {note}")
        except Exception as e:  # noqa: BLE001
            out(f"FAIL  {case['id']}: {e}")
            bad += 1
    return bad


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run the eval set against the real pipeline.")
    ap.add_argument("--provider", choices=["ollama", "openrouter"], help="default: AI_PROVIDER from settings")
    ap.add_argument("--model", help="default: the provider's default model from settings")
    ap.add_argument("--database", help="only the cases for this database key (see cases.json)")
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--check", action="store_true", help="validate the cases without calling an LLM")
    ap.add_argument("--out", type=Path, help="write the JSON results here (default: evals/results/)")
    ap.add_argument("--no-save", action="store_true", help="don't write a results file")
    ap.add_argument("--min-pass-rate", type=float, help="exit 1 if fewer than this fraction pass (0-1)")
    args = ap.parse_args(argv)

    data = load_cases()
    cases = select_cases(data, args.database, args.only.split(",") if args.only else None)
    if not cases:
        print("No cases selected.")
        return 2
    if args.check:
        return 1 if check_cases(data, cases) else 0

    provider = args.provider or settings.ai_provider
    model = args.model or (settings.ollama_default_model if provider == "ollama" else settings.openrouter_default_model)
    print(f"Running {len(cases)} case(s) with {provider} / {model}")
    results = run_all(data, cases, provider, model)
    summary = summarize(results)
    print_report(results, summary)
    if not args.no_save:
        print(f"\nsaved: {save_results(results, summary, provider, model, args.out)}")
    if args.min_pass_rate is not None and summary["passed"] / summary["cases"] < args.min_pass_rate:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
