"""
Scoring for the eval set. Pure functions: no LLM, no database, no network, so the
scoring rules themselves are unit-tested in CI.

Three questions are asked about every answer:

  sql_match  Did the generated SQL return the same data as the reference SQL?
             (execution accuracy: same rows, columns may be reordered, extra columns
             are allowed)
  facts      Does the written answer actually state the values from the reference?
  grounded   Is every number and every name in the answer found in what the model was
             shown (the SQL result, retrieved rows, schema, the question)?

`grounded` is a deterministic HEURISTIC, not an LLM judge. It catches invented numbers
and invented capitalised names. It does not catch an invented lowercase word, a number
written out as a word ("three"), or a true-looking but unsupported claim in prose.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from itertools import product
from typing import Any, Iterable, Optional

REFUSAL_PHRASE = "i don't have that information in the database"


# ---------------------------------------------------------------- text helpers

def _fold(text: str) -> str:
    """Lowercase, strip accents, straighten quotes: 'Chloé' == 'chloe'."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.replace("’", "'").replace("‘", "'").casefold()


_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")
_LIST_MARKER = re.compile(r"^[ \t]*(?:[-*•]|\d+[.)])[ \t]+", re.M)


def _to_float(token: str) -> Optional[float]:
    try:
        return float(token.replace(",", "").rstrip("%"))
    except ValueError:
        return None


def extract_numbers(text: str, drop_list_markers: bool = True) -> list[float]:
    """Numbers in `text`; thousands separators and a trailing % are understood."""
    if drop_list_markers:
        text = _LIST_MARKER.sub("", text)  # "1. Seven Samurai" is numbering, not a claim
    out = []
    for tok in _NUMBER.findall(text):
        value = _to_float(tok)
        if value is not None:
            out.append(value)
    return out


def _same_number(a: float, b: float) -> bool:
    return abs(a - b) < 0.005 + 1e-9 * max(abs(a), abs(b))


# ---------------------------------------------------------------- sql_match

def _norm_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    return str(value).strip().casefold()


def _project(rows: list, cols: Iterable[int]) -> Counter:
    cols = list(cols)
    return Counter(tuple(_norm_cell(r[i]) for i in cols) for r in rows)


def results_match(
    generated: dict,
    reference: dict,
    compare_columns: Optional[list[str]] = None,
) -> bool:
    """
    True if the generated result holds the reference data.

    Row order is ignored. Column order and column names are ignored. The generated
    result may carry extra columns, but every reference column must be present with
    the same values, line for line. `compare_columns` limits the reference columns
    that count (for columns whose content is not deterministic, e.g. GROUP_CONCAT).
    """
    if not generated or not reference or "error" in generated or "error" in reference:
        return False
    ref_cols = list(reference["columns"])
    if compare_columns is not None:
        wanted = {_fold(c) for c in compare_columns}
        ref_idx = [i for i, c in enumerate(ref_cols) if _fold(c) in wanted]
        if len(ref_idx) != len(wanted):
            raise ValueError(f"compare_columns {compare_columns} not all in {ref_cols}")
    else:
        ref_idx = list(range(len(ref_cols)))
    g_rows, r_rows = generated["rows"], reference["rows"]
    if len(g_rows) != len(r_rows):
        return False
    if not ref_idx:
        return False

    # For each reference column, which generated columns hold the same values?
    candidates = []
    for ri in ref_idx:
        want = _project(r_rows, [ri])
        found = [gi for gi in range(len(generated["columns"])) if _project(g_rows, [gi]) == want]
        if not found:
            return False
        candidates.append(found)

    want_rows = _project(r_rows, ref_idx)
    for assignment in product(*candidates):
        if len(set(assignment)) < len(assignment):
            continue  # one generated column can't stand in for two reference columns
        if _project(g_rows, assignment) == want_rows:
            return True
    return False


# ---------------------------------------------------------------- facts

def derive_facts(reference: dict) -> list[str]:
    """The values a correct answer must state: every non-NULL cell of the reference."""
    facts: list[str] = []
    for row in reference["rows"]:
        for value in row:
            if value is None:
                continue
            fact = f"{value:g}" if isinstance(value, float) else str(value)
            if fact not in facts:
                facts.append(fact)
    return facts


def _has_fact(answer: str, fact: str) -> bool:
    fact_s = str(fact).strip()
    as_number = _to_float(fact_s) if re.fullmatch(r"-?[\d,]*\.?\d+", fact_s) else None
    if as_number is not None:
        return any(_same_number(as_number, n) for n in extract_numbers(answer, False))
    folded = _fold(answer)
    if re.search(rf"(?<!\w){re.escape(_fold(fact_s))}(?!\w)", folded):
        return True
    if "," in fact_s:  # e.g. a GROUP_CONCAT list: accept if each part is stated
        parts = [p.strip() for p in fact_s.split(",") if p.strip()]
        return len(parts) > 1 and all(_has_fact(answer, p) for p in parts)
    return False


def missing_facts(answer: str, facts: Iterable[str]) -> list[str]:
    """Facts the answer fails to state (empty list = all stated)."""
    return [f for f in facts if not _has_fact(answer, f)]


# ---------------------------------------------------------------- groundedness

# Capitalised words that start sentences and are not names. Only used to drop the
# first word of a capitalised run that opens a sentence.
_SENTENCE_STARTERS = {
    "a", "an", "the", "this", "that", "these", "those", "here", "there", "based",
    "according", "in", "on", "at", "for", "from", "by", "with", "as", "it", "its",
    "they", "their", "he", "she", "his", "her", "all", "both", "each", "no", "yes",
    "i", "we", "you", "your", "our", "if", "when", "while", "overall", "note",
    "however", "also", "so", "and", "but", "or", "only", "of", "to", "is", "are",
    "was", "were", "there's", "here's", "let", "sure", "which", "who", "what",
    "where", "how", "why", "total", "result", "results", "answer", "summary",
}

_WORD = r"[A-Z][\w'’\-]*"
_NAME_RUN = re.compile(rf"(?<![\w'’]){_WORD}(?:[ \t]+{_WORD})*", re.U)


def _sentence_start_positions(text: str) -> set[int]:
    """Indexes where a sentence, line or list item begins."""
    starts = {0}
    for m in re.finditer(r"[.!?:][\"')\]*_]*\s+|\n+[ \t]*(?:[-*•]|\d+[.)])?[ \t]*|^[ \t]*(?:[-*•]|\d+[.)])[ \t]+|\|[ \t]*", text):
        starts.add(m.end())
    return starts


def _mentions(evidence_folded: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(_fold(phrase))}(?!\w)", evidence_folded) is not None


def unsupported_numbers(answer: str, evidence: str, allowed: Iterable[float] = ()) -> list[str]:
    """Numbers in the answer that appear nowhere in the evidence (or `allowed`)."""
    seen = extract_numbers(evidence, False) + list(allowed)
    bad = []
    for n in extract_numbers(answer):
        if not any(_same_number(n, s) for s in seen):
            label = f"{n:g}"
            if label not in bad:
                bad.append(label)
    return bad


def unsupported_names(answer: str, evidence: str) -> list[str]:
    """
    Capitalised words/phrases in the answer that appear nowhere in the evidence.
    A single capitalised word that merely opens a sentence is not treated as a name.
    """
    text = re.sub(r"[*_`#>]", "", answer)  # markdown emphasis is not part of a name
    ev = _fold(evidence)
    starts = _sentence_start_positions(text)
    bad: list[str] = []
    for m in _NAME_RUN.finditer(text):
        words = [re.sub(r"['’]s?$", "", w) for w in m.group(0).split()]  # "Engineering's" -> "Engineering"
        if m.start() in starts and words[0].casefold() in _SENTENCE_STARTERS:
            words = words[1:]
        elif m.start() in starts and len(words) == 1:
            continue  # "Sure", "Looking", ...: just the first word of a sentence
        if not words:
            continue
        phrase = " ".join(words)
        if _mentions(ev, phrase) or all(_mentions(ev, w) for w in words):
            continue
        if phrase not in bad:
            bad.append(phrase)
    return bad


# The answer prompt asks the model to cite where a fact came from ("from Source 2"). Those
# labels are added to the prompt, not part of the evidence text, so a citation is not a claim.
_CITATION = re.compile(r"\bSource[ \t]+\d+\b")


def check_grounding(answer: str, evidence: str, extra_numbers: Iterable[float] = ()) -> dict:
    answer = _CITATION.sub("", answer)
    nums = unsupported_numbers(answer, evidence, extra_numbers)
    names = unsupported_names(answer, evidence)
    return {"grounded": not nums and not names, "unsupported_numbers": nums, "unsupported_names": names}


def is_refusal(answer: str) -> bool:
    return REFUSAL_PHRASE in _fold(answer).replace("’", "'")
