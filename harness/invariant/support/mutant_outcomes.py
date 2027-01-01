"""Outcome classification and clean mutation scoring.

This module is additive: the legacy mutation-score semantics (only import-like
failures are invalid; anything else that does not pass counts as a catch) stay
available through ``mutation_score_legacy`` / ``mutation_score`` while
``mutation_score_clean`` excludes timeout, import, collection, and
infrastructure failures from both the valid and caught sets.

Classification input is a run result shaped like ``execution.run_pytest``:
``{"ok": bool, "rc": int | None, "tail": str}``.  Explicit ``outcome``/``kind``
labels are also accepted so callers can persist rich outcomes without keeping
raw tails.
"""
from __future__ import annotations

import re

SCHEMA_VERSION = 1

OUTCOMES = (
    "pass",
    "assertion_fail",
    "behavioral_error",
    "timeout",
    "import_error",
    "collection_error",
    "infra_error",
)

CLEAN_VALID_OUTCOMES = frozenset({
    "pass", "assertion_fail", "behavioral_error",
})
CLEAN_CATCH_OUTCOMES = frozenset({
    "assertion_fail", "behavioral_error",
})
LEGACY_CATCH_OUTCOMES = frozenset({
    "assertion_fail", "behavioral_error", "timeout", "infra_error",
})
LEGACY_INVALID_OUTCOMES = frozenset({
    "import_error", "collection_error",
})

_REQUIRED_OUTCOME_KEYS = ("pass", "assertion_fail", "behavioral_error",
                          "timeout", "import_error", "collection_error",
                          "infra_error")

_TIMEOUT_MARKERS = (
    "timeout after", "timed out", "timeout expired", "coverage timeout",
    "subprocess timeout", "deadline exceeded",
)
_INFRA_MARKERS = (
    "infra_error", "infra error", "infrastructure error", "internal error",
    "internalerror", "coverage error", "worker crashed", "process crashed",
    "interpreter crashed", "no space left", "out of memory",
    "cannot allocate memory", "temporarily unavailable", "pytest internal",
    "collection interrupted by internal error", "environment error",
)
_COLLECTION_MARKERS = (
    "errors during collection", "error during collection", "error collecting",
    "collection error", "collection failed", "collection interrupted",
    "no tests collected", "no tests ran", "collected 0 items",
)
_IMPORT_MARKERS = (
    "modulenotfounderror", "importerror", "cannot import name",
    "no module named", "syntaxerror", "indentationerror",
    "invalid syntax", "failed to import",
)
_ASSERTION_MARKERS = (
    "assertionerror", "e   assert", "\nassert ", "assertion failed",
    " - assert ",
)
_EXCEPTION_RE = re.compile(
    r"\b(?:AssertionError|AttributeError|IndexError|KeyError|LookupError|"
    r"MemoryError|NameError|NotImplementedError|OSError|OverflowError|"
    r"RecursionError|RuntimeError|StopIteration|TimeoutError|"
    r"TypeError|ValueError|ZeroDivisionError)\b")
_EXPLICIT_ALIASES = {
    "ok": "pass",
    "passed": "pass",
    "success": "pass",
    "assertion": "assertion_fail",
    "assertion_error": "assertion_fail",
    "assert": "assertion_fail",
    "behavior": "behavioral_error",
    "behavioral": "behavioral_error",
    "behavior_error": "behavioral_error",
    "exception": "behavioral_error",
    "runtime_error": "behavioral_error",
    "collection": "collection_error",
    "import": "import_error",
    "infra": "infra_error",
    "infrastructure": "infra_error",
    "not_applicable": "not_applicable",
    "unapplied": "not_applicable",
    "mutation not applicable": "not_applicable",
}


def _tail(result: dict) -> str:
    value = result.get("tail")
    if value is None:
        value = result.get("output") if result.get("output") is not None \
            else result.get("stderr")
    return str(value or "")


def _explicit_outcome(result: dict) -> str | None:
    for key in ("outcome", "classification", "mutant_outcome",
                "result", "kind", "status"):
        if key not in result:
            continue
        raw = result.get(key)
        if not isinstance(raw, str):
            continue
        label = raw.strip().lower()
        if label in OUTCOMES:
            return label
        if label in _EXPLICIT_ALIASES:
            return _EXPLICIT_ALIASES[label]
    return None


def classify_mutant_run(result: dict | None) -> str:
    """Classify one mutant pytest run into a clean outcome label.

    Timeout/import/collection/infrastructure failures are separated from
    behavioral failures so clean scoring never treats them as valid mutants or
    catches.  Unclassifiable non-passing tails default to
    ``behavioral_error`` (still a clean catch, never an infrastructure catch).
    """
    if not isinstance(result, dict):
        return "infra_error"
    explicit = _explicit_outcome(result)
    if explicit in OUTCOMES:
        return explicit
    if explicit == "not_applicable":
        return "not_applicable"
    if result.get("ok") is True or result.get("passed") is True:
        return "pass"
    if result.get("timed_out") is True:
        return "timeout"
    if result.get("infra_error") is True:
        return "infra_error"
    tail = _tail(result)
    lower = tail.lower()
    if any(marker in lower for marker in _TIMEOUT_MARKERS) \
            or (result.get("rc") is None and "timeout" in lower):
        return "timeout"
    if any(marker in lower for marker in _INFRA_MARKERS) \
            or lower.strip().startswith("error:"):
        return "infra_error"
    rc = result.get("rc")
    if isinstance(rc, bool):
        rc = None
    if rc is None:
        return "infra_error"
    if isinstance(rc, int) and rc < 0:
        return "infra_error"
    if any(marker in lower for marker in _COLLECTION_MARKERS):
        return "collection_error"
    if any(marker in lower for marker in _IMPORT_MARKERS):
        return "import_error"
    if any(marker in lower for marker in _ASSERTION_MARKERS):
        return "assertion_fail"
    if _EXCEPTION_RE.search(tail) or "traceback" in lower:
        return "behavioral_error"
    return "behavioral_error"


def _run_outcome(run: object) -> tuple[str | None, bool]:
    """Return (outcome, rich) for one run entry or raw result dict."""
    if isinstance(run, str):
        label = run.strip().lower()
        if label in OUTCOMES:
            return label, True
        if label in ("invalid",):
            return "import_error", False
        if label in ("fail", "failed"):
            return "assertion_fail", False
        if label in ("pass", "passed", "ok"):
            return "pass", True
        if label in _EXPLICIT_ALIASES:
            mapped = _EXPLICIT_ALIASES[label]
            return (mapped, mapped == "not_applicable")
        return None, False
    if not isinstance(run, dict):
        return None, False
    if run.get("result") == "mutation not applicable" \
            or run.get("status") == "mutation not applicable":
        return None, False
    nested = run.get("result")
    if isinstance(nested, dict):
        merged = {"test": run.get("test") or run.get("name")}
        merged.update(nested)
        outcome = classify_mutant_run(merged)
        if outcome == "not_applicable":
            return None, True
        return outcome, True
    raw_keys = any(key in run for key in (
        "ok", "rc", "tail", "outcome", "classification", "timed_out",
        "infra_error"))
    label = nested
    label_low = label.strip().lower() if isinstance(label, str) else ""
    rich = raw_keys or label_low in (
        "timeout", "infra_error", "collection_error", "assertion_fail",
        "behavioral_error")
    if isinstance(label, str):
        low = label_low
        if low == "invalid":
            return "import_error", rich
        if low in ("fail", "failed") and not raw_keys:
            return "assertion_fail", False
    outcome = classify_mutant_run(run)
    if outcome == "not_applicable":
        return None, rich
    return outcome, rich


def _record_runs(mutant: dict) -> tuple[list[str], bool, list[str]]:
    """Return (outcomes, any_rich, killer_test_names) for a mutation record."""
    runs = mutant.get("runs")
    outcomes: list[str] = []
    rich = False
    killers: list[str] = []
    if isinstance(runs, list):
        for run in runs:
            outcome, is_rich = _run_outcome(run)
            if outcome is None:
                continue
            outcomes.append(outcome)
            rich = rich or is_rich
            if outcome in CLEAN_CATCH_OUTCOMES and isinstance(run, dict):
                name = str(run.get("test") or run.get("name") or "").strip()
                if name and name not in killers:
                    killers.append(name)
    if not outcomes and isinstance(mutant.get("outcome"), str):
        outcome, is_rich = _run_outcome({"outcome": mutant.get("outcome")})
        if outcome is not None:
            outcomes.append(outcome)
            rich = rich or is_rich
    return outcomes, rich, killers


def classify_mutation_record(mutant: dict) -> dict:
    """Classify one mutation record's runs for legacy and clean scoring."""
    if not isinstance(mutant, dict):
        return {
            "applied": False, "outcomes": [], "clean_valid": False,
            "clean_caught": False, "legacy_valid": False,
            "legacy_caught": False, "rich_outcomes": False,
            "killer_tests": [], "pass_tests": [],
        }
    outcomes, rich, killers = _record_runs(mutant)
    runs = mutant.get("runs") if isinstance(mutant.get("runs"), list) else []
    pass_tests: list[str] = []
    for run in runs:
        outcome, _ = _run_outcome(run)
        if outcome == "pass" and isinstance(run, dict):
            name = str(run.get("test") or run.get("name") or "").strip()
            if name and name not in pass_tests:
                pass_tests.append(name)
    applied_flag = mutant.get("applied")
    any_named_run = any(_run_outcome(run)[0] is not None
                        for run in runs) if isinstance(runs, list) else False
    applied = bool(applied_flag) if isinstance(applied_flag, bool) \
        else bool(outcomes) or any_named_run
    if isinstance(mutant.get("applied"), bool) and not applied_flag:
        outcomes = []
        killers = []
        pass_tests = []
    clean_caught = any(o in CLEAN_CATCH_OUTCOMES for o in outcomes)
    clean_valid = any(o in CLEAN_VALID_OUTCOMES for o in outcomes)
    if not applied:
        legacy_valid = False
        legacy_caught = False
    elif isinstance(mutant.get("valid"), bool) or isinstance(
            mutant.get("caught"), bool):
        legacy_valid = bool(mutant.get("valid"))
        legacy_caught = bool(mutant.get("caught"))
    else:
        legacy_caught = any(o in LEGACY_CATCH_OUTCOMES for o in outcomes)
        legacy_valid = legacy_caught or any(o == "pass" for o in outcomes)
    return {
        "applied": applied,
        "outcomes": outcomes,
        "clean_valid": clean_valid,
        "clean_caught": clean_caught,
        "legacy_valid": legacy_valid,
        "legacy_caught": legacy_caught,
        "rich_outcomes": rich,
        "killer_tests": killers,
        "pass_tests": pass_tests,
    }


def _score(caught: int, valid: int) -> float | None:
    if valid <= 0:
        return None
    return round(caught / valid, 3)


def mutation_outcome_summary(mutations: object = None) -> dict:
    """Summarize clean and legacy mutation outcomes for mutation records.

    ``valid``/``caught``/``mutation_score`` preserve legacy semantics; the
    ``*_clean`` fields and ``mutation_score_clean`` exclude timeout, import,
    collection, and infrastructure runs from valid and caught counts.
    ``outcome_counts`` counts individual classified runs (not mutants).
    """
    records = [m for m in (mutations or []) if isinstance(m, dict)] \
        if isinstance(mutations, (list, tuple)) else []
    outcome_counts = {name: 0 for name in _REQUIRED_OUTCOME_KEYS}
    defined = len(records)
    applied = invalid = 0
    valid_legacy = caught_legacy = 0
    valid_clean = caught_clean = 0
    survivors_clean = 0
    fixture_errors = 0
    any_rich = False
    has_runs = False
    per_mutant: list[dict] = []
    for record in records:
        info = classify_mutation_record(record)
        outcomes = info["outcomes"]
        if outcomes:
            has_runs = True
        any_rich = any_rich or info["rich_outcomes"]
        for outcome in outcomes:
            if outcome in outcome_counts:
                outcome_counts[outcome] += 1
        if info["applied"]:
            applied += 1
        else:
            fixture_errors += 1
        if info["legacy_valid"]:
            valid_legacy += 1
            if info["legacy_caught"]:
                caught_legacy += 1
        elif info["applied"]:
            invalid += 1
        if info["clean_valid"]:
            valid_clean += 1
            if info["clean_caught"]:
                caught_clean += 1
            else:
                survivors_clean += 1
        per_mutant.append({
            "applied": info["applied"],
            "legacy_valid": info["legacy_valid"],
            "legacy_caught": info["legacy_caught"],
            "clean_valid": info["clean_valid"],
            "clean_caught": info["clean_caught"],
            "outcomes": list(outcomes),
            "rich_outcomes": info["rich_outcomes"],
        })
    legacy_score = _score(caught_legacy, valid_legacy)
    if legacy_score is None:
        legacy_score = 0.0
    clean_score = _score(caught_clean, valid_clean)
    measured = bool(defined and has_runs and any_rich)
    return {
        "schema_version": SCHEMA_VERSION,
        "defined": defined,
        "attempted": defined,
        "applied": applied,
        "unapplied": defined - applied,
        "invalid": invalid,
        "valid": valid_legacy,
        "caught": caught_legacy,
        "valid_clean": valid_clean,
        "caught_clean": caught_clean,
        "survivors": survivors_clean,
        "survivors_clean": survivors_clean,
        "valid_mutants": valid_legacy,
        "caught_mutants": caught_legacy,
        "valid_mutants_clean": valid_clean,
        "caught_mutants_clean": caught_clean,
        "mutation_score": legacy_score,
        "mutation_score_legacy": legacy_score,
        "mutation_score_clean": clean_score,
        "clean_score": clean_score,
        "legacy_score": legacy_score,
        "valid_mutant_ratio": _score(valid_legacy, defined)
        if defined else None,
        "valid_mutant_ratio_clean": _score(valid_clean, defined)
        if defined else None,
        "outcome_counts": outcome_counts,
        "pass_count": outcome_counts["pass"],
        "assertion_fail_count": outcome_counts["assertion_fail"],
        "behavioral_error_count": outcome_counts["behavioral_error"],
        "timeout_count": outcome_counts["timeout"],
        "import_error_count": outcome_counts["import_error"],
        "collection_error_count": outcome_counts["collection_error"],
        "infra_error_count": outcome_counts["infra_error"],
        "fixture_error_count": fixture_errors,
        "outcomes_rich": any_rich,
        "measured": measured,
        "per_mutant": per_mutant,
    }


def clean_mutation_score(mutations: object = None) -> float | None:
    """Return the clean mutation score, or ``None`` when unmeasured.

    Accepts mutation records, a summary from ``mutation_outcome_summary``, or
    a mapping already carrying ``mutation_score_clean``/``clean_score``.
    """
    if isinstance(mutations, dict):
        for key in ("mutation_score_clean", "clean_score"):
            value = mutations.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        if "valid_clean" in mutations or "valid_mutants_clean" in mutations:
            valid = int(mutations.get("valid_clean")
                        or mutations.get("valid_mutants_clean") or 0)
            caught = int(mutations.get("caught_clean")
                         or mutations.get("caught_mutants_clean") or 0)
            return _score(caught, valid)
    return mutation_outcome_summary(mutations).get("mutation_score_clean")
