"""Composite deterministic public-only preflight for generated tests.

Runs the Phase 1 deterministic checks in a stable order and returns
JSON-safe, deterministically sorted diagnostics.  Assertion linting is not
re-run here because ``deterministic_semantics`` already invokes it; the
orchestrator composes only the pure-call oracle, validation-row grounding, and
(by default) raw parametrize schema checks.

Feature flags:
* ``preflight`` (default True) disables the whole pipeline.
* ``preflight_oracle`` (default True) controls the pure-call oracle.
* ``validation_grounding`` (default True) controls raises-row grounding.
* ``parametrize_schema`` (default True) controls raw schema diagnostics;
  callers that already validated processed pytest schema can turn it off to
  avoid duplicate reporting.
"""
from __future__ import annotations

import json

from . import preflight_oracle
from . import pytest_static
from . import recovery_guidance
from . import validation_grounding

_TRUTHY_FALSE = frozenset({"", "0", "false", "no", "off"})
_SCHEMA_ERRORS = (
    ValueError, TypeError, SyntaxError, RecursionError, OverflowError,
    MemoryError, StopIteration, AttributeError,
)


def _flag(features: object, key: str, default: bool = True) -> bool:
    if not isinstance(features, dict) or key not in features:
        return bool(default)
    value = features.get(key)
    if isinstance(value, str):
        return value.strip().lower() not in _TRUTHY_FALSE
    return bool(value)


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if value != value:
            return "nan"
        if value == float("inf"):
            return "inf"
        if value == float("-inf"):
            return "-inf"
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_json_safe(item) for item in value]
        return sorted(items, key=lambda item: _stable_dump(item))
    if isinstance(value, dict):
        return {str(key): _json_safe(item)
                for key, item in sorted(value.items(),
                                        key=lambda kv: str(kv[0]))}
    return repr(value)


def _stable_dump(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def _diag_key(item: dict) -> tuple:
    line = item.get("line")
    row_index = item.get("row_index")
    return (
        str(item.get("test") or ""),
        str(item.get("function") or ""),
        int(line) if isinstance(line, int) and not isinstance(line, bool)
        else 0,
        int(row_index) if isinstance(row_index, int)
        and not isinstance(row_index, bool) else 0,
        str(item.get("rule") or ""),
        str(item.get("message") or ""),
        _stable_dump(item),
    )


def _dedupe_sorted(items: object) -> list[dict]:
    seen: set[tuple] = set()
    out: list[dict] = []
    if not isinstance(items, (list, tuple)):
        return out
    for raw in items:
        if isinstance(raw, dict):
            item = _json_safe(raw)
        elif raw is None:
            continue
        else:
            item = {"test": "", "rule": "", "message": str(raw)}
        if not isinstance(item, dict):
            continue
        key = (str(item.get("test") or ""), str(item.get("rule") or ""),
               str(item.get("message") or ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    out.sort(key=_diag_key)
    return out


def _invariant_entries(invariants: object, invariant: object) -> list[dict]:
    out: list[dict] = []
    if isinstance(invariants, dict):
        out.append(invariants)
    elif isinstance(invariants, (list, tuple)):
        out.extend(item for item in invariants if isinstance(item, dict))
    if isinstance(invariant, dict) and invariant not in out:
        out.append(invariant)
    return out


def _schema_step(tests: list[dict], features: dict, enabled: bool):
    if not enabled:
        return [], [], {"enabled": False, "checked_tests": 0,
                        "blocking": 0, "warnings": 0}
    try:
        res = pytest_static.raw_parametrize_schema_problems(tests)
    except _SCHEMA_ERRORS:
        issue = {
            "test": "", "rule": "parametrize_schema_error",
            "message": "raw parametrize schema analysis failed",
        }
        return [issue], [], {"enabled": True, "checked_tests": len(tests),
                             "blocking": 1, "warnings": 0}
    blocking = [item for item in res.get("blocking") or []
                if isinstance(item, dict)]
    warnings = [item for item in res.get("warnings") or []
                if isinstance(item, dict)]
    stats = {
        "enabled": True,
        "checked_tests": int(res.get("checked_tests") or 0),
        "blocking": len(blocking),
        "warnings": len(warnings),
    }
    return blocking, warnings, stats


_RECOVERY_HINTS = {
    "contradictory_result_assertions": (
        "reconcile the conflicting expectations for the same call and row "
        "against the public contract/invariant; correct or remove only the "
        "offending expectation"),
    "test_internal_expression_error": (
        "fix the test-local expression so it does not raise for the row "
        "inputs"),
    "ungrounded_exception_row": (
        "use a row that violates a stated public rejection predicate or "
        "remove the unsupported raises expectation"),
    "invented_invalid_input_bound": (
        "remove the invented rejection bound or cite an explicit public "
        "predicate that rejects the row"),
    "ambiguous_validation_contract": (
        "ground the rejection in an explicit public predicate/rule or keep "
        "the warning advisory"),
}


def recovery_hint(issue: object) -> str:
    """Return a short generic repair hint for one preflight diagnostic."""
    rule = str((issue or {}).get("rule") or "") if isinstance(issue, dict) \
        else ""
    if rule in _RECOVERY_HINTS:
        return _RECOVERY_HINTS[rule]
    if rule.startswith("parametrize_"):
        return ("fix pytest.mark.parametrize argnames/rows/ids to a valid "
                "literal schema")
    hint = recovery_guidance.hint_for(issue)
    return hint or "fix the reported deterministic public preflight issue"


def recovery_diagnostics(source: object, *, max_items: int = 16) -> list[dict]:
    """Adapt preflight result/issues into compact structured recovery items."""
    if isinstance(source, dict):
        raw = list(source.get("blocking") or []) + list(
            source.get("warnings") or [])
    elif isinstance(source, (list, tuple)):
        raw = list(source)
    else:
        raw = []
    limit = max_items if isinstance(max_items, int) and max_items > 0 else 16
    out: list[dict] = []
    seen: set[tuple] = set()
    for item in _dedupe_sorted(raw):
        key = (str(item.get("test") or ""), str(item.get("rule") or ""),
               str(item.get("message") or ""))
        if key in seen:
            continue
        seen.add(key)
        entry = {
            "test": str(item.get("test") or ""),
            "rule": str(item.get("rule") or ""),
            "message": str(item.get("message") or ""),
            "recovery_hint": recovery_hint(item),
        }
        if item.get("line") is not None:
            entry["line"] = item["line"]
        if item.get("excerpt"):
            entry["excerpt"] = item["excerpt"]
        out.append(entry)
        if len(out) >= limit:
            break
    return out


preflight_recovery_diagnostics = recovery_diagnostics


def preflight_tests(tests: list[dict], contract: object = None,
                    invariants: object = None,
                    invariant: dict | None = None,
                    features: dict | None = None) -> dict:
    """Run deterministic public preflight checks over *tests*.

    Returns ``{ok, blocking, warnings, findings, evidence, stats, rules}``
    with JSON-safe diagnostics sorted deterministically.
    """
    entries = [item for item in (tests or []) if isinstance(item, dict)]
    feats = dict(features) if isinstance(features, dict) else {}
    master = _flag(feats, "preflight", True)
    oracle_enabled = master and _flag(feats, "preflight_oracle", True) \
        and _flag(feats, "oracle", True)
    grounding_enabled = master and _flag(feats, "validation_grounding", True)
    schema_enabled = master and _flag(feats, "parametrize_schema", True)

    schema_blocking: list[dict] = []
    schema_warnings: list[dict] = []
    schema_stats: dict = {"enabled": False, "checked_tests": 0,
                          "blocking": 0, "warnings": 0}
    if schema_enabled:
        schema_blocking, schema_warnings, schema_stats = _schema_step(
            entries, feats, True)

    oracle_blocking: list[dict] = []
    oracle_warnings: list[dict] = []
    oracle_stats: dict = {"enabled": False}
    if oracle_enabled:
        oracle_res = preflight_oracle.preflight_oracle_problems(
            entries, contract=contract,
            invariants=invariants, features=feats)
        oracle_blocking = list(oracle_res.get("blocking") or [])
        oracle_warnings = list(oracle_res.get("warnings") or [])
        oracle_stats = dict(oracle_res.get("stats") or {})
        oracle_stats["enabled"] = True

    grounding_blocking: list[dict] = []
    grounding_warnings: list[dict] = []
    grounding_evidence: list[dict] = []
    grounding_stats: dict = {"enabled": False}
    if grounding_enabled:
        inv_entries = _invariant_entries(invariants, invariant)
        grounding_res = validation_grounding.validation_grounding_problems(
            entries, contract=contract, invariants=inv_entries,
            features=feats)
        grounding_blocking = list(grounding_res.get("blocking") or [])
        grounding_warnings = list(grounding_res.get("warnings") or [])
        grounding_evidence = list(grounding_res.get("evidence") or [])
        grounding_stats = dict(grounding_res.get("stats") or {})
        grounding_stats["enabled"] = True

    blocking = _dedupe_sorted(
        schema_blocking + oracle_blocking + grounding_blocking)
    warnings = _dedupe_sorted(
        schema_warnings + oracle_warnings + grounding_warnings)
    findings = sorted(blocking + warnings, key=_diag_key)
    evidence = _dedupe_sorted(grounding_evidence)
    rules = sorted({str(item.get("rule") or "") for item in blocking + warnings
                    if item.get("rule")})
    stats = {
        "enabled": bool(master),
        "tests": len(entries),
        "blocking": len(blocking),
        "warnings": len(warnings),
        "schema": _json_safe(schema_stats),
        "preflight_oracle": _json_safe(oracle_stats),
        "validation_grounding": _json_safe(grounding_stats),
    }
    return {
        "ok": not blocking,
        "blocking": blocking,
        "warnings": warnings,
        "findings": findings,
        "evidence": evidence,
        "stats": _json_safe(stats),
        "rules": rules,
    }
