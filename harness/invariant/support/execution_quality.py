"""Additive evaluation-quality integration helpers for invariant runs.

These helpers are purely additive: legacy mutation fields, legacy coverage keys,
legacy verdict/pass/strict semantics and legacy report schemas stay unchanged.
They persist bounded rich mutant outcomes (clean vs legacy scoring), adapt
body/branch coverage from ``coverage_arcs``, optionally run suite isolation
checks behind an environment flag (default off), and assemble additive quality
scorecards/summaries.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import coverage_arcs as _coverage_arcs
from . import mutant_outcomes as _mutant_outcomes
from . import quality_metrics as _quality_metrics
from . import quality_scorecard as _quality_scorecard

SCHEMA_VERSION = 1
MUTANT_TAIL_CHARS = 240
MAX_SUITE_NAMES = 50
_MAX_ERROR_CHARS = 300
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_SUITE_ENV = "INVARIANT_SUITE_CHECKS"
_TIER_NAMES = ("Q0", "Q1", "Q2", "Q3")


def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _ratio(numerator: object, denominator: object) -> float | None:
    try:
        num = float(numerator)
        den = float(denominator)
    except (TypeError, ValueError):
        return None
    if den <= 0:
        return None
    return round(num / den, 3)


def _first_value(*values: object) -> object:
    for value in values:
        if value is not None:
            return value
    return None


def _bounded_text(value: object, limit: int = MUTANT_TAIL_CHARS) -> str:
    text = str(value or "")
    if limit <= 0 or len(text) <= limit:
        return text
    return text[-limit:]


def _bounded_name(value: object, limit: int = MUTANT_TAIL_CHARS) -> str:
    text = str(value or "")
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _bounded_names(items: object, limit: int = MAX_SUITE_NAMES) -> list[str]:
    if not isinstance(items, (list, tuple)):
        return []
    out: list[str] = []
    for item in items[:limit]:
        text = _bounded_name(item)
        if text and text not in out:
            out.append(text)
    return out


# ---------------------------------------------------------------------------
# Rich mutant outcomes and clean metrics
# ---------------------------------------------------------------------------
def mutant_run_record(test_name: object, legacy_result: object,
                      raw_result: object = None) -> dict:
    """Build one bounded rich mutation run record.

    The legacy ``test`` and ``result`` fields keep their previous values.
    ``outcome`` is classified via ``mutant_outcomes.classify_mutant_run`` so
    timeout/infra/import/collection failures are distinguishable from
    assertion/behavioral failures; the runtime tail is truncated.
    """
    raw = raw_result if isinstance(raw_result, dict) else None
    legacy = str(legacy_result or "")
    if raw is not None:
        outcome = _mutant_outcomes.classify_mutant_run(raw)
        rc_value = raw.get("rc")
        rc = rc_value if isinstance(rc_value, int) and not isinstance(
            rc_value, bool) else None
        raw_tail = raw.get("tail")
        if raw_tail is None:
            raw_tail = raw.get("output")
        if raw_tail is None:
            raw_tail = raw.get("stderr")
        tail = _bounded_text(raw_tail)
    else:
        label = legacy.strip().lower()
        outcome = {
            "pass": "pass",
            "invalid": "import_error",
            "fail": "assertion_fail",
        }.get(label, "behavioral_error")
        rc = None
        tail = ""
    record = {
        "test": str(test_name or ""),
        "result": legacy,
        "outcome": outcome,
        "rc": rc,
    }
    if tail:
        record["tail"] = tail
    return record


def attach_mutation_quality(result: object, mutations: object = None,
                            tests: object = None) -> object:
    """Attach additive clean-outcome and kill-matrix summaries to a result."""
    if not isinstance(result, dict):
        return result
    records = mutations if isinstance(mutations, (list, tuple)) \
        else result.get("mutations")
    test_entries = tests if isinstance(tests, (list, tuple)) \
        else result.get("tests")
    summary = _mutant_outcomes.mutation_outcome_summary(records or [])
    metrics = _quality_metrics.mutation_kill_matrix(
        records or [], test_entries or [])
    result["mutation_outcome_summary"] = summary
    result["mutation_metrics"] = metrics
    result["mutation_score_clean"] = summary.get("mutation_score_clean")
    return result


def attach_execution_quality_fields(execution: object,
                                    source: object = None) -> object:
    """Copy/preserve additive mutation, suite and order metrics onto execution.

    Raw mutation details may later be trimmed for report size; the bounded
    summaries computed here are preserved on the execution mapping.
    """
    if not isinstance(execution, dict):
        return execution
    src = source if isinstance(source, dict) else {}
    temp: dict = {}
    if isinstance(src.get("mutations"), (list, tuple)):
        temp = {"mutations": list(src.get("mutations") or []),
                "tests": list(src.get("tests") or [])}
        attach_mutation_quality(temp)
        for key in ("mutation_outcome_summary", "mutation_metrics",
                    "mutation_score_clean"):
            if src.get(key) is None and temp.get(key) is not None:
                execution[key] = temp[key]
    for key in ("mutation_outcome_summary", "mutation_metrics",
                "mutation_score_clean", "source_mutation_smoke",
                "suite_checks", "combined_suite_pass", "order_isolation"):
        value = src.get(key)
        if value is not None:
            execution[key] = value
    return execution


# ---------------------------------------------------------------------------
# Coverage adapter: legacy keys + body/branch line_fallback
# ---------------------------------------------------------------------------
def executable_lines(path: object) -> set[int]:
    """Compiled executable line numbers for one target path (legacy)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError, TypeError):
        return set()
    return _executable_lines_from_text(text, path)


def _executable_lines_from_text(text: str, path: object) -> set[int]:
    try:
        code = compile(text, str(path), "exec")
    except (SyntaxError, ValueError):
        return set()
    lines: set[int] = set()
    stack = [code]
    while stack:
        current = stack.pop()
        try:
            for _, _, lineno in current.co_lines():
                if lineno:
                    lines.add(lineno)
        except AttributeError:  # pragma: no cover - older python
            pass
        for const in current.co_consts:
            if hasattr(const, "co_lines"):
                stack.append(const)
    return lines


def _relative_target(path: Path, ws: Path) -> str:
    try:
        return path.relative_to(ws).as_posix()
    except ValueError:
        try:
            return path.relative_to(ws.resolve()).as_posix()
        except ValueError:
            return path.as_posix()


def coverage_of(executed: object, ws: object, targets: object) -> dict:
    """Legacy coverage dict extended additively with body/branch metrics.

    Legacy keys ``files`` (covered/executable/ratio), ``ratio`` and
    ``target_reached`` keep their previous values.  Body-line and
    branch/arc metrics are added per file and in aggregate; since the runtime
    tracer only yields executed lines, branch coverage uses the documented
    ``line_fallback`` approximation.
    """
    ws_path = Path(ws)  # type: ignore[arg-type]
    exec_norm: dict[Path, set[int]] = {}
    if isinstance(executed, dict):
        for key, value in executed.items():
            try:
                path = Path(key)
                if not path.is_absolute():
                    path = ws_path / path
                exec_norm[path.resolve()] = set(value)
            except (OSError, TypeError, ValueError):
                continue
    files: dict[str, dict] = {}
    covered_total = exec_total = 0
    body_cov = body_exec = branch_cov = branch_total = 0
    body_measured = branch_measured = False
    for target in targets or []:
        tp = Path(target).resolve()  # type: ignore[arg-type]
        hit = exec_norm.get(tp, set())
        try:
            text = tp.read_text(encoding="utf-8", errors="replace")
        except (OSError, UnicodeError):
            text = None
        executable = _executable_lines_from_text(text, tp) \
            if text is not None else set()
        if not executable:
            continue
        covered = len(hit & executable)
        sorted_hit = sorted(hit)
        body = _coverage_arcs.body_coverage_from_source(
            text, sorted_hit, filename=str(tp)) if text is not None \
            else {"supported": False, "body_covered": 0,
                  "body_executable": 0, "body_ratio": None,
                  "body_target_reached": False}
        branch = _coverage_arcs.branch_coverage_from_source(
            text, executed_lines=sorted_hit, filename=str(tp)) \
            if text is not None else {
                "supported": False, "mode": "line_fallback",
                "approximate": True, "branches_covered": 0,
                "branches_total": 0, "branch_ratio": None,
                "branch_target_reached": False}
        record = {
            "covered": covered,
            "executable": len(executable),
            "ratio": round(covered / len(executable), 3),
            "body_covered": _int(body.get("body_covered")),
            "body_executable": _int(body.get("body_executable")),
            "body_ratio": body.get("body_ratio"),
            "body_target_reached": bool(body.get("body_target_reached")),
            "body_supported": bool(body.get("supported")),
            "branch_covered": _int(branch.get("branches_covered")),
            "branch_total": _int(branch.get("branches_total")),
            "branch_ratio": branch.get("branch_ratio"),
            "branch_target_reached": bool(
                branch.get("branch_target_reached")),
            "branch_mode": branch.get("mode"),
            "branch_approximate": bool(branch.get("approximate")),
            "branch_supported": bool(branch.get("supported")),
        }
        files[_relative_target(tp, ws_path)] = record
        covered_total += covered
        exec_total += len(executable)
        if body.get("supported"):
            body_measured = True
            body_cov += record["body_covered"]
            body_exec += record["body_executable"]
        if branch.get("supported"):
            branch_measured = True
            branch_cov += record["branch_covered"]
            branch_total += record["branch_total"]
    return {
        "files": files,
        "ratio": round(covered_total / exec_total, 3)
        if exec_total else None,
        "target_reached": any(v["covered"] > 0 for v in files.values()),
        "targets": sorted(files.keys()),
        "body_covered": body_cov,
        "body_executable": body_exec,
        "body_ratio": round(body_cov / body_exec, 3)
        if body_exec > 0 else None,
        "body_measured": bool(body_measured and body_exec > 0),
        "body_target_reached": any(
            v.get("body_target_reached") for v in files.values()),
        "branch_covered": branch_cov,
        "branch_total": branch_total,
        "branch_ratio": round(branch_cov / branch_total, 3)
        if branch_total > 0 else None,
        "branch_measured": bool(branch_measured and branch_total > 0),
        "branch_target_reached": any(
            v.get("branch_target_reached") for v in files.values()),
        "branch_mode": "line_fallback",
        "branch_approximate": True,
        "coverage_mode": "line_fallback",
    }


def coverage_targets(workspace: object, invariant: object = None,
                     legacy_targets: object = None,
                     extra_targets: object = None,
                     contract: object = None,
                     invariants: object = None) -> list[Path]:
    """Union legacy target paths with generic invariant/contract targets."""
    refs: list[str] = []
    for item in legacy_targets or []:
        refs.append(str(item))
    extra_refs: list[str] = []
    if isinstance(extra_targets, (list, tuple)):
        for item in extra_targets:
            if item:
                extra_refs.append(str(item))
    inv_input = invariants
    if inv_input is None and isinstance(invariant, dict):
        inv_input = [invariant]
    collected = _coverage_arcs.collect_target_files(
        workspace=workspace, contract=contract, invariants=inv_input,
        workspace_paths=refs, extra_targets=extra_refs)
    return [Path(p) for p in collected]


def collect_relative_targets(workspace: object, contract: object = None,
                             invariants: object = None,
                             extra_targets: object = None) -> list[str]:
    """Relative posix paths for the union target files (bounded, sorted)."""
    root = Path(workspace)  # type: ignore[arg-type]
    files = coverage_targets(
        workspace=workspace, invariant=None,
        legacy_targets=None, extra_targets=extra_targets,
        contract=contract, invariants=invariants)
    return sorted({_relative_target(path.resolve(), root.resolve())
                   for path in files})[: _coverage_arcs.MAX_TARGET_REFS]


# ---------------------------------------------------------------------------
# Optional suite isolation checks (default off; no default runtime cost)
# ---------------------------------------------------------------------------
def suite_checks_enabled(value: object = None) -> bool:
    raw = os.environ.get(_SUITE_ENV, "0") if value is None else value
    if isinstance(raw, bool):
        return raw
    return str(raw or "").strip().lower() in _TRUE_VALUES


def suite_quality_summary(suite: object) -> dict:
    """Bounded summary of ``suite_checks.check_suite_isolation`` output."""
    data = _dict(suite)
    return {
        "schema_version": SCHEMA_VERSION,
        "measured": bool(data.get("ok") is not None or data.get("file_count")),
        "enabled": True,
        "ok": bool(data.get("ok")),
        "combined_ok": bool(data.get("combined_ok")),
        "reverse_order_ok": bool(data.get("reverse_order_ok")),
        "repeat_ok": bool(data.get("repeat_ok")),
        "order_dependent": bool(data.get("order_dependent")),
        "order_parseable": bool(data.get("order_parseable")),
        "repeat_unstable": bool(data.get("repeat_unstable")),
        "order_dependent_tests": _bounded_names(
            data.get("order_dependent_tests")),
        "flaky_tests": _bounded_names(data.get("flaky_tests")),
        "combined_failures": _bounded_names(data.get("combined_failures")),
        "reverse_failures": _bounded_names(data.get("reverse_failures")),
        "repeat_failures": _bounded_names(data.get("repeat_failures")),
        "file_count": _int(data.get("file_count")),
        "files": _bounded_names(data.get("files")),
        "errors": [
            _bounded_name(item, _MAX_ERROR_CHARS)
            for item in _bounded_names(data.get("errors"))
        ],
    }


def unmeasured_suite_status() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "measured": False,
        "enabled": False,
        "ok": None,
        "combined_ok": None,
        "reverse_order_ok": None,
        "repeat_ok": None,
        "order_dependent": None,
        "flaky_tests": [],
        "reason": "suite_checks_not_run",
    }


def maybe_attach_suite_checks(result: object, scratch: object, good: object,
                              timeout: float) -> object:
    """Run optional combined/reverse/repeat suite checks when env-flagged."""
    if not suite_checks_enabled() or not isinstance(result, dict):
        return result
    files: list[object] = []
    for item in good or []:
        if isinstance(item, dict) and item.get("file") is not None:
            files.append(item["file"])
    if not files:
        return result
    from . import suite_checks as _suite_checks
    try:
        suite = _suite_checks.check_suite_isolation(
            files, scratch, timeout=timeout)
    except (OSError, ValueError, TypeError, RuntimeError):
        return result
    summary = suite_quality_summary(suite)
    result["suite_checks"] = summary
    result["combined_suite_pass"] = bool(summary.get("combined_ok"))
    failures = len(summary.get("order_dependent_tests") or []) + len(
        summary.get("flaky_tests") or [])
    result["order_isolation"] = {
        "measured": True,
        "ok": bool(summary.get("ok")),
        "reversed_ok": bool(summary.get("reverse_order_ok")),
        "repeat_ok": bool(summary.get("repeat_ok")),
        "failures": failures,
    }
    return result


# ---------------------------------------------------------------------------
# Public-validation static profile aggregation
# ---------------------------------------------------------------------------
def public_validation_static_stats(public_validation: object = None) -> dict:
    return _quality_metrics.public_validation_quality(
        public_validation if isinstance(public_validation, dict) else None)


def _sum_numeric(entries: list[dict], key: str) -> int:
    return sum(_int(_dict(entry).get(key)) for entry in entries)


def aggregate_public_validation_quality(entries: object) -> dict:
    """Aggregate already-computed static quality profiles across invariants."""
    items = [e for e in entries or [] if isinstance(e, dict) and e.get(
        "available")] if isinstance(entries, (list, tuple)) else []
    if not items:
        return public_validation_static_stats(None)
    measured = any(bool(item.get("measured")) for item in items)
    ok_values = [item.get("ok") for item in items
                 if isinstance(item.get("ok"), bool)]
    ok = all(ok_values) if ok_values else None
    case_items = [_dict(item.get("case_coverage")) for item in items]
    ex_items = [_dict(item.get("exercised_coverage")) for item in items]
    neg_items = [_dict(item.get("negative_profile")) for item in items]
    part_items = [_dict(item.get("partition_profile")) for item in items]
    assert_items = [_dict(item.get("assertion_profile")) for item in items]
    oblig_items = [_dict(item.get("obligations")) for item in items]
    tq_items = [_dict(item.get("test_quality")) for item in items]

    case_total = _sum_numeric(case_items, "total")
    case_satisfied = _sum_numeric(case_items, "satisfied")
    case_missing = _sum_numeric(case_items, "missing")
    case = {
        "measured": any(bool(x.get("measured")) for x in case_items),
        "total": case_total,
        "satisfied": case_satisfied,
        "missing": case_missing,
        "ratio": _ratio(case_satisfied, case_total),
        "obligations": _sum_numeric(case_items, "obligations"),
        "disabled": bool(case_items) and all(
            bool(x.get("disabled")) for x in case_items),
    }
    exercised = {
        "available": any(bool(x.get("available")) for x in ex_items),
        "measured": any(bool(x.get("measured")) for x in ex_items),
        "enabled": any(bool(x.get("enabled")) for x in ex_items),
        "tests": _sum_numeric(ex_items, "tests"),
        "exports": _sum_numeric(ex_items, "exports"),
        "exports_exercised": _sum_numeric(ex_items, "exports_exercised"),
        "exports_missing": _sum_numeric(ex_items, "exports_missing"),
        "clauses": _sum_numeric(ex_items, "clauses"),
        "clauses_exercised": _sum_numeric(ex_items, "clauses_exercised"),
        "clauses_missing": _sum_numeric(ex_items, "clauses_missing"),
        "raises_clauses": _sum_numeric(ex_items, "raises_clauses"),
        "raises_exercised": _sum_numeric(ex_items, "raises_exercised"),
        "unlinked_calls": _sum_numeric(ex_items, "unlinked_calls"),
        "unresolved_calls": _sum_numeric(ex_items, "unresolved_calls"),
    }
    exercised["export_ratio"] = _ratio(
        exercised["exports_exercised"], exercised["exports"])
    exercised["clause_ratio"] = _ratio(
        exercised["clauses_exercised"], exercised["clauses"])
    exercised["raises_ratio"] = _ratio(
        exercised["raises_exercised"], exercised["raises_clauses"])
    negative = {
        "available": any(bool(x.get("available")) for x in neg_items),
        "measured": any(bool(x.get("measured")) for x in neg_items),
        "disabled": bool(neg_items) and all(
            bool(x.get("disabled")) for x in neg_items),
        "domains": _sum_numeric(neg_items, "domains"),
        "domains_with_observations": _sum_numeric(
            neg_items, "domains_with_observations"),
        "authoritative_predicates": _sum_numeric(
            neg_items, "authoritative_predicates"),
        "advisory_predicates": _sum_numeric(neg_items, "advisory_predicates"),
        "observations": _sum_numeric(neg_items, "observations"),
        "positive_observations": _sum_numeric(
            neg_items, "positive_observations"),
        "negative_observations": _sum_numeric(
            neg_items, "negative_observations"),
        "concrete_negatives": _sum_numeric(neg_items, "concrete_negatives"),
        "unresolved_negatives": _sum_numeric(
            neg_items, "unresolved_negatives"),
        "isolated_predicates": _sum_numeric(
            neg_items, "isolated_predicates"),
        "masked_predicates": _sum_numeric(neg_items, "masked_predicates"),
        "missing_predicates": _sum_numeric(neg_items, "missing_predicates"),
        "subsumed_predicates": _sum_numeric(neg_items, "subsumed_predicates"),
        "has_negative": any(bool(x.get("has_negative")) for x in neg_items),
        "has_positive": any(bool(x.get("has_positive")) for x in neg_items),
    }
    part_obs = _sum_numeric(part_items, "obligations")
    part_sat = _sum_numeric(part_items, "satisfied")
    partition = {
        "available": any(bool(x.get("available")) for x in part_items),
        "measured": any(bool(x.get("measured")) for x in part_items),
        "disabled": bool(part_items) and all(
            bool(x.get("disabled")) for x in part_items),
        "obligations": part_obs,
        "satisfied": part_sat,
        "missing": _sum_numeric(part_items, "missing"),
        "ratio": _ratio(part_sat, part_obs),
        "blocking": _sum_numeric(part_items, "blocking"),
        "warnings": _sum_numeric(part_items, "warnings"),
    }
    assertions_total = _sum_numeric(assert_items, "assertions")
    weak_total = _sum_numeric(assert_items, "weak")
    relational_total = _sum_numeric(assert_items, "relational")
    assertion = {
        "measured": any(bool(x.get("measured")) for x in assert_items),
        "tests": _sum_numeric(assert_items, "tests"),
        "assertions": assertions_total,
        "weak": weak_total,
        "relational": relational_total,
        "literal_expected": _sum_numeric(assert_items, "literal_expected"),
        "literal_with_formula": _sum_numeric(
            assert_items, "literal_with_formula"),
        "exception_checks": _sum_numeric(assert_items, "exception_checks"),
        "weak_assertion_ratio": _ratio(weak_total, assertions_total),
        "relational_assertion_ratio": _ratio(
            relational_total, assertions_total),
        "typing": {
            "test_functions": sum(
                _int(_dict(x.get("typing")).get("test_functions"))
                for x in assert_items),
            "fully_annotated_test_functions": sum(
                _int(_dict(x.get("typing")).get(
                    "fully_annotated_test_functions"))
                for x in assert_items),
        },
    }
    oblig_case = _sum_numeric(oblig_items, "case")
    oblig_part = _sum_numeric(oblig_items, "partition")
    oblig_total = _sum_numeric(oblig_items, "total")
    oblig_sat = _sum_numeric(oblig_items, "satisfied")
    obligations = {
        "measured": any(bool(x.get("measured")) for x in oblig_items),
        "case": oblig_case,
        "partition": oblig_part,
        "total": oblig_total,
        "satisfied": oblig_sat,
        "missing": _sum_numeric(oblig_items, "missing"),
        "ratio": _ratio(oblig_sat, oblig_total),
        "case_measured": any(bool(x.get("case_measured")) for x in oblig_items),
        "partition_measured": any(
            bool(x.get("partition_measured")) for x in oblig_items),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "available": True,
        "measured": measured,
        "ok": ok,
        "case_coverage": case,
        "exercised_coverage": exercised,
        "negative_profile": negative,
        "partition_profile": partition,
        "assertion_profile": assertion,
        "obligations": obligations,
        "weak_assertion_ratio": assertion["weak_assertion_ratio"],
        "relational_assertion_ratio": assertion[
            "relational_assertion_ratio"],
        "test_quality": {
            "blocking": sum(_int(x.get("blocking")) for x in tq_items),
            "warnings": sum(_int(x.get("warnings")) for x in tq_items),
            "contradiction_count": sum(
                _int(x.get("contradiction_count")) for x in tq_items),
        },
        "blocking_count": _sum_numeric(items, "blocking_count"),
        "warning_count": _sum_numeric(items, "warning_count"),
    }


# ---------------------------------------------------------------------------
# Scorecard / summary assembly
# ---------------------------------------------------------------------------
def _suite_from_execution(execution: dict) -> dict | None:
    suite = execution.get("suite_checks")
    if isinstance(suite, dict) and suite.get("measured") is True:
        return suite
    return None


def report_quality_scorecard(report: object, *, tests: object = None,
                             audit_meta: object = None,
                             public_validation_quality: object = None
                             ) -> dict:
    """Compute the additive Q0-Q3 scorecard from report + execution metrics."""
    report_d = _dict(report)
    execution = _dict(report_d.get("execution"))
    metrics: dict = {}
    summary = execution.get("mutation_outcome_summary")
    if isinstance(summary, dict):
        metrics["mutation_outcome_summary"] = summary
    mutation_metrics = execution.get("mutation_metrics")
    if isinstance(mutation_metrics, dict):
        metrics["mutation_metrics"] = mutation_metrics
    pv_quality = public_validation_quality \
        if isinstance(public_validation_quality, dict) \
        else report_d.get("public_validation_quality")
    if not isinstance(pv_quality, dict):
        entries: list[dict] = []
        for entry in ((report_d.get("generated_tests") or {}).get(
                "per_invariant") or []):
            if not isinstance(entry, dict):
                continue
            pv = entry.get("public_validator")
            if isinstance(pv, dict) and isinstance(
                    pv.get("static_quality"), dict):
                entries.append(pv["static_quality"])
        pv_quality = aggregate_public_validation_quality(entries)
    if isinstance(pv_quality, dict):
        metrics["public_validation_quality"] = pv_quality
    suite = _suite_from_execution(execution)
    if suite is not None:
        metrics["suite_checks"] = suite
        combined = execution.get("combined_suite_pass")
        if not isinstance(combined, bool):
            combined = suite.get("combined_ok")
        if isinstance(combined, bool):
            metrics["combined_suite_pass"] = combined
        order = execution.get("order_isolation")
        if isinstance(order, dict):
            metrics["order_isolation"] = order
        else:
            metrics["order_isolation"] = {
                "measured": True,
                "ok": suite.get("ok"),
                "reversed_ok": suite.get("reverse_order_ok"),
                "repeat_ok": suite.get("repeat_ok"),
                "failures": len(suite.get("order_dependent_tests") or [])
                + len(suite.get("flaky_tests") or []),
            }
    else:
        metrics["suite_checks"] = unmeasured_suite_status()
    if isinstance(execution.get("source_mutation_smoke"), dict):
        metrics["source_mutation_smoke"] = execution["source_mutation_smoke"]
    audit = audit_meta if isinstance(audit_meta, dict) else None
    if audit is None:
        audit = _dict((_dict(report_d.get("generated_tests"))).get(
            "test_audit"))
    test_entries = tests if isinstance(tests, (list, tuple)) \
        else execution.get("tests")
    coverage = execution.get("coverage") \
        if isinstance(execution.get("coverage"), dict) else None
    coverage_targets = coverage.get("targets") \
        if isinstance(coverage, dict) else None
    return _quality_scorecard.compute_quality_scorecard(
        report=report_d, execution=execution, metrics=metrics,
        mutation_metrics=mutation_metrics
        if isinstance(mutation_metrics, dict) else None,
        coverage=coverage, coverage_targets=coverage_targets,
        public_validation=None, tests=test_entries, audit_meta=audit)


def execution_quality_summary(execution: object = None, *,
                              scorecard: object = None,
                              report: object = None) -> dict:
    """Bounded additive quality summary attached as execution['quality']."""
    ex = _dict(execution)
    report_d = _dict(report)
    if not ex:
        ex = _dict(report_d.get("execution"))
    score = scorecard if isinstance(scorecard, dict) \
        else _dict(report_d.get("quality_scorecard"))
    summary = _dict(ex.get("mutation_outcome_summary"))
    metrics = _dict(ex.get("mutation_metrics"))
    if not summary and isinstance(metrics.get("outcome_summary"), dict):
        summary = metrics["outcome_summary"]
    coverage = _dict(ex.get("coverage"))
    coverage_summary = _quality_metrics.coverage_quality_summary(coverage) \
        if coverage else {}
    pvq = _dict(report_d.get("public_validation_quality"))
    suite = _suite_from_execution(ex)
    gate_counts = {"pass": 0, "fail": 0, "unmeasured": 0,
                   "not_applicable": 0}
    for gate in _dict(score.get("gates")).values():
        if isinstance(gate, dict):
            status = str(gate.get("status") or "")
            if status in gate_counts:
                gate_counts[status] += 1
    body_ratio = _first_value(
        coverage_summary.get("body_ratio"), coverage.get("body_ratio"))
    branch_ratio = _first_value(
        coverage_summary.get("branch_ratio"), coverage.get("branch_ratio"))
    return {
        "schema_version": SCHEMA_VERSION,
        "measured": bool(summary or metrics or coverage or pvq or suite),
        "mutation_score": ex.get("mutation_score"),
        "mutation_score_legacy": _first_value(
            summary.get("mutation_score_legacy"),
            metrics.get("mutation_score_legacy")),
        "mutation_score_clean": _first_value(
            ex.get("mutation_score_clean"),
            summary.get("mutation_score_clean"),
            metrics.get("mutation_score_clean")),
        "valid_mutants": ex.get("valid_mutants"),
        "caught_mutants": ex.get("caught_mutants"),
        "valid_mutants_clean": _first_value(
            summary.get("valid_clean"), summary.get("valid_mutants_clean")),
        "caught_mutants_clean": _first_value(
            summary.get("caught_clean"), summary.get("caught_mutants_clean")),
        "survivors_clean": summary.get("survivors_clean"),
        "valid_mutant_ratio": metrics.get("valid_mutant_ratio"),
        "timeout_count": summary.get("timeout_count"),
        "infra_error_count": summary.get("infra_error_count"),
        "import_error_count": summary.get("import_error_count"),
        "collection_error_count": summary.get("collection_error_count"),
        "assertion_fail_count": summary.get("assertion_fail_count"),
        "behavioral_error_count": summary.get("behavioral_error_count"),
        "unique_killers": metrics.get("unique_killers"),
        "distinct_kill_vectors": metrics.get("distinct_kill_vectors"),
        "behavioral_test_ratio": metrics.get("behavioral_test_ratio"),
        "max_kills_by_single_test": metrics.get("max_kills_by_single_test"),
        "single_test_kills_all": metrics.get("single_test_kills_all"),
        "coverage_ratio": coverage.get("ratio"),
        "coverage_target_reached": coverage.get("target_reached"),
        "body_ratio": body_ratio,
        "branch_ratio": branch_ratio,
        "branch_mode": _first_value(
            coverage.get("branch_mode"),
            "line_fallback" if branch_ratio is not None else None),
        "public_validation_measured": bool(pvq.get("measured")),
        "weak_assertion_ratio": pvq.get("weak_assertion_ratio"),
        "obligation_ratio": _dict(pvq.get("obligations")).get("ratio"),
        "partition_ratio": _dict(pvq.get("partition_profile")).get("ratio"),
        "suite_checks_measured": bool(
            suite and suite.get("measured") is True),
        "suite_checks_ok": suite.get("ok") if suite else None,
        "quality_tier": score.get("tier") if score else None,
        "quality_reason_count": len(score.get("reasons") or [])
        if score else None,
        "quality_gate_counts": gate_counts,
    }


def row_quality_metrics(report: object) -> dict:
    """Flat additive row metrics for benchmark summaries (JSON-safe)."""
    report_d = _dict(report)
    ex = _dict(report_d.get("execution"))
    score = _dict(report_d.get("quality_scorecard"))
    quality = _dict(ex.get("quality"))
    summary = _dict(ex.get("mutation_outcome_summary"))
    metrics = _dict(ex.get("mutation_metrics"))
    if not summary and isinstance(metrics.get("outcome_summary"), dict):
        summary = metrics["outcome_summary"]
    coverage = _dict(ex.get("coverage"))
    coverage_summary = _quality_metrics.coverage_quality_summary(coverage) \
        if coverage else {}
    pvq = _dict(report_d.get("public_validation_quality"))
    suite = _suite_from_execution(ex)
    tier = _first_value(score.get("tier"), quality.get("quality_tier"))
    if tier not in _TIER_NAMES:
        tier = None
    branch_ratio = _first_value(
        coverage_summary.get("branch_ratio"), coverage.get("branch_ratio"))
    return {
        "quality_tier": tier,
        "quality_reason_count": len(score.get("reasons") or [])
        if score else quality.get("quality_reason_count"),
        "quality_schema_version": score.get("schema_version") or
        quality.get("schema_version"),
        "mutation_score_clean": _first_value(
            ex.get("mutation_score_clean"),
            summary.get("mutation_score_clean"),
            metrics.get("mutation_score_clean")),
        "mutation_valid_clean": summary.get("valid_clean"),
        "mutation_caught_clean": summary.get("caught_clean"),
        "mutation_survivors_clean": summary.get("survivors_clean"),
        "mutation_valid_mutant_ratio": metrics.get("valid_mutant_ratio"),
        "mutation_timeout_count": summary.get("timeout_count"),
        "mutation_infra_error_count": summary.get("infra_error_count"),
        "mutation_import_error_count": summary.get("import_error_count"),
        "mutation_collection_error_count": summary.get(
            "collection_error_count"),
        "mutation_unique_killers": metrics.get("unique_killers"),
        "mutation_distinct_kill_vectors": metrics.get("distinct_kill_vectors"),
        "mutation_behavioral_test_ratio": metrics.get(
            "behavioral_test_ratio"),
        "mutation_max_kills_by_single_test": metrics.get(
            "max_kills_by_single_test"),
        "mutation_single_test_kills_all": metrics.get(
            "single_test_kills_all"),
        "coverage_ratio": coverage.get("ratio"),
        "coverage_target_reached": coverage.get("target_reached"),
        "coverage_body_ratio": _first_value(
            coverage_summary.get("body_ratio"), coverage.get("body_ratio")),
        "coverage_branch_ratio": branch_ratio,
        "coverage_branch_mode": _first_value(
            coverage.get("branch_mode"),
            "line_fallback" if branch_ratio is not None else None),
        "public_validation_measured": bool(pvq.get("measured")),
        "public_validation_weak_assertion_ratio": pvq.get(
            "weak_assertion_ratio"),
        "public_validation_obligation_ratio": _dict(
            pvq.get("obligations")).get("ratio"),
        "suite_checks_measured": bool(
            suite and suite.get("measured") is True),
        "suite_checks_ok": suite.get("ok") if suite else None,
    }
