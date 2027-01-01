"""Pure additive quality metrics for invariant evaluation.
Every helper here is standalone and conservative: missing inputs yield explicit
``measured: False`` / ``None`` values rather than fabricated passes.  Legacy
mutation and coverage fields are preserved alongside the additive metrics.
"""
from __future__ import annotations
import ast
import re
from . import mutant_outcomes as mo
SCHEMA_VERSION = 1
MAX_MATRIX_MUTANTS = 200
MAX_ATTRIBUTION_TESTS = 200
_WEAK_NAMES = frozenset({"True", "False", "None", "result", "out", "value"})
def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}
def _list(value: object) -> list:
    return list(value) if isinstance(value, (list, tuple)) else []
def _int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    return out
def _num(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except (TypeError, ValueError):
            return None
    return None
def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 3)
def _ratio_value(value: object) -> float | None:
    if isinstance(value, dict):
        for key in ("ratio", "coverage_ratio", "value"):
            got = _num(value.get(key))
            if got is not None:
                return round(got, 3)
        return None
    got = _num(value)
    return round(got, 3) if got is not None else None
# ---------------------------------------------------------------------------
# Per-test mutation kill matrix
# ---------------------------------------------------------------------------
def _eligible_test_names(tests: object) -> list[str]:
    names: list[str] = []
    for entry in _list(tests):
        if isinstance(entry, str):
            if entry and entry not in names:
                names.append(entry)
            continue
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or entry.get("test") or "").strip()
        if not name or name in names:
            continue
        if entry.get("guards"):
            continue
        if entry.get("flaky"):
            continue
        if entry.get("baseline_ok") is False:
            continue
        baseline = _dict(entry.get("baseline"))
        if baseline.get("ok") is False:
            continue
        names.append(name)
    return names
def mutation_kill_matrix(mutations: object = None,
                         tests: object = None) -> dict:
    """Summarize mutation outcomes and per-test kill diversity.
    Kills only count clean behavioral outcomes (``assertion_fail`` or
    ``behavioral_error``); timeout/import/collection/infra runs never count as
    kills or valid mutants.
    """
    records = [m for m in _list(mutations) if isinstance(m, dict)]
    attempted = len(records)
    applied = valid = caught = survivors = 0
    kill_count_by_test: dict[str, int] = {}
    mutant_killer_tests: dict[str, set[str]] = {}
    mutant_killers_list: list[dict] = []
    unattributed_kills = 0
    for index, record in enumerate(records):
        info = mo.classify_mutation_record(record)
        if info["applied"]:
            applied += 1
        if info["clean_valid"]:
            valid += 1
        if info["clean_caught"]:
            caught += 1
        else:
            if info["clean_valid"]:
                survivors += 1
        killers = sorted(set(info["killer_tests"]))
        if info["clean_caught"] and not killers:
            unattributed_kills += 1
        if killers:
            mutant_killer_tests[str(index)] = set(killers)
            for name in killers:
                kill_count_by_test[name] = kill_count_by_test.get(name, 0) + 1
        if len(mutant_killers_list) < MAX_MATRIX_MUTANTS:
            mutant_killers_list.append({
                "index": index,
                "killer_tests": killers[:MAX_ATTRIBUTION_TESTS],
                "clean_valid": bool(info["clean_valid"]),
                "clean_caught": bool(info["clean_caught"]),
            })
    eligible = _eligible_test_names(tests)
    if eligible:
        eligible_set = set(eligible)
        behavioral_killers = len(set(kill_count_by_test) & eligible_set)
        behavioral_test_ratio = _ratio(behavioral_killers, len(eligible))
    elif kill_count_by_test:
        behavioral_test_ratio = 1.0 if kill_count_by_test else None
    else:
        behavioral_test_ratio = None
    kill_vectors = {
        tuple(sorted(tests_for_mutant))
        for tests_for_mutant in mutant_killer_tests.values()
        if tests_for_mutant
    }
    max_kills = max(kill_count_by_test.values(), default=0)
    unique_killers = len(kill_count_by_test)
    single_test_kills_all = bool(
        valid > 0 and survivors == 0 and caught > 0
        and max_kills >= caught and caught == valid)
    summary = mo.mutation_outcome_summary(records)
    return {
        "schema_version": SCHEMA_VERSION,
        "mutations_attempted": attempted,
        "mutations_applied": applied,
        "mutations_invalid": int(summary.get("invalid") or 0),
        "mutations_valid": valid,
        "mutations_caught": caught,
        "valid_mutant_ratio": _ratio(valid, attempted) if attempted else None,
        "survivors": survivors,
        "survivor_indices": [
            row["index"] for row in mutant_killers_list
            if row["clean_valid"] and not row["clean_caught"]
        ],
        "kill_count_by_test": {
            name: kill_count_by_test[name] for name in sorted(kill_count_by_test)
        },
        "kill_matrix": {
            strain: sorted(tests_for)
            for strain, tests_for in sorted(mutant_killer_tests.items())
        },
        "mutant_killers": mutant_killers_list,
        "kill_matrix_bounded": attempted > MAX_MATRIX_MUTANTS,
        "unique_killers": unique_killers,
        "behavioral_test_ratio": behavioral_test_ratio,
        "max_kills_by_single_test": max_kills,
        "distinct_kill_vectors": len(kill_vectors),
        "single_test_kills_all": single_test_kills_all,
        "unattributed_kills": unattributed_kills,
        "mutation_score_clean": summary.get("mutation_score_clean"),
        "mutation_score_legacy": summary.get("mutation_score_legacy"),
        "outcome_summary": summary,
    }
# ---------------------------------------------------------------------------
# Executed assertions / vacuity (conservative)
# ---------------------------------------------------------------------------
def _is_weak_expr(test: ast.AST | None) -> bool:
    if isinstance(test, ast.BoolOp):
        return all(_is_weak_expr(value) for value in test.values)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_weak_expr(test.operand)
    if isinstance(test, ast.Name):
        return test.id in _WEAK_NAMES
    if isinstance(test, ast.Constant):
        return isinstance(test.value, (bool, type(None)))
    if isinstance(test, ast.Call):
        fn = test.func
        name = fn.id if isinstance(fn, ast.Name) else (
            fn.attr if isinstance(fn, ast.Attribute) else "")
        return name in ("isinstance", "bool", "hasattr")
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op = test.ops[0]
        comp = test.comparators[0]
        if isinstance(op, (ast.Is, ast.IsNot)) \
                and isinstance(comp, ast.Constant) \
                and comp.value is None:
            return True
    return False
def _simple_expr_key(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return "name:" + node.id
    if isinstance(node, ast.Attribute):
        base = _simple_expr_key(node.value)
        return f"{base}.{node.attr}" if base else None
    return None
def _is_vacuous_expr(test: ast.AST | None) -> bool:
    if isinstance(test, ast.Constant):
        return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_vacuous_expr(test.operand)
    if isinstance(test, ast.BoolOp):
        return all(_is_vacuous_expr(value) for value in test.values)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        left = _simple_expr_key(test.left)
        right = _simple_expr_key(test.comparators[0])
        if left and right and left == right:
            return True
        try:
            ast.literal_eval(test.left)
            ast.literal_eval(test.comparators[0])
            return True
        except (ValueError, TypeError, SyntaxError, MemoryError,
                RecursionError):
            pass
    return False
def _int_lines(value: object) -> set[int] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        for key in ("executed_lines", "lines", "executed"):
            if key in value:
                return _int_lines(value.get(key))
        return None
    if isinstance(value, (str, bytes)):
        return None
    if not isinstance(value, (list, tuple, set, frozenset)):
        return None
    out: set[int] = set()
    for item in value:
        if isinstance(item, bool):
            continue
        try:
            out.add(int(item))
        except (TypeError, ValueError):
            continue
    return out
def _test_executed_lines(entry: dict, executed_lines: object) -> set[int] | None:
    for key in ("executed_lines", "executed", "lines"):
        if key in entry:
            lines = _int_lines(entry.get(key))
            if lines is not None:
                return lines
    if isinstance(executed_lines, dict):
        candidates = [
            str(entry.get("name") or entry.get("test") or entry.get("id") or ""),
            str(entry.get("path") or ""),
            str(entry.get("file") or ""),
        ]
        for key in candidates:
            if key and key in executed_lines:
                lines = _int_lines(executed_lines.get(key))
                if lines is not None:
                    return lines
    elif executed_lines is not None:
        return _int_lines(executed_lines)
    return None
def executed_assertion_metrics(tests: object = None,
                               executed_lines: object = None) -> dict:
    """Measure executed/weak/vacuous assertions when AST and line data exist.
    Missing execution data is reported as unmeasured; static assertion counts
    are still exposed separately.  Vacuity detection is deliberately narrow
    (constant expressions, ``not``/boolean combinations of constants, and
    direct self-comparisons) so ordinary assertions are never flagged.
    """
    entries = [e for e in _list(tests) if isinstance(e, dict)]
    parsed_tests = 0
    scope_tests = 0
    static_assertions = 0
    weak_static = 0
    vacuous_static = 0
    exec_scope_static = 0
    executed_assertions = 0
    weak_executed = 0
    vacuous_executed = 0
    tests_without_executed = 0
    for entry in entries:
        code = entry.get("code")
        if not isinstance(code, str) or not code.strip():
            continue
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, TypeError):
            continue
        parsed_tests += 1
        nodes = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Assert)]
        lines = _test_executed_lines(entry, executed_lines)
        has_exec = lines is not None
        if has_exec:
            scope_tests += 1
        test_executed = 0
        for node in nodes:
            static_assertions += 1
            weak = _is_weak_expr(node.test)
            vacuous = _is_vacuous_expr(node.test)
            if weak:
                weak_static += 1
            if vacuous:
                vacuous_static += 1
            if not has_exec:
                continue
            exec_scope_static += 1
            line = getattr(node, "lineno", None)
            if isinstance(line, int) and line in lines:
                executed_assertions += 1
                test_executed += 1
                if weak:
                    weak_executed += 1
                if vacuous:
                    vacuous_executed += 1
        if has_exec and test_executed == 0:
            tests_without_executed += 1
    measured = scope_tests > 0
    return {
        "schema_version": SCHEMA_VERSION,
        "available": parsed_tests > 0,
        "measured": measured,
        "tests_parsed": parsed_tests,
        "tests_with_execution": scope_tests,
        "assertions_static": static_assertions,
        "weak_assertions_static": weak_static,
        "vacuous_assertions_static": vacuous_static,
        "weak_assertion_ratio_static": _ratio(weak_static,
                                               static_assertions),
        "vacuous_assertion_ratio_static": _ratio(vacuous_static,
                                                 static_assertions),
        "assertions_executed_scope": exec_scope_static,
        "assertions_executed": executed_assertions if measured else None,
        "weak_assertions_executed": weak_executed if measured else None,
        "vacuous_assertions_executed": vacuous_executed if measured else None,
        "executed_assertion_ratio": _ratio(executed_assertions,
                                           exec_scope_static)
        if measured else None,
        "weak_assertion_ratio_executed": _ratio(weak_executed,
                                                executed_assertions)
        if measured else None,
        "vacuous_assertion_ratio": _ratio(vacuous_executed,
                                          executed_assertions)
        if measured else None,
        "tests_without_executed_assertions": tests_without_executed
        if measured else None,
    }
# ---------------------------------------------------------------------------
# Static public-validation quality signals
# ---------------------------------------------------------------------------
def _case_signal(public_validation: dict) -> dict:
    res = public_validation.get("case_coverage")
    if not isinstance(res, dict):
        return {"measured": False, "total": 0, "satisfied": 0, "missing": 0,
                "ratio": None, "obligations": 0, "disabled": False}
    cov = _dict(res.get("coverage"))
    obligations = _list(res.get("obligations"))
    total = _int(cov.get("total"), 0) or len(obligations)
    satisfied = _int(cov.get("satisfied"), 0)
    missing = _int(cov.get("missing"), max(total - satisfied, 0))
    return {
        "measured": total > 0,
        "total": total,
        "satisfied": satisfied,
        "missing": missing,
        "ratio": _ratio(satisfied, total) if total > 0 else None,
        "obligations": total,
        "disabled": bool(res.get("disabled")),
    }
def _exercised_signal(public_validation: dict) -> dict:
    res = public_validation.get("exercised_coverage")
    if not isinstance(res, dict):
        stats: dict = {}
        available = False
    else:
        stats = _dict(res.get("stats"))
        available = bool(stats)
    enabled = stats.get("enabled") is not False if stats else False
    exports = _int(stats.get("exports"), 0)
    clauses = _int(stats.get("clauses"), 0)
    exports_exercised = _int(stats.get("exports_exercised"), 0)
    clauses_exercised = _int(stats.get("clauses_exercised"), 0)
    raises_clauses = _int(stats.get("raises_clauses"), 0)
    raises_exercised = _int(stats.get("raises_exercised"), 0)
    measured = bool(available and enabled and (exports > 0 or clauses > 0))
    return {
        "available": available,
        "measured": measured,
        "enabled": enabled,
        "tests": _int(stats.get("tests"), 0),
        "exports": exports,
        "exports_exercised": exports_exercised,
        "exports_missing": _int(stats.get("exports_missing"),
                                max(exports - exports_exercised, 0)),
        "clauses": clauses,
        "clauses_exercised": clauses_exercised,
        "clauses_missing": _int(stats.get("clauses_missing"),
                                max(clauses - clauses_exercised, 0)),
        "raises_clauses": raises_clauses,
        "raises_exercised": raises_exercised,
        "unlinked_calls": _int(stats.get("unlinked_calls"), 0),
        "unresolved_calls": _int(stats.get("unresolved_calls"), 0),
        "export_ratio": _ratio(exports_exercised, exports)
        if exports > 0 else None,
        "clause_ratio": _ratio(clauses_exercised, clauses)
        if clauses > 0 else None,
        "raises_ratio": _ratio(raises_exercised, raises_clauses)
        if raises_clauses > 0 else None,
    }
def _negative_signal(public_validation: dict) -> dict:
    res = public_validation.get("negative_isolation")
    stats = _dict(_dict(res).get("stats"))
    if not stats:
        return {"available": False, "measured": False}
    disabled = stats.get("enabled") is False
    domains = _int(stats.get("domains"), 0)
    negatives = _int(stats.get("negative_observations"), 0)
    concrete = _int(stats.get("concrete_negatives"), 0)
    return {
        "available": True,
        "measured": bool(not disabled and domains > 0),
        "disabled": disabled,
        "domains": domains,
        "domains_with_observations": _int(
            stats.get("domains_with_observations"), 0),
        "authoritative_predicates": _int(
            stats.get("authoritative_predicates"), 0),
        "advisory_predicates": _int(stats.get("advisory_predicates"), 0),
        "observations": _int(stats.get("observations"), 0),
        "positive_observations": _int(stats.get("positive_observations"), 0),
        "negative_observations": negatives,
        "concrete_negatives": concrete,
        "unresolved_negatives": _int(stats.get("unresolved_negatives"), 0),
        "isolated_predicates": _int(stats.get("isolated_predicates"), 0),
        "masked_predicates": _int(stats.get("masked_predicates"), 0),
        "missing_predicates": _int(stats.get("missing_predicates"), 0),
        "subsumed_predicates": _int(stats.get("subsumed_predicates"), 0),
        "has_negative": bool(negatives > 0 or concrete > 0),
        "has_positive": _int(stats.get("positive_observations"), 0) > 0,
    }
def _partition_signal(public_validation: dict) -> dict:
    res = public_validation.get("partition_coverage")
    stats = _dict(_dict(res).get("stats"))
    if not stats:
        return {"available": False, "measured": False, "disabled": False,
                "obligations": 0, "satisfied": 0, "missing": 0,
                "ratio": None, "blocking": 0, "warnings": 0}
    disabled = bool(stats.get("disabled"))
    obligations = _int(stats.get("obligations"), 0)
    satisfied = _int(stats.get("satisfied"), 0)
    missing = _int(stats.get("missing"), max(obligations - satisfied, 0))
    return {
        "available": True,
        "measured": bool(not disabled and obligations > 0),
        "disabled": disabled,
        "obligations": obligations,
        "satisfied": satisfied,
        "missing": missing,
        "ratio": _ratio(satisfied, obligations) if obligations > 0 else None,
        "blocking": _int(stats.get("blocking"), 0),
        "warnings": _int(stats.get("warnings"), 0),
    }
def _assertion_signal(public_validation: dict) -> dict:
    res = public_validation.get("assertion_quality")
    stats = _dict(_dict(res).get("stats"))
    assertions = _int(stats.get("assertions"), 0)
    weak = _int(stats.get("weak"), 0)
    relational = _int(stats.get("relational"), 0)
    typing = _dict(_dict(res).get("typing"))
    return {
        "measured": assertions > 0,
        "tests": _int(stats.get("tests"), 0),
        "assertions": assertions,
        "weak": weak,
        "relational": relational,
        "literal_expected": _int(stats.get("literal_expected"), 0),
        "literal_with_formula": _int(stats.get("literal_with_formula"), 0),
        "exception_checks": _int(stats.get("exception_checks"), 0),
        "weak_assertion_ratio": _ratio(weak, assertions)
        if assertions > 0 else None,
        "relational_assertion_ratio": _ratio(relational, assertions)
        if assertions > 0 else None,
        "typing": {
            "test_functions": _int(typing.get("test_functions"), 0),
            "fully_annotated_test_functions": _int(
                typing.get("fully_annotated_test_functions"), 0),
        },
    }
def public_validation_quality(public_validation: object = None) -> dict:
    """Extract static quality signals from public validator results/stats."""
    pv = _dict(public_validation)
    available = bool(pv)
    case = _case_signal(pv)
    exercised = _exercised_signal(pv)
    negative = _negative_signal(pv)
    partition = _partition_signal(pv)
    assertion = _assertion_signal(pv)
    obligations_total = case["obligations"] + partition["obligations"]
    obligations_satisfied = case["satisfied"] + partition["satisfied"]
    obligations_missing = case["missing"] + partition["missing"]
    obligations = {
        "measured": bool(obligations_total > 0),
        "case": case["obligations"],
        "partition": partition["obligations"],
        "total": obligations_total,
        "satisfied": obligations_satisfied,
        "missing": obligations_missing,
        "ratio": _ratio(obligations_satisfied, obligations_total)
        if obligations_total > 0 else None,
        "case_measured": bool(case["measured"]),
        "partition_measured": bool(partition["measured"]),
    }
    test_quality = _dict(pv.get("test_quality"))
    tq_blocking = _list(test_quality.get("blocking"))
    tq_warnings = _list(test_quality.get("warnings"))
    contradiction_count = sum(
        1 for item in tq_blocking
        if isinstance(item, dict)
        and "contradict" in str(item.get("rule") or ""))
    return {
        "schema_version": SCHEMA_VERSION,
        "available": available,
        "measured": bool(
            case["measured"] or exercised["measured"]
            or negative.get("measured") or partition["measured"]
            or assertion["measured"]),
        "ok": pv.get("ok") if isinstance(pv.get("ok"), bool) else None,
        "case_coverage": case,
        "exercised_coverage": exercised,
        "negative_profile": negative,
        "partition_profile": partition,
        "assertion_profile": assertion,
        "obligations": obligations,
        "weak_assertion_ratio": assertion["weak_assertion_ratio"],
        "relational_assertion_ratio":
            assertion["relational_assertion_ratio"],
        "test_quality": {
            "blocking": len(tq_blocking),
            "warnings": len(tq_warnings),
            "contradiction_count": contradiction_count,
        },
        "blocking_count": len(_list(pv.get("blocking"))),
        "warning_count": len(_list(pv.get("warnings"))),
    }
# ---------------------------------------------------------------------------
# Coverage adapter (legacy traditional coverage preserved)
# ---------------------------------------------------------------------------
def _norm_path(value: object) -> str:
    text = str(value or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text
def _file_metric(files: dict, kind: str) -> float | None:
    covered_sum = 0
    executable_sum = 0
    have_counts = False
    ratio_sum = 0.0
    ratio_count = 0
    for entry in files.values():
        if not isinstance(entry, dict):
            continue
        ratio = None
        for key in (f"{kind}_ratio", f"{kind}Ratio"):
            if key in entry:
                ratio = _ratio_value(entry.get(key))
                if ratio is not None:
                    break
        nested = _dict(entry.get(kind))
        if ratio is None and nested:
            ratio = _ratio_value(nested.get("ratio"))
        covered = _num(entry.get(f"{kind}_covered"))
        if covered is None and nested:
            covered = _num(nested.get("covered"))
        executable = _num(entry.get(f"{kind}_executable"))
        if executable is None and nested:
            executable = _num(nested.get("executable"))
        if covered is not None and executable is not None and executable > 0:
            covered_sum += int(covered)
            executable_sum += int(executable)
            have_counts = True
        if ratio is not None:
            ratio_sum += ratio
            ratio_count += 1
    if have_counts and executable_sum > 0:
        return round(covered_sum / executable_sum, 3)
    if ratio_count > 0:
        return round(ratio_sum / ratio_count, 3)
    return None
def _overall_metric(coverage: dict, kind: str) -> float | None:
    direct_keys = {
        "body": ("body_ratio", "bodyRatio", "body_coverage_ratio"),
        "branch": ("branch_ratio", "branchRatio", "branch_coverage_ratio",
                   "arc_ratio"),
    }[kind]
    for key in direct_keys:
        if key in coverage:
            got = _ratio_value(coverage.get(key))
            if got is not None:
                return got
    nested_keys = {
        "body": ("body", "body_coverage"),
        "branch": ("branch", "branch_coverage", "arc_coverage", "arc"),
    }[kind]
    for key in nested_keys:
        if key in coverage:
            got = _ratio_value(coverage.get(key))
            if got is not None:
                return got
    return None
def _find_file_entry(files: dict, target: str) -> dict | None:
    norm = _norm_path(target)
    if norm in files and isinstance(files[norm], dict):
        return files[norm]
    for key, entry in files.items():
        if not isinstance(entry, dict):
            continue
        norm_key = _norm_path(key)
        if norm and (norm_key == norm or norm_key.endswith("/" + norm)
                     or norm.endswith("/" + norm_key)):
            return entry
    return None
def coverage_quality_summary(coverage: object = None,
                             coverage_targets: object = None) -> dict:
    """Adapt coverage dicts into legacy + body/branch/target summaries."""
    cov = _dict(coverage)
    files = _dict(cov.get("files"))
    legacy_ratio = _ratio_value(cov.get("ratio"))
    target_reached = cov.get("target_reached")
    if not isinstance(target_reached, bool):
        target_reached = None
    targets_raw = cov.get("targets")
    if not targets_raw:
        targets_raw = cov.get("coverage_targets")
    if not targets_raw:
        targets_raw = coverage_targets
    targets: list[str] = []
    for item in _list(targets_raw):
        norm = _norm_path(item)
        if norm and norm not in targets:
            targets.append(norm)
    if not targets and files:
        targets = sorted(_norm_path(key) for key in files)
    body_ratio = _overall_metric(cov, "body")
    if body_ratio is None and files:
        body_ratio = _file_metric(files, "body")
    branch_ratio = _overall_metric(cov, "branch")
    if branch_ratio is None and files:
        branch_ratio = _file_metric(files, "branch")
    details: list[dict] = []
    covered_targets = 0
    measured_targets = 0
    missing_targets: list[str] = []
    uncovered_targets: list[str] = []
    for target in targets[:100]:
        entry = _find_file_entry(files, target)
        if entry is None:
            status = "missing"
            missing_targets.append(target)
            if len(details) < 100:
                details.append({"path": target, "status": status})
            continue
        covered = _int(entry.get("covered"), 0)
        executable = _int(entry.get("executable"), 0)
        ratio = _ratio_value(entry.get("ratio"))
        if ratio is None and executable > 0:
            ratio = round(covered / executable, 3)
        if executable <= 0 and ratio is None:
            status = "unmeasured"
        elif covered > 0 or (ratio is not None and ratio > 0):
            status = "covered"
            covered_targets += 1
        else:
            status = "uncovered"
            uncovered_targets.append(target)
        if status != "unmeasured":
            measured_targets += 1
        details.append({
            "path": target,
            "status": status,
            "covered": covered,
            "executable": executable,
            "ratio": ratio,
            "body_ratio": _file_metric({target: entry}, "body"),
            "branch_ratio": _file_metric({target: entry}, "branch"),
        })
    targets_total = len(targets)
    partial_targets = bool(
        targets_total > 0 and covered_targets > 0
        and (covered_targets < targets_total
             or measured_targets < targets_total
             or bool(missing_targets)))
    all_targets_covered = bool(
        targets_total > 0 and covered_targets == targets_total
        and not missing_targets)
    measured = bool(legacy_ratio is not None or files
                    or body_ratio is not None or branch_ratio is not None)
    traditional = {
        "ratio": legacy_ratio,
        "target_reached": target_reached,
        "files": files,
        "targets": targets,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "measured": measured,
        "ratio": legacy_ratio,
        "target_reached": target_reached,
        "traditional_ratio": legacy_ratio,
        "traditional_target_reached": target_reached,
        "traditional": traditional,
        "body_ratio": body_ratio,
        "body_measured": body_ratio is not None,
        "branch_ratio": branch_ratio,
        "branch_measured": branch_ratio is not None,
        "targets_total": targets_total,
        "targets_measured": measured_targets,
        "targets_covered": covered_targets,
        "targets_missing": len(missing_targets),
        "missing_targets": missing_targets,
        "uncovered_targets": uncovered_targets,
        "partial_targets": partial_targets,
        "all_targets_covered": all_targets_covered,
        "target_details": details,
    }
# ---------------------------------------------------------------------------
# Per-invariant attribution
# ---------------------------------------------------------------------------
def _inv_ids(value: object) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple, set, frozenset)):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip() \
                    and item.strip() not in out:
                out.append(item.strip())
        return out
    return []
def _test_invariant_metadata(entry: dict) -> list[str]:
    out: list[str] = []
    scopes = [entry]
    if isinstance(entry.get("metadata"), dict):
        scopes.append(entry["metadata"])
    for scope in scopes:
        for key in ("invariant_id", "invariant", "invariants",
                    "invariant_ids", "source_invariant"):
            for value in _inv_ids(scope.get(key)):
                if value not in out:
                    out.append(value)
    return out
def _normalize_invariants(invariants: object) -> list[str]:
    ids: list[str] = []
    if isinstance(invariants, dict):
        for key in invariants:
            text = str(key).strip()
            if text and text not in ids:
                ids.append(text)
        return ids
    for index, item in enumerate(_list(invariants)):
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("id") or item.get("invariant_id")
                       or item.get("name") or "").strip()
        else:
            text = ""
        if text and text not in ids:
            ids.append(text)
    return ids
def _name_invariant_matches(name: str, invariants: list[str]) -> list[str]:
    if not name or not invariants:
        return []
    matches: list[str] = []
    low_name = name.lower()
    for iid in invariants:
        token = re.escape(iid.lower())
        if re.search(rf"(?<![a-z0-9]){token}(?![a-z0-9])", low_name):
            matches.append(iid)
    if len(matches) <= 1:
        return matches
    longest = max(len(iid) for iid in matches)
    top = [iid for iid in matches if len(iid) == longest]
    return top if len(top) == 1 else []
def _parse_kill_matrix(kill_matrix: object) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not isinstance(kill_matrix, dict):
        return out
    def _add(test: object, value: object) -> None:
        name = str(test or "").strip()
        if not name:
            return
        slot = out.setdefault(name, {"count": 0, "mutants": set()})
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            slot["count"] = max(slot["count"], int(value))
        elif isinstance(value, (list, tuple, set, frozenset)):
            mutants = {str(v) for v in value}
            slot["mutants"].update(mutants)
            slot["count"] = max(slot["count"], len(slot["mutants"]))
        elif isinstance(value, dict):
            if "mutants" in value or "mutant_ids" in value \
                    or "killed" in value:
                raw = value.get("mutants")
                if raw is None:
                    raw = value.get("mutant_ids")
                if raw is None:
                    raw = value.get("killed")
                if isinstance(raw, (list, tuple, set, frozenset)):
                    slot["mutants"].update(str(v) for v in raw)
            for key in ("count", "kills", "kill_count"):
                num = _num(value.get(key))
                if num is not None:
                    slot["count"] = max(slot["count"], int(num))
            slot["count"] = max(slot["count"], len(slot["mutants"]))
        else:
            num = _num(value)
            if num is not None:
                slot["count"] = max(slot["count"], int(num))
    mapping = kill_matrix.get("kill_count_by_test")
    if not isinstance(mapping, dict):
        mapping = kill_matrix
    for test, value in mapping.items():
        _add(test, value)
    return out
def _mutation_kill_map(mutations: object) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for index, record in enumerate(
            [m for m in _list(mutations) if isinstance(m, dict)]):
        info = mo.classify_mutation_record(record)
        if not info["clean_caught"]:
            continue
        for test in info["killer_tests"]:
            slot = out.setdefault(test, {"count": 0, "mutants": set()})
            slot["mutants"].add(str(index))
            slot["count"] = len(slot["mutants"])
    return out
def per_invariant_attribution(tests: object = None,
                              invariants: object = None,
                              mutations: object = None,
                              kill_matrix: object = None) -> dict:
    """Attribute tests and clean kills to invariants where evidence allows."""
    test_entries = [e for e in _list(tests)]
    entries: list[dict] = []
    for entry in test_entries:
        if isinstance(entry, dict):
            entries.append(entry)
        elif isinstance(entry, str):
            entries.append({"name": entry})
    inv_ids = _normalize_invariants(invariants)
    if not inv_ids:
        for entry in entries:
            for iid in _test_invariant_metadata(entry):
                if iid not in inv_ids:
                    inv_ids.append(iid)
    kill_map = _parse_kill_matrix(kill_matrix)
    for test, info in _mutation_kill_map(mutations).items():
        slot = kill_map.setdefault(test, {"count": 0, "mutants": set()})
        slot["mutants"].update(info["mutants"])
        slot["count"] = max(slot["count"], len(slot["mutants"]))
    attribution: dict[str, list[str]] = {iid: [] for iid in inv_ids}
    sources: dict[str, set[str]] = {iid: set() for iid in inv_ids}
    test_names: list[str] = []
    for entry in entries:
        name = str(entry.get("name") or entry.get("test") or "").strip()
        if name and name not in test_names:
            test_names.append(name)
        if not name:
            continue
        meta_ids = [iid for iid in _test_invariant_metadata(entry)
                    if iid in attribution]
        if meta_ids:
            for iid in meta_ids:
                if name not in attribution[iid]:
                    attribution[iid].append(name)
                sources[iid].add("metadata")
            continue
        matches = _name_invariant_matches(name, inv_ids)
        for iid in matches:
            if name not in attribution[iid]:
                attribution[iid].append(name)
            sources[iid].add("name")
    attributed_tests: set[str] = set()
    for names in attribution.values():
        attributed_tests.update(names)
    invariants_out: dict[str, dict] = {}
    with_tests = 0
    with_kills = 0
    for iid in inv_ids:
        names = sorted(attribution.get(iid) or [])
        kill_total = 0
        mutants_killed: set[str] = set()
        killers = 0
        for name in names:
            info = kill_map.get(name)
            if not info:
                continue
            count = info["count"] or len(info["mutants"])
            if count > 0:
                killers += 1
                kill_total += count
            mutants_killed.update(info["mutants"])
        has_tests = bool(names)
        has_kills = bool(killers > 0 or kill_total > 0)
        if has_tests:
            with_tests += 1
        if has_kills:
            with_kills += 1
        invariants_out[iid] = {
            "invariant_id": iid,
            "tests": names[:MAX_ATTRIBUTION_TESTS],
            "test_count": len(names),
            "kill_count": kill_total,
            "unique_killers": killers,
            "mutants_killed": sorted(mutants_killed, key=lambda x: (
                int(x) if x.isdigit() else 10**9, x)),
            "has_tests": has_tests,
            "has_kills": has_kills,
            "sources": sorted(sources.get(iid) or []),
        }
    unattributed_tests = sorted(
        name for name in test_names if name not in attributed_tests)
    unattributed_kills = sum(
        max(info.get("count") or 0, len(info.get("mutants") or ()))
        for name, info in kill_map.items()
        if name not in attributed_tests)
    measured = bool(inv_ids and attributed_tests)
    return {
        "schema_version": SCHEMA_VERSION,
        "measured": measured,
        "invariants": invariants_out,
        "invariants_with_tests": with_tests,
        "invariants_with_kills": with_kills,
        "attributed_tests": sorted(attributed_tests),
        "unattributed_tests": unattributed_tests,
        "unattributed_kills": unattributed_kills,
    }
# ---------------------------------------------------------------------------
# Semantic audit summary
# ---------------------------------------------------------------------------
def audit_quality_summary(audit_meta: object = None) -> dict:
    """Summarize semantic audit cleanliness, explicitly marking unmeasured."""
    meta = _dict(audit_meta)
    available = bool(meta)
    semantic_keys = any(key.startswith("semantic_")
                        or key in ("revision_unverified_findings",
                                   "tests_changed")
                        for key in meta)
    enabled = meta.get("semantic_enabled")
    enabled_flag = enabled if isinstance(enabled, bool) else None
    called = bool(meta.get("semantic_called"))
    parse_ok = bool(meta.get("semantic_parse_ok"))
    unverified_list = _list(meta.get("semantic_unverified_tests"))
    contradiction_list = _list(meta.get("semantic_contradiction_details"))
    contradictions = _int(meta.get("semantic_trace_contradictions"),
                          len(contradiction_list))
    if contradiction_list and contradictions < len(contradiction_list):
        contradictions = len(contradiction_list)
    revision_unverified = _list(meta.get("revision_unverified_findings"))
    pass_errors = _list(meta.get("semantic_pass_errors"))
    unmatched = _list(meta.get("semantic_unmatched_reports"))
    measured = bool(
        available and semantic_keys and enabled_flag is not False
        and (called or parse_ok or pass_errors))
    clean = None
    if measured:
        clean = bool(
            parse_ok and not unverified_list and contradictions == 0
            and not revision_unverified and not pass_errors
            and not unmatched)
    return {
        "schema_version": SCHEMA_VERSION,
        "available": available,
        "measured": measured,
        "clean": clean,
        "semantic_enabled": enabled_flag,
        "semantic_called": called,
        "semantic_parse_ok": parse_ok,
        "semantic_passes_run": _int(meta.get("semantic_passes_run"), 0),
        "semantic_passes_configured": _int(
            meta.get("semantic_passes_configured"), 0),
        "unverified_tests": unverified_list,
        "unverified_count": len(unverified_list),
        "contradiction_count": contradictions,
        "revision_unverified_count": len(revision_unverified),
        "semantic_pass_errors": pass_errors,
        "unmatched_reports": unmatched,
        "semantic_assertion_coverage_ratio": _num(
            meta.get("semantic_assertion_coverage_ratio")),
        "patches_applied": len(_list(meta.get("patches_applied"))),
        "tests_changed": len(_list(meta.get("tests_changed"))),
    }
