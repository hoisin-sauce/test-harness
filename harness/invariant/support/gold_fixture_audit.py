"""Read-only CPU self-audit for case fixtures with gold mutations.

The audit applies every declared gold mutation to an in-memory copy of the
case's ``gold_files`` using the same find/replace semantics as workspace
editing, verifies the mutated Python files compile, and optionally evaluates
the case's ``gold_tests`` against each mutant to verify the gold tests catch
it.  Nothing under the repository is modified: evaluation materializes the
files under a temporary workspace that is always removed.

Generic output rule ids are stable strings suitable for tests and benches.
A mutant that cannot be applied, fails to compile, or is not caught by the
gold tests is a fixture problem; it is never treated as a successful kill.
"""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath

DEFAULT_MAX_MUTANTS = 64
DEFAULT_MAX_ERRORS = 200
DEFAULT_TIMEOUT_S = 30.0

# Evaluation outcomes treated as a caught (valid) mutant.
CAUGHT_OUTCOMES = frozenset({
    "assertion_fail", "behavioral_error", "fail", "caught", "killed",
})
# Evaluation outcomes that put a mutant outside the valid denominator.
INVALID_OUTCOMES = frozenset({
    "timeout", "import_error", "collection_error", "infra_error",
    "no_tests", "invalid",
})
PASS_OUTCOMES = frozenset({"pass", "survived", "survivor"})

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_]+")


class FixtureEditError(ValueError):
    """Raised when a fixture mutation edit cannot be applied cleanly."""

    def __init__(self, rule: str, detail: str):
        super().__init__(detail)
        self.rule = rule
        self.detail = detail


def _text(value: object, limit: int = 240) -> str:
    return " ".join(str(value or "").split())[:limit]


def _safe_rel_path(rel: object) -> str:
    raw = str(rel or "").replace("\\", "/")
    if not raw:
        raise FixtureEditError("edit_invalid", "edit path is empty")
    cleaned = raw.lstrip("/")
    pure = PurePosixPath(cleaned)
    if not cleaned or pure.is_absolute() or ".." in pure.parts \
            or ":" in pure.parts[0]:
        raise FixtureEditError("edit_escape", f"edit path escapes: {raw!r}")
    return pure.as_posix()


def apply_fixture_edits(files: dict[str, str], edits: list) -> dict[str, str]:
    """Return a mutated copy of ``files`` or raise ``FixtureEditError``.

    Semantics mirror workspace edit application: each edit replaces the first
    occurrence of non-empty ``find`` in an existing relative file.  Escaping,
    missing files, absent ``find`` text, invalid edit objects, and no-op edits
    fail closed with a stable rule id.
    """
    if not isinstance(files, dict):
        raise FixtureEditError("edit_invalid", "gold_files is not a mapping")
    if not isinstance(edits, list) or not edits:
        raise FixtureEditError("edit_invalid", "mutation has no edits")
    out = dict(files)
    changed = False
    for edit in edits:
        if not isinstance(edit, dict):
            raise FixtureEditError("edit_invalid", "edit is not an object")
        rel = _safe_rel_path(edit.get("path"))
        find_raw = edit.get("find")
        repl_raw = edit.get("replace")
        find = "" if find_raw is None else str(find_raw)
        repl = "" if repl_raw is None else str(repl_raw)
        if not find:
            raise FixtureEditError("edit_invalid", "edit needs non-empty find")
        if rel not in out:
            raise FixtureEditError(
                "edit_missing_file", f"no such gold file: {rel}")
        text = out[rel]
        if find not in text:
            raise FixtureEditError(
                "edit_not_found", f"find text not present in {rel}")
        new_text = text.replace(find, repl, 1)
        if new_text != text:
            changed = True
        out[rel] = new_text
    if not changed:
        raise FixtureEditError(
            "mutation_not_applied", "edits left all gold files unchanged")
    return out


def _apply_or_error(files: dict[str, str], edits: list,
                    apply_fn) -> tuple[dict[str, str] | None, dict | None]:
    if apply_fn is None:
        try:
            return apply_fixture_edits(files, edits), None
        except FixtureEditError as exc:
            return None, {"rule": exc.rule, "detail": _text(exc.detail)}
    try:
        result = apply_fn(files, edits)
    except FixtureEditError as exc:
        return None, {"rule": exc.rule, "detail": _text(exc.detail)}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError,
            UnicodeError, AttributeError) as exc:
        return None, {
            "rule": "mutation_apply_failed",
            "detail": _text(f"{type(exc).__name__}: {exc}"),
        }
    if result is None:
        return None, {
            "rule": "mutation_apply_failed",
            "detail": "apply_fn returned None",
        }
    if not isinstance(result, dict):
        return None, {
            "rule": "mutation_apply_failed",
            "detail": "apply_fn returned a non-mapping result",
        }
    if result == files:
        return None, {
            "rule": "mutation_not_applied",
            "detail": "edits left all gold files unchanged",
        }
    return dict(result), None


def _compile_error(files: dict[str, str]) -> str:
    for rel in sorted(files):
        text = files.get(rel)
        if not str(rel).endswith(".py") or not isinstance(text, str):
            continue
        try:
            compile(text, str(rel), "exec")
        except SyntaxError as exc:
            return f"{rel}: line {exc.lineno}: {exc.msg}"
        except ValueError as exc:
            return f"{rel}: invalid source: {exc}"
    return ""


def _materialize(root: Path, files: dict[str, str]) -> None:
    for rel, text in sorted(files.items()):
        clean = _safe_rel_path(rel)
        target = (root / clean).resolve()
        root_resolved = root.resolve()
        if root_resolved not in target.parents and target != root_resolved:
            raise ValueError(f"workspace path escapes: {rel!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(text or ""), encoding="utf-8")


def _write_gold_tests(scratch: Path, gold_tests: list) -> Path:
    tests_dir = scratch / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    for index, test in enumerate(gold_tests):
        if not isinstance(test, dict):
            raise ValueError("gold test is not an object")
        code = str(test.get("code") or "")
        if not code.strip():
            raise ValueError("gold test has empty code")
        name = _SAFE_NAME_RE.sub("_", str(test.get("name") or "test"))
        path = tests_dir / f"test_fixture_{index:03d}_{name}.py"
        path.write_text(code, encoding="utf-8")
    return tests_dir


def _classify_pytest_result(result: dict) -> dict:
    if not isinstance(result, dict):
        return {"outcome": "infra_error", "valid": False, "caught": False}
    ok = bool(result.get("ok"))
    rc = result.get("rc")
    tail = str(result.get("tail") or "")
    lower = tail.lower()
    if ok:
        return {"outcome": "pass", "valid": True, "caught": False}
    if rc is None and "timeout" in lower:
        return {"outcome": "timeout", "valid": False, "caught": False}
    if rc is None:
        return {"outcome": "infra_error", "valid": False, "caught": False}
    markers = ("errors during collection", "error collecting",
               "ModuleNotFoundError", "ImportError", "SyntaxError",
               "IndentationError")
    if any(m in tail for m in markers):
        return {"outcome": "import_error", "valid": False, "caught": False}
    if rc in (2, 3, 4, 5):
        outcome = "no_tests" if rc == 5 else "collection_error"
        return {"outcome": outcome, "valid": False, "caught": False}
    if rc == 1:
        if "AssertionError" in tail or "E   assert" in tail \
                or "\nassert " in tail:
            return {"outcome": "assertion_fail", "valid": True,
                    "caught": True}
        return {"outcome": "behavioral_error", "valid": True, "caught": True}
    return {"outcome": "infra_error", "valid": False, "caught": False}


def _normalize_eval_result(raw: object) -> dict:
    if isinstance(raw, bool):
        if raw:
            return {"outcome": "assertion_fail", "valid": True,
                    "caught": True}
        return {"outcome": "pass", "valid": True, "caught": False}
    if isinstance(raw, str):
        outcome = raw.strip().lower()
        if outcome in INVALID_OUTCOMES:
            return {"outcome": outcome, "valid": False, "caught": False}
        if outcome in CAUGHT_OUTCOMES:
            return {"outcome": outcome, "valid": True, "caught": True}
        if outcome in PASS_OUTCOMES:
            return {"outcome": "pass", "valid": True, "caught": False}
        return {"outcome": "infra_error", "valid": False, "caught": False}
    if not isinstance(raw, dict):
        return {"outcome": "infra_error", "valid": False, "caught": False}
    outcome = str(raw.get("outcome") or "").strip().lower()
    if outcome in INVALID_OUTCOMES:
        return {"outcome": outcome, "valid": False, "caught": False}
    explicit_valid = raw.get("valid")
    valid = bool(explicit_valid) if isinstance(explicit_valid, bool) else True
    if outcome and not valid:
        return {"outcome": outcome, "valid": False, "caught": False}
    explicit_caught = raw.get("caught")
    if isinstance(explicit_caught, bool):
        caught = explicit_caught
    elif outcome in CAUGHT_OUTCOMES:
        caught = True
    else:
        caught = False
    if outcome in PASS_OUTCOMES:
        caught = False
    if not valid:
        caught = False
    return {
        "outcome": outcome or ("caught" if caught else "pass"),
        "valid": valid,
        "caught": bool(valid and caught),
    }


class _DefaultEvaluator:
    """Run the case gold tests against materialized mutant files in temp."""

    def __init__(self, case: dict, gold_files: dict[str, str],
                 gold_tests: list, *, timeout: float,
                 work_root: Path | None):
        self.case = case
        self.gold_files = dict(gold_files)
        self.gold_tests = list(gold_tests)
        self.timeout = timeout
        self.work_root = work_root
        self.scratch: Path | None = None
        self.tests_dir: Path | None = None
        self.baseline = None

    def _ensure_workspace(self) -> dict:
        if self.scratch is not None:
            return self.baseline or {"outcome": "infra_error", "valid": False,
                                     "caught": False}
        from .. import execution
        parent = None if self.work_root is None else str(self.work_root)
        if parent is not None:
            Path(parent).mkdir(parents=True, exist_ok=True)
        self.scratch = Path(tempfile.mkdtemp(
            prefix="gold_fixture_audit_", dir=parent))
        try:
            _materialize(self.scratch, self.gold_files)
            self.tests_dir = _write_gold_tests(self.scratch, self.gold_tests)
            result = execution.run_pytest(
                self.scratch, self.tests_dir, self.timeout)
            self.baseline = _classify_pytest_result(result)
        except (OSError, ValueError, UnicodeError, TypeError) as exc:
            self.baseline = {
                "outcome": "infra_error", "valid": False, "caught": False,
                "detail": _text(f"{type(exc).__name__}: {exc}"),
            }
        return self.baseline

    def baseline_ok(self) -> bool:
        baseline = self._ensure_workspace()
        return baseline.get("outcome") == "pass"

    def baseline_outcome(self) -> dict:
        return self._ensure_workspace()

    def evaluate(self, files: dict[str, str]) -> dict:
        baseline = self._ensure_workspace()
        if baseline.get("outcome") != "pass":
            return {"outcome": "invalid", "valid": False, "caught": False}
        from .. import execution
        try:
            _materialize(self.scratch, files)
            result = execution.run_pytest(
                self.scratch, self.tests_dir, self.timeout)
            return _classify_pytest_result(result)
        except (OSError, ValueError, UnicodeError, TypeError) as exc:
            return {
                "outcome": "infra_error", "valid": False, "caught": False,
                "detail": _text(f"{type(exc).__name__}: {exc}"),
            }

    def cleanup(self) -> None:
        if self.scratch is not None:
            shutil.rmtree(self.scratch, ignore_errors=True)
            self.scratch = None
            self.tests_dir = None


def _is_equivalent_annotation(mutant: dict) -> bool:
    if mutant.get("equivalent") is True:
        return True
    return str(mutant.get("expected") or "").strip().lower() == "equivalent"


def _cap_int(value: object, default: int, *, allow_none: bool) -> int | None:
    if value is None and allow_none:
        return None
    try:
        parsed = int(default if value is None else value)
    except (TypeError, ValueError):
        parsed = int(default)
    return max(0, parsed)


def _issue(rule: str, *, case_id: str, detail: str = "",
           index: int | None = None, mutation: str = "") -> dict:
    out = {
        "rule": str(rule),
        "case": str(case_id),
        "detail": _text(detail),
    }
    if index is not None:
        out["index"] = int(index)
    if mutation:
        out["mutation"] = _text(mutation, 160)
    return out


def _empty_summary(case_id: str, *, evaluate: bool,
                   max_mutants: int | None) -> dict:
    return {
        "id": case_id,
        "ok": False,
        "fail_closed": True,
        "complete": False,
        "evaluate": bool(evaluate),
        "defined": 0,
        "audited": 0,
        "truncated": False,
        "applied": 0,
        "syntax_ok": 0,
        "valid": 0,
        "invalid": 0,
        "evaluated": 0,
        "caught_by_gold": 0,
        "equivalent_annotated": 0,
        "gold_test_misses": 0,
        "baseline_ok": None,
        "mutants": [],
        "fixture_errors": [],
        "fixture_errors_total": 0,
        "errors_truncated": False,
        "max_mutants": max_mutants,
    }


def audit_case_fixture(case: dict, *, apply_fn=None, evaluate_fn=None,
                       evaluate: bool = True, max_mutants: object =
                       DEFAULT_MAX_MUTANTS, max_errors: object =
                       DEFAULT_MAX_ERRORS, timeout: float = DEFAULT_TIMEOUT_S,
                       work_root: object = None) -> dict:
    """Audit one case fixture without mutating the repository.

    ``apply_fn(files, edits)`` may inject edit application; it must return the
    mutated files mapping or ``None`` on failure.  ``evaluate_fn(case, mutant,
    files)`` may inject gold-test evaluation; it returns a bool (caught) or a
    mapping with ``outcome`` / ``valid`` / ``caught`` fields.  When neither is
    supplied, gold tests are executed in a temporary workspace using the
    harness pytest helper.  ``evaluate=False`` skips gold-test evaluation and
    performs only apply/compile checks.
    """
    case_obj = case if isinstance(case, dict) else {}
    case_id = str(case_obj.get("id") or "case")
    max_m = _cap_int(max_mutants, DEFAULT_MAX_MUTANTS, allow_none=True)
    max_e = _cap_int(max_errors, DEFAULT_MAX_ERRORS, allow_none=False) or 0
    want_eval = bool(evaluate) or evaluate_fn is not None
    summary = _empty_summary(case_id, evaluate=want_eval, max_mutants=max_m)
    errors: list[dict] = []

    def add_error(rule: str, *, detail: str = "",
                  index: int | None = None, mutation: str = "") -> None:
        errors.append(_issue(rule, case_id=case_id, detail=detail,
                             index=index, mutation=mutation))

    if not isinstance(case, dict):
        add_error("invalid_case", detail="case fixture is not a mapping")
        summary["fixture_errors"] = errors[:max_e] if max_e else []
        summary["fixture_errors_total"] = len(errors)
        summary["errors_truncated"] = len(errors) > len(
            summary["fixture_errors"])
        summary["fail_closed"] = True
        return summary

    gold_files = case_obj.get("gold_files")
    if not isinstance(gold_files, dict) or not gold_files:
        add_error("missing_gold_files",
                  detail="gold_files must be a non-empty mapping")
        gold_files = {}
    elif any(not isinstance(k, str) or not isinstance(v, str)
             for k, v in gold_files.items()):
        add_error("invalid_gold_files",
                  detail="gold_files keys/values must be strings")
    clean_files = {str(k): str(v) for k, v in gold_files.items()}
    source_error = _compile_error(clean_files)
    if source_error:
        add_error("gold_source_syntax_error", detail=source_error)

    gold_mutations = case_obj.get("gold_mutations")
    if not isinstance(gold_mutations, list) or not gold_mutations:
        add_error("missing_gold_mutations",
                  detail="gold_mutations must be a non-empty list")
        mutations: list = []
    else:
        mutations = list(gold_mutations)
    summary["defined"] = len(mutations)
    audited = mutations if max_m is None else mutations[:max_m]
    summary["audited"] = len(audited)
    summary["truncated"] = len(audited) < len(mutations)

    gold_tests = case_obj.get("gold_tests")
    default_eval: _DefaultEvaluator | None = None
    if want_eval:
        if evaluate_fn is not None:
            pass
        elif not isinstance(gold_tests, list) or not gold_tests:
            add_error("missing_gold_tests",
                      detail="gold_tests must be a non-empty list")
        elif any(not isinstance(t, dict)
                 or not str(t.get("code") or "").strip()
                 for t in gold_tests):
            add_error("invalid_gold_tests",
                      detail="each gold test needs a mapping with code")
        elif not source_error:
            wr = None if work_root is None else Path(str(work_root))
            default_eval = _DefaultEvaluator(
                case_obj, clean_files, gold_tests, timeout=float(timeout),
                work_root=wr)
            if not default_eval.baseline_ok():
                base = default_eval.baseline_outcome()
                add_error(
                    "gold_baseline_failed",
                    detail=(base.get("detail")
                            or f"gold tests failed on gold files: "
                               f"{base.get('outcome')}"))
                summary["baseline_ok"] = False
            else:
                summary["baseline_ok"] = True

    try:
        for index, raw_mutant in enumerate(audited):
            if not isinstance(raw_mutant, dict):
                add_error("invalid_mutation",
                          detail="mutation is not an object", index=index)
                summary["mutants"].append({
                    "index": index, "description": "", "applied": False,
                    "syntax_ok": False, "valid": False, "caught": False,
                    "evaluated": False, "equivalent": False,
                    "outcome": "invalid_mutation",
                })
                continue
            desc = _text(raw_mutant.get("description") or
                         raw_mutant.get("name") or f"mutation_{index}",
                         160)
            equivalent = _is_equivalent_annotation(raw_mutant)
            entry = {
                "index": index, "description": desc, "applied": False,
                "syntax_ok": False, "valid": False, "caught": False,
                "evaluated": False, "equivalent": equivalent,
                "outcome": "",
            }
            edits = raw_mutant.get("edits")
            if not isinstance(edits, list) or not edits:
                add_error("invalid_mutation",
                          detail="mutation edits must be a non-empty list",
                          index=index, mutation=desc)
                entry["outcome"] = "invalid_mutation"
                summary["mutants"].append(entry)
                continue

            mutated, apply_err = _apply_or_error(
                clean_files, edits, apply_fn)
            if mutated is None:
                err = apply_err or {
                    "rule": "mutation_not_applied", "detail": ""}
                add_error(err["rule"], detail=err["detail"],
                          index=index, mutation=desc)
                entry["outcome"] = err["rule"]
                summary["mutants"].append(entry)
                continue
            entry["applied"] = True
            summary["applied"] += 1

            compile_err = _compile_error(mutated)
            if compile_err:
                add_error("mutant_syntax_error", detail=compile_err,
                          index=index, mutation=desc)
                entry["outcome"] = "mutant_syntax_error"
                summary["mutants"].append(entry)
                continue
            entry["syntax_ok"] = True
            summary["syntax_ok"] += 1

            outcome = {"outcome": "not_evaluated", "valid": True,
                       "caught": False}
            if want_eval:
                if evaluate_fn is not None:
                    entry["evaluated"] = True
                    summary["evaluated"] += 1
                    try:
                        raw_result = evaluate_fn(
                            case_obj, raw_mutant, dict(mutated))
                        outcome = _normalize_eval_result(raw_result)
                    except (OSError, ValueError, TypeError, KeyError,
                            RuntimeError, UnicodeError, AttributeError,
                            IndexError) as exc:
                        outcome = {
                            "outcome": "infra_error", "valid": False,
                            "caught": False,
                            "detail": _text(
                                f"{type(exc).__name__}: {exc}"),
                        }
                elif default_eval is not None \
                        and default_eval.baseline_ok():
                    entry["evaluated"] = True
                    summary["evaluated"] += 1
                    outcome = default_eval.evaluate(mutated)
                elif default_eval is not None:
                    outcome = {
                        "outcome": "invalid", "valid": False,
                        "caught": False,
                    }
                else:
                    outcome = {
                        "outcome": "invalid", "valid": False,
                        "caught": False,
                    }

            entry["outcome"] = str(outcome.get("outcome") or "")
            if not outcome.get("valid", False):
                rule_map = {
                    "timeout": "mutant_timeout",
                    "import_error": "mutant_import_error",
                    "collection_error": "mutant_collection_error",
                    "infra_error": "mutant_infra_error",
                    "no_tests": "mutant_invalid",
                    "invalid": "mutant_invalid",
                }
                rule = rule_map.get(entry["outcome"], "mutant_invalid")
                detail = _text(outcome.get("detail") or
                               f"invalid evaluation outcome: "
                               f"{entry['outcome']}")
                add_error(rule, detail=detail, index=index, mutation=desc)
                summary["mutants"].append(entry)
                continue

            entry["valid"] = True
            summary["valid"] += 1
            if outcome.get("caught", False):
                entry["caught"] = True
                summary["caught_by_gold"] += 1
            elif want_eval:
                if equivalent:
                    summary["equivalent_annotated"] += 1
                else:
                    summary["gold_test_misses"] += 1
                    add_error(
                        "gold_test_miss",
                        detail="gold tests did not catch a valid mutant",
                        index=index, mutation=desc)
            summary["mutants"].append(entry)
    finally:
        if default_eval is not None:
            default_eval.cleanup()

    if summary["truncated"]:
        add_error("audit_truncated",
                  detail=(f"audited {summary['audited']} of "
                          f"{summary['defined']} defined mutants"))
    summary["invalid"] = summary["audited"] - summary["valid"]
    summary["fixture_errors_total"] = len(errors)
    if max_e <= 0:
        summary["fixture_errors"] = []
    else:
        summary["fixture_errors"] = errors[:max_e]
    summary["errors_truncated"] = len(errors) > len(
        summary["fixture_errors"])
    summary["complete"] = not (
        summary["truncated"] or summary["errors_truncated"])
    summary["ok"] = bool(
        summary["complete"] and not summary["fixture_errors_total"])
    summary["fail_closed"] = not summary["ok"]
    return summary


def audit_all_case_fixtures(cases: list, *, apply_fn=None, evaluate_fn=None,
                            evaluate: bool = True, max_mutants: object =
                            DEFAULT_MAX_MUTANTS, max_errors: object =
                            DEFAULT_MAX_ERRORS, timeout: float =
                            DEFAULT_TIMEOUT_S, work_root: object = None
                            ) -> dict:
    """Audit all cases in order and return capped deterministic summaries."""
    max_e = _cap_int(max_errors, DEFAULT_MAX_ERRORS, allow_none=False) or 0
    case_list = list(cases) if isinstance(cases, (list, tuple)) else []
    summaries: list[dict] = []
    for case in case_list:
        summaries.append(audit_case_fixture(
            case, apply_fn=apply_fn, evaluate_fn=evaluate_fn,
            evaluate=evaluate, max_mutants=max_mutants,
            max_errors=max_errors, timeout=timeout, work_root=work_root))

    all_errors: list[dict] = []
    for summary in summaries:
        all_errors.extend(summary.get("fixture_errors") or [])
    capped_errors = all_errors[:max_e] if max_e > 0 else []
    total_issues = sum(
        int(s.get("fixture_errors_total") or 0) for s in summaries)
    totals = {
        "defined": sum(int(s.get("defined") or 0) for s in summaries),
        "audited": sum(int(s.get("audited") or 0) for s in summaries),
        "applied": sum(int(s.get("applied") or 0) for s in summaries),
        "syntax_ok": sum(int(s.get("syntax_ok") or 0) for s in summaries),
        "valid": sum(int(s.get("valid") or 0) for s in summaries),
        "caught_by_gold": sum(
            int(s.get("caught_by_gold") or 0) for s in summaries),
        "equivalent_annotated": sum(
            int(s.get("equivalent_annotated") or 0) for s in summaries),
        "gold_test_misses": sum(
            int(s.get("gold_test_misses") or 0) for s in summaries),
    }
    rules: dict[str, int] = {}
    for issue in all_errors:
        rule = str(issue.get("rule") or "")
        rules[rule] = rules.get(rule, 0) + 1
    errors_truncated = bool(
        total_issues > len(capped_errors)
        or any(s.get("errors_truncated") for s in summaries))
    truncated = any(bool(s.get("truncated")) for s in summaries)
    complete = bool(
        not truncated and not errors_truncated
        and all(bool(s.get("complete")) for s in summaries))
    ok = bool(complete and all(bool(s.get("ok")) for s in summaries))
    return {
        "ok": ok,
        "fail_closed": not ok,
        "complete": complete,
        "evaluate": bool(evaluate) or evaluate_fn is not None,
        "cases": summaries,
        **totals,
        "fixture_errors": capped_errors,
        "fixture_errors_total": total_issues,
        "errors_truncated": errors_truncated,
        "truncated": truncated,
        "rules": {k: rules[k] for k in sorted(rules)},
        "max_mutants": _cap_int(
            max_mutants, DEFAULT_MAX_MUTANTS, allow_none=True),
        "max_errors": max_e,
    }


def _problems_from_summary(summary: dict) -> list[dict]:
    issues: list[dict] = []
    seen_rules = set()
    for case in summary.get("cases") or []:
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("id") or "case")
        case_rules = set()
        for err in case.get("fixture_errors") or []:
            if isinstance(err, dict):
                item = dict(err)
                item.setdefault("case", case_id)
                issues.append(item)
                if item.get("case") == case_id:
                    case_rules.add(str(item.get("rule") or ""))
        if case.get("truncated") and "audit_truncated" not in case_rules:
            issues.append(_issue(
                "audit_truncated", case_id=case_id,
                detail=(f"audited {case.get('audited')} of "
                        f"{case.get('defined')} defined mutants")))
        if case.get("errors_truncated") \
                and "errors_truncated" not in case_rules:
            issues.append(_issue(
                "errors_truncated", case_id=case_id,
                detail="case fixture error list was capped"))
    if not (summary.get("cases") or []):
        for err in summary.get("fixture_errors") or []:
            if isinstance(err, dict):
                issues.append(dict(err))
    for issue in issues:
        seen_rules.add(str(issue.get("rule") or ""))
    if summary.get("errors_truncated") \
            and "errors_truncated" not in seen_rules:
        issues.append(_issue(
            "errors_truncated", case_id="audit",
            detail="aggregate fixture error list was capped"))
    return issues


def fixture_audit_problems(cases_or_summary, *, apply_fn=None,
                           evaluate_fn=None, evaluate: bool = True,
                           max_mutants: object = DEFAULT_MAX_MUTANTS,
                           max_errors: object = DEFAULT_MAX_ERRORS,
                           timeout: float = DEFAULT_TIMEOUT_S,
                           work_root: object = None) -> list[dict]:
    """Return structured fixture issues with generic rule ids.

    Accepts either a case list (runs the audit) or a summary returned by
    ``audit_all_case_fixtures``.
    """
    if isinstance(cases_or_summary, dict):
        if "cases" in cases_or_summary \
                and "fixture_errors" in cases_or_summary:
            summary = cases_or_summary
        elif "fixture_errors" in cases_or_summary \
                and "defined" in cases_or_summary:
            summary = {
                "cases": [cases_or_summary],
                "fixture_errors": [],
                "errors_truncated": bool(
                    cases_or_summary.get("errors_truncated")),
            }
    elif isinstance(cases_or_summary, dict):
        summary = audit_all_case_fixtures(
            [cases_or_summary], apply_fn=apply_fn,
            evaluate_fn=evaluate_fn, evaluate=evaluate,
            max_mutants=max_mutants, max_errors=max_errors,
            timeout=timeout, work_root=work_root)
    else:
        summary = audit_all_case_fixtures(
            cases_or_summary, apply_fn=apply_fn, evaluate_fn=evaluate_fn,
            evaluate=evaluate, max_mutants=max_mutants,
            max_errors=max_errors, timeout=timeout, work_root=work_root)
    return _problems_from_summary(summary)
