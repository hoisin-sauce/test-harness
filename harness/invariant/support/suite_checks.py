"""Suite isolation, first-fail flake and executed-assertion diagnostics.

Generic helpers for invariant evaluation support code:

* ``check_suite_isolation`` runs only the baseline-passing test files supplied
  by the caller in combined, reversed-order and repeated pytest invocations,
  recording order dependence and instability with bounded, deterministic
  output.
* ``rerun_first_fail_flaky`` retries a test that failed its first baseline run
  once so a fail-then-pass flake is not mistaken for a stable failure.
* ``executed_assertion_metrics`` counts static assertion/raises sites in test
  sources and intersects them with optional executed line data.

No additional or hidden files are discovered or executed here. Invalid input,
timeouts and infrastructure errors fail closed.
"""
from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from ..config import PYTEST_TIMEOUT_S
from . import assertion_quality as _assertion_quality

_PYTEST_ARGS = ("-q", "--no-header", "-p", "no:cacheprovider")
_DEFAULT_MAX_FILES = 64
_DEFAULT_MAX_TAIL_CHARS = 1200
_DEFAULT_MAX_COMMAND_CHARS = 6000
_DEFAULT_MAX_FAILURES = 50
_DEFAULT_MAX_TESTS = 200
_DEFAULT_MAX_NAMES = 100
_DEFAULT_MAX_LINE_ENTRIES = 200
_MAX_NAME_CHARS = 200
_MAX_ERROR_CHARS = 400
_QUALITY_STAT_KEYS = (
    "tests", "assertions", "relational", "literal_expected",
    "literal_with_formula", "exception_checks", "weak",
)
_RAISES_CALL_RE = re.compile(
    r"(?:^|_)(?:raises?|raises_regex|assert_?raises\w*|"
    r"expect_?(?:raises?|error|exception)|should_?raise|rejects?|"
    r"must_?fail)(?:$|_)",
    re.IGNORECASE,
)


def _bounded_name(value: object, limit: int = _MAX_NAME_CHARS) -> str:
    text = str(value if value is not None else "")
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:max(0, limit)]
    return text[:limit - 3] + "..."


def _bounded_tail(value: object, limit: int) -> str:
    text = str(value or "")
    if limit <= 0:
        return ""
    return text[-limit:]


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _bounded_errors(items: list[str], limit: int) -> list[str]:
    out: list[str] = []
    for item in _unique([str(x) for x in items]):
        if not item:
            continue
        out.append(_bounded_name(item, _MAX_ERROR_CHARS))
        if len(out) >= limit:
            break
    return out


def _positive_int(value: object, default: int, name: str
                  ) -> tuple[int | None, str]:
    if value is None:
        value = default
    if isinstance(value, bool):
        return None, f"invalid {name}"
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None, f"invalid {name}"
    if parsed <= 0:
        return None, f"invalid {name}"
    return parsed, ""


def _resolve_timeout(timeout: object, default: float
                     ) -> tuple[float | None, str]:
    if timeout is None:
        timeout = default
    if isinstance(timeout, bool):
        return None, "invalid timeout"
    try:
        value = float(timeout)
    except (TypeError, ValueError):
        return None, "invalid timeout"
    if not math.isfinite(value) or value <= 0:
        return None, "invalid timeout"
    return value, ""


def _resolve_scratch(scratch_dir: object) -> tuple[Path | None, str]:
    try:
        path = Path(scratch_dir)
    except TypeError:
        return None, "invalid scratch directory"
    try:
        path = path.resolve()
        is_dir = path.is_dir()
    except OSError:
        return None, "cannot resolve scratch directory"
    if not is_dir:
        return None, "scratch directory missing"
    return path, ""


def _resolve_test_file(test_file: object, scratch: Path
                       ) -> tuple[Path | None, str, str]:
    try:
        raw = Path(test_file)
    except TypeError:
        return None, "", "invalid test file path"
    candidate = raw if raw.is_absolute() else scratch / raw
    try:
        resolved = candidate.resolve()
    except OSError:
        return None, "", "cannot resolve test file path"
    try:
        rel = resolved.relative_to(scratch).as_posix()
    except ValueError:
        return None, "", "test file path outside scratch directory"
    if not rel or rel == ".":
        return None, "", "invalid test file path"
    try:
        is_file = resolved.is_file()
    except OSError:
        return None, "", "cannot inspect test file"
    if not is_file:
        return None, "", \
            f"missing test file: {_bounded_name(rel, _MAX_ERROR_CHARS)}"
    return resolved, rel, ""


def _pytest_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _parse_failed_tests(output: str, max_failures: int) -> list[str]:
    found: list[str] = []
    for raw in str(output or "").splitlines():
        line = raw.strip()
        if not (line.startswith("FAILED ") or line.startswith("ERROR ")):
            continue
        rest = line.split(None, 1)[1].strip()
        node = rest.split(" - ", 1)[0].strip().replace("\\", "/")
        if not node:
            continue
        node = _bounded_name(node)
        if node not in found:
            found.append(node)
        if len(found) >= max_failures:
            break
    return found


def _display_command(rel_files: list[str]) -> str:
    return " ".join(["python", "-m", "pytest", *_PYTEST_ARGS, *rel_files])


def _run_pytest_files(scratch: Path, rel_files: list[str], timeout: float,
                      max_tail_chars: int, max_failures: int,
                      max_command_chars: int) -> dict:
    command = [sys.executable, "-m", "pytest", *_PYTEST_ARGS, *rel_files]
    display = _display_command(rel_files)
    command_truncated = len(display) > max_command_chars
    shown = _bounded_name(display, max_command_chars)
    base = {
        "ok": False, "status": "error", "rc": None, "tail": "",
        "failed_tests": [], "failures_parseable": False,
        "command": shown, "command_truncated": command_truncated,
        "error": None,
    }
    if sum(len(part) + 1 for part in command) - 1 > max_command_chars:
        base["error"] = (
            f"pytest command exceeds {max_command_chars} characters")
        return base
    try:
        proc = subprocess.run(
            command, cwd=str(scratch), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            env=_pytest_env())
    except subprocess.TimeoutExpired:
        base["status"] = "timeout"
        base["tail"] = _bounded_tail(f"timeout after {timeout}s",
                                     max_tail_chars)
        base["error"] = f"timeout after {timeout}s"
        return base
    except (OSError, ValueError) as exc:
        base["error"] = _bounded_name(f"error: {exc}", _MAX_ERROR_CHARS)
        return base
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    combined = stdout + "\n" + stderr
    passed = proc.returncode == 0
    failed = [] if passed else _parse_failed_tests(combined, max_failures)
    base.update({
        "ok": passed,
        "status": "pass" if passed else "fail",
        "rc": int(proc.returncode),
        "tail": _bounded_tail(combined, max_tail_chars),
        "failed_tests": failed,
        "failures_parseable": passed or bool(failed),
        "error": None,
    })
    return base


def _suite_skeleton() -> dict:
    return {
        "ok": False,
        "combined_ok": False,
        "reverse_order_ok": False,
        "repeat_ok": False,
        "order_dependent": False,
        "order_parseable": False,
        "order_dependent_tests": [],
        "repeat_unstable": False,
        "flaky_tests": [],
        "combined_failures": [],
        "reverse_failures": [],
        "repeat_failures": [],
        "files": [],
        "file_count": 0,
        "commands": {},
        "results": {},
        "runs": {},
        "errors": [],
        "timeout": None,
        "max_files": _DEFAULT_MAX_FILES,
        "max_tail_chars": _DEFAULT_MAX_TAIL_CHARS,
        "max_command_chars": _DEFAULT_MAX_COMMAND_CHARS,
        "max_failures": _DEFAULT_MAX_FAILURES,
    }


def check_suite_isolation(
        good_test_files: object, scratch_dir: object,
        timeout: float = PYTEST_TIMEOUT_S, *,
        max_files: int = _DEFAULT_MAX_FILES,
        max_tail_chars: int = _DEFAULT_MAX_TAIL_CHARS,
        max_command_chars: int = _DEFAULT_MAX_COMMAND_CHARS,
        max_failures: int = _DEFAULT_MAX_FAILURES) -> dict:
    """Run supplied baseline-passing test files for isolation/determinism.

    Runs are sequential: combined (supplied order), reversed order, then an
    exact repeat of the combined invocation, each as an isolated pytest
    subprocess rooted at ``scratch_dir``.  Only explicitly supplied files are
    passed to pytest.  Outputs report bounded tails, commands and failure node
    ids; no wall-clock fields are included.
    """
    result = _suite_skeleton()
    timeout_value, err = _resolve_timeout(timeout, PYTEST_TIMEOUT_S)
    if err:
        result["errors"] = [err]
        return result
    max_files_v, err = _positive_int(max_files, _DEFAULT_MAX_FILES,
                                     "max_files")
    if err:
        result["errors"] = [err]
        return result
    max_tail_v, err = _positive_int(max_tail_chars, _DEFAULT_MAX_TAIL_CHARS,
                                    "max_tail_chars")
    if err:
        result["errors"] = [err]
        return result
    max_command_v, err = _positive_int(
        max_command_chars, _DEFAULT_MAX_COMMAND_CHARS, "max_command_chars")
    if err:
        result["errors"] = [err]
        return result
    max_failures_v, err = _positive_int(
        max_failures, _DEFAULT_MAX_FAILURES, "max_failures")
    if err:
        result["errors"] = [err]
        return result
    result.update({
        "timeout": timeout_value,
        "max_files": max_files_v,
        "max_tail_chars": max_tail_v,
        "max_command_chars": max_command_v,
        "max_failures": max_failures_v,
    })
    scratch, err = _resolve_scratch(scratch_dir)
    if err:
        result["errors"] = [err]
        return result
    if isinstance(good_test_files, (str, os.PathLike)):
        raw_items: list[object] = [good_test_files]
    else:
        try:
            raw_items = list(good_test_files)  # type: ignore[arg-type]
        except TypeError:
            result["errors"] = ["test files must be a sequence of paths"]
            return result
    if not raw_items:
        result["errors"] = ["no test files supplied"]
        return result
    if len(raw_items) > max_files_v:
        result["errors"] = [
            f"too many test files: {len(raw_items)} > {max_files_v}"]
        return result
    files: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        _, rel, err = _resolve_test_file(item, scratch)
        if err:
            errors.append(err)
            continue
        if rel in seen:
            errors.append(
                f"duplicate test file: {_bounded_name(rel, _MAX_ERROR_CHARS)}")
            continue
        seen.add(rel)
        files.append(rel)
    result["files"] = files
    result["file_count"] = len(raw_items)
    if errors:
        result["errors"] = _bounded_errors(errors, max_failures_v)
        return result
    reversed_files = list(reversed(files))
    runs = {
        "combined": _run_pytest_files(
            scratch, files, timeout_value, max_tail_v, max_failures_v,
            max_command_v),
        "reverse_order": _run_pytest_files(
            scratch, reversed_files, timeout_value, max_tail_v, max_failures_v,
            max_command_v),
        "repeat": _run_pytest_files(
            scratch, files, timeout_value, max_tail_v, max_failures_v,
            max_command_v),
    }
    combined = runs["combined"]
    reverse = runs["reverse_order"]
    repeat_run = runs["repeat"]
    result["runs"] = runs
    result["commands"] = {
        label: run["command"] for label, run in runs.items()}
    result["results"] = {
        label: {
            "ok": run["ok"],
            "status": run["status"],
            "rc": run["rc"],
            "failed_tests": list(run["failed_tests"]),
            "failures_parseable": run["failures_parseable"],
        }
        for label, run in runs.items()
    }
    result["combined_ok"] = combined["ok"]
    result["reverse_order_ok"] = reverse["ok"]
    result["repeat_ok"] = repeat_run["ok"]
    result["combined_failures"] = list(combined["failed_tests"])
    result["reverse_failures"] = list(reverse["failed_tests"])
    result["repeat_failures"] = list(repeat_run["failed_tests"])
    run_errors = []
    for label, run in runs.items():
        if run.get("error"):
            run_errors.append(f"{label}: {run['error']}")
    result["errors"] = _bounded_errors(run_errors, max_failures_v)

    combined_parse = combined["failures_parseable"]
    reverse_parse = reverse["failures_parseable"]
    repeat_parse = repeat_run["failures_parseable"]
    order_parseable = combined_parse and reverse_parse
    result["order_parseable"] = order_parseable
    order_tests: list[str] = []
    if combined["ok"] != reverse["ok"]:
        result["order_dependent"] = True
        failing = combined if not combined["ok"] else reverse
        order_tests = list(failing["failed_tests"])
    elif (not combined["ok"] and not reverse["ok"]
          and order_parseable):
        combined_set = set(combined["failed_tests"])
        reverse_set = set(reverse["failed_tests"])
        if combined_set != reverse_set:
            result["order_dependent"] = True
            order_tests = [
                node for node in
                combined["failed_tests"] + reverse["failed_tests"]
                if (node in combined_set) != (node in reverse_set)
            ]
    result["order_dependent_tests"] = _unique(order_tests)[:max_failures_v]

    repeat_parseable = combined_parse and repeat_parse
    flaky_tests: list[str] = []
    if combined["ok"] != repeat_run["ok"]:
        result["repeat_unstable"] = True
        failing = combined if not combined["ok"] else repeat_run
        flaky_tests = list(failing["failed_tests"])
    elif (not combined["ok"] and not repeat_run["ok"]
          and repeat_parseable):
        combined_set = set(combined["failed_tests"])
        repeat_set = set(repeat_run["failed_tests"])
        if combined_set != repeat_set:
            result["repeat_unstable"] = True
            flaky_tests = [
                node for node in
                combined["failed_tests"] + repeat_run["failed_tests"]
                if (node in combined_set) != (node in repeat_set)
            ]
    result["flaky_tests"] = _unique(flaky_tests)[:max_failures_v]
    result["ok"] = bool(
        combined["ok"] and reverse["ok"] and repeat_run["ok"]
        and not result["errors"])
    return result


def _provided_baseline_run(baseline: Mapping, max_tail_chars: int,
                           max_failures: int,
                           max_command_chars: int) -> dict:
    ok = bool(baseline.get("ok"))
    raw_tail = str(baseline.get("tail") or "")
    tail = _bounded_tail(raw_tail, max_tail_chars)
    raw_status = str(baseline.get("status") or "").lower()
    if ok:
        status = "pass"
    elif raw_status in ("fail", "timeout", "error"):
        status = raw_status
    elif baseline.get("rc") is None and "timeout" in tail.lower():
        status = "timeout"
    elif baseline.get("error"):
        status = "error"
    else:
        status = "fail"
    error = baseline.get("error")
    error_text = (_bounded_name(str(error), _MAX_ERROR_CHARS)
                  if error else None)
    if status in ("timeout", "error") and not error_text:
        error_text = f"{status} in baseline result"
    raw_failed = baseline.get("failed_tests")
    if isinstance(raw_failed, (list, tuple)):
        failed = [
            _bounded_name(item) for item in raw_failed[:max_failures]
            if str(item or "").strip()
        ]
    else:
        failed = _parse_failed_tests(raw_tail, max_failures)
    rc_value = baseline.get("rc")
    rc = rc_value if isinstance(rc_value, int) and not isinstance(
        rc_value, bool) else None
    return {
        "ok": status == "pass",
        "status": status,
        "rc": rc,
        "tail": tail,
        "failed_tests": failed,
        "failures_parseable": status == "pass"
        or (status == "fail" and bool(failed)),
        "command": "",
        "command_truncated": False,
        "error": error_text,
    }


def rerun_first_fail_flaky(
        test_file: object, scratch_dir: object = None, *,
        baseline: object = None,
        timeout: float = PYTEST_TIMEOUT_S,
        max_tail_chars: int = _DEFAULT_MAX_TAIL_CHARS,
        max_command_chars: int = _DEFAULT_MAX_COMMAND_CHARS,
        max_failures: int = _DEFAULT_MAX_FAILURES) -> dict:
    """Retry a first-fail baseline test once to detect fail-then-pass flake.

    ``baseline`` may be a prior result mapping (with an ``ok`` key) to avoid
    re-running the first attempt; when omitted the first baseline attempt is
    run here.  A passing baseline is not retried.  ``ok`` is true only when
    the check completed without timeout/infrastructure error and no flake was
    detected; a consistently failing test can still be ``ok`` (not flaky).
    """
    result: dict = {
        "ok": False,
        "checked": False,
        "determined": False,
        "flaky": False,
        "reran": False,
        "reason": "not_run",
        "first_ok": None,
        "first_status": None,
        "rerun_ok": None,
        "rerun_status": None,
        "source": None,
        "first": None,
        "rerun": None,
        "errors": [],
        "timeout": None,
        "max_tail_chars": _DEFAULT_MAX_TAIL_CHARS,
        "max_command_chars": _DEFAULT_MAX_COMMAND_CHARS,
        "max_failures": _DEFAULT_MAX_FAILURES,
    }
    timeout_value, err = _resolve_timeout(timeout, PYTEST_TIMEOUT_S)
    if err:
        result["errors"] = [err]
        return result
    max_tail_v, err = _positive_int(max_tail_chars, _DEFAULT_MAX_TAIL_CHARS,
                                    "max_tail_chars")
    if err:
        result["errors"] = [err]
        return result
    max_command_v, err = _positive_int(
        max_command_chars, _DEFAULT_MAX_COMMAND_CHARS, "max_command_chars")
    if err:
        result["errors"] = [err]
        return result
    max_failures_v, err = _positive_int(
        max_failures, _DEFAULT_MAX_FAILURES, "max_failures")
    if err:
        result["errors"] = [err]
        return result
    result.update({
        "timeout": timeout_value,
        "max_tail_chars": max_tail_v,
        "max_command_chars": max_command_v,
        "max_failures": max_failures_v,
    })
    if scratch_dir is None:
        try:
            scratch_dir = Path.cwd()
        except OSError:
            result["errors"] = ["cannot resolve scratch directory"]
            return result
    scratch, err = _resolve_scratch(scratch_dir)
    if err:
        result["errors"] = [err]
        return result
    _, rel, err = _resolve_test_file(test_file, scratch)
    if err:
        result["errors"] = [err]
        return result
    if baseline is not None:
        if isinstance(baseline, bool):
            baseline_map: Mapping = {"ok": baseline}
        elif isinstance(baseline, Mapping):
            if "ok" not in baseline:
                result["errors"] = ["baseline result missing ok"]
                result["reason"] = "invalid_baseline"
                return result
            baseline_map = baseline
        else:
            result["errors"] = ["baseline must be a bool or mapping"]
            result["reason"] = "invalid_baseline"
            return result
        first = _provided_baseline_run(
            baseline_map, max_tail_v, max_failures_v, max_command_v)
        result["source"] = "provided"
    else:
        first = _run_pytest_files(
            scratch, [rel], timeout_value, max_tail_v, max_failures_v,
            max_command_v)
        result["source"] = "run"
    result["checked"] = True
    result["first"] = first
    result["first_ok"] = first["ok"]
    result["first_status"] = first["status"]
    if first["status"] == "pass":
        result.update({
            "ok": True, "determined": True, "flaky": False,
            "reason": "baseline_passed",
        })
        return result
    if first["status"] == "error":
        result.update({
            "ok": False, "determined": False, "flaky": False,
            "reason": "baseline_error",
        })
        result["errors"] = _bounded_errors(
            [f"baseline: {first.get('error') or 'error'}"], max_failures_v)
        return result
    rerun = _run_pytest_files(
        scratch, [rel], timeout_value, max_tail_v, max_failures_v,
        max_command_v)
    result["rerun"] = rerun
    result["reran"] = True
    result["rerun_ok"] = rerun["ok"]
    result["rerun_status"] = rerun["status"]
    first_status = first["status"]
    rerun_status = rerun["status"]
    errors: list[str] = []
    if first.get("error"):
        errors.append(f"baseline: {first['error']}")
    if rerun.get("error"):
        errors.append(f"rerun: {rerun['error']}")
    result["errors"] = _bounded_errors(errors, max_failures_v)
    if rerun_status == "pass":
        flaky = True
        determined = True
        reason = ("timeout_then_passed" if first_status == "timeout"
                  else "failed_then_passed")
    elif rerun_status == "fail":
        flaky = False
        determined = True
        reason = ("timeout_then_failed" if first_status == "timeout"
                  else "failed_then_failed")
    elif rerun_status == "timeout":
        flaky = False
        determined = False
        reason = "rerun_timeout"
    else:
        flaky = False
        determined = False
        reason = "rerun_error"
    timed_out = first_status == "timeout" or rerun_status == "timeout"
    ok = bool(determined and not flaky and not timed_out
              and first_status != "error" and rerun_status != "error"
              and not result["errors"])
    result.update({
        "ok": ok, "determined": determined, "flaky": flaky,
        "reason": reason,
    })
    return result


def _leaf_call_name(func: ast.AST | None) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _assertion_sites(code: str) -> tuple[list[tuple[int, str]] | None, str]:
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return None, "syntax_error"
    sites: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            sites.append((int(getattr(node, "lineno", 0) or 0), "assert"))
        elif isinstance(node, ast.Call):
            name = _leaf_call_name(node.func)
            if name and _RAISES_CALL_RE.search(name):
                sites.append((int(getattr(node, "lineno", 0) or 0), "raises"))
    sites.sort(key=lambda item: (item[0], item[1]))
    return sites, ""


def _entry_name(entry: object, index: int) -> str:
    if isinstance(entry, Mapping):
        for key in ("name", "path", "file", "filename"):
            value = entry.get(key)
            if value:
                return _bounded_name(value)
    return f"test_{index}"


def _execution_lookup(per_test_executed_lines: object
                      ) -> tuple[bool, dict | None, list[str]]:
    if per_test_executed_lines is None:
        return False, None, []
    if not isinstance(per_test_executed_lines, Mapping):
        return True, None, ["per_test_executed_lines must be a mapping"]
    lookup: dict[str, object] = {}
    for key, value in per_test_executed_lines.items():
        text = str(key)
        lookup[text] = value
        lookup[text.replace("\\", "/")] = value
    return True, lookup, []


def _lookup_mapping(mapping: Mapping, keys: list[str]
                    ) -> tuple[bool, object]:
    wanted = set(keys)
    for key, value in mapping.items():
        text = str(key)
        if text in wanted or text.replace("\\", "/") in wanted:
            return True, value
    return False, None


def _resolve_executed(entry: object, name: str, lookup: Mapping | None
                      ) -> tuple[bool, set[int], str]:
    if lookup is None:
        return False, set(), ""
    keys = [name]
    if isinstance(entry, Mapping):
        for field in ("path", "file", "filename"):
            value = entry.get(field)
            if value is not None:
                text = str(value)
                keys.append(text)
                keys.append(text.replace("\\", "/"))
    matched = False
    raw: object = None
    for key in keys:
        if key in lookup:
            matched = True
            raw = lookup[key]
            break
    if not matched:
        return False, set(), "missing"
    if isinstance(raw, Mapping):
        found, chosen = _lookup_mapping(raw, keys)
        if not found and len(raw) == 1:
            chosen = next(iter(raw.values()))
            found = True
        if not found:
            return False, set(), "ambiguous executed file mapping"
        raw = chosen
    if raw is None or isinstance(raw, (str, bytes)):
        return False, set(), "invalid executed line data"
    try:
        items = list(raw)  # type: ignore[arg-type]
    except TypeError:
        return False, set(), "invalid executed line data"
    lines: set[int] = set()
    for item in items:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            if item > 0:
                lines.add(item)
            continue
        try:
            parsed = int(item)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            lines.add(parsed)
    return True, lines, ""


def _bounded_names(items: list[str], limit: int) -> list[str]:
    return [_bounded_name(item) for item in items[:limit]]


def executed_assertion_metrics(
        tests: object, per_test_executed_lines: object = None, *,
        max_tests: int = _DEFAULT_MAX_TESTS,
        max_names: int = _DEFAULT_MAX_NAMES,
        max_line_entries: int = _DEFAULT_MAX_LINE_ENTRIES) -> dict:
    """Count static assert/raises sites and optional executed assertion sites.

    Raises-style call names (for example ``pytest.raises``) count as one site
    each alongside ``assert`` statements.  When executed line data is given,
    a site counts as executed when its source line number is in the supplied
    line set.  Static counts cannot distinguish active from conditional,
    skipped, or otherwise inactive assertions.
    """
    result: dict = {
        "ok": False,
        "test_count": 0,
        "static_assert_sites": 0,
        "static_assert_statement_sites": 0,
        "static_raises_sites": 0,
        "executed_assert_sites": None,
        "executed_assert_ratio": None,
        "executed_assert_ratio_of_all_static": None,
        "execution_data_provided": False,
        "executed_assert_measurement_complete": False,
        "measured_test_count": 0,
        "unmeasured_test_count": 0,
        "vacuous_tests": [],
        "vacuous_test_count": 0,
        "zero_executed_assertion_tests": [],
        "zero_executed_assertion_count": 0,
        "unmeasured_tests": [],
        "weak_assertion_sites": 0,
        "weak_assertion_ratio": 0.0,
        "assertion_quality_stats": {},
        "tests": [],
        "test_details_truncated": False,
        "parse_errors": [],
        "parse_error_count": 0,
        "input_errors": [],
        "assumptions": [],
        "max_tests": _DEFAULT_MAX_TESTS,
        "max_names": _DEFAULT_MAX_NAMES,
        "max_line_entries": _DEFAULT_MAX_LINE_ENTRIES,
    }
    max_tests_v, err = _positive_int(max_tests, _DEFAULT_MAX_TESTS,
                                     "max_tests")
    if err:
        result["input_errors"] = [err]
        return result
    max_names_v, err = _positive_int(max_names, _DEFAULT_MAX_NAMES,
                                     "max_names")
    if err:
        result["input_errors"] = [err]
        return result
    max_lines_v, err = _positive_int(
        max_line_entries, _DEFAULT_MAX_LINE_ENTRIES, "max_line_entries")
    if err:
        result["input_errors"] = [err]
        return result
    result.update({
        "max_tests": max_tests_v,
        "max_names": max_names_v,
        "max_line_entries": max_lines_v,
    })
    if tests is None:
        items: list[object] = []
    elif isinstance(tests, (str, bytes, Mapping)):
        result["input_errors"] = ["tests must be a sequence of test entries"]
        items = []
    else:
        try:
            items = list(tests)  # type: ignore[arg-type]
        except TypeError:
            result["input_errors"] = [
                "tests must be a sequence of test entries"]
            items = []
    result["test_count"] = len(items)
    result["test_details_truncated"] = len(items) > max_tests_v
    execution_provided, lookup, lookup_errors = _execution_lookup(
        per_test_executed_lines)
    result["execution_data_provided"] = execution_provided
    input_errors = list(lookup_errors)

    static_total = 0
    assert_total = 0
    raises_total = 0
    executed_total = 0
    measured_static_total = 0
    measured_count = 0
    vacuous: list[str] = []
    zero_executed: list[str] = []
    unmeasured: list[str] = []
    parse_errors: list[str] = []
    details: list[dict] = []
    for index, entry in enumerate(items):
        name = _entry_name(entry, index)
        code = str(entry.get("code") or "") if isinstance(entry, Mapping) \
            else ""
        sites, parse_err = _assertion_sites(code)
        if sites is None:
            parse_errors.append(name)
            if index < max_tests_v:
                details.append({
                    "name": name,
                    "parse_ok": False,
                    "static_assert_sites": None,
                    "assert_statement_sites": None,
                    "raises_sites": None,
                    "executed_assert_sites": None,
                    "executed_assert_ratio": None,
                    "vacuous": False,
                    "zero_executed_assertions": False,
                    "measured": False,
                    "assertion_lines": [],
                    "assertion_lines_truncated": False,
                })
            continue
        static_count = len(sites)
        assert_count = sum(1 for _, kind in sites if kind == "assert")
        raises_count = static_count - assert_count
        static_total += static_count
        assert_total += assert_count
        raises_total += raises_count
        measured = False
        exec_count: int | None = None
        exec_ratio: float | None = None
        if lookup is not None:
            measured, lines, note = _resolve_executed(entry, name, lookup)
            if measured:
                measured_count += 1
                measured_static_total += static_count
                exec_count = sum(
                    1 for line, _ in sites if line in lines)
                executed_total += exec_count
                if static_count > 0:
                    exec_ratio = round(exec_count / static_count, 3)
                if static_count > 0 and exec_count == 0:
                    zero_executed.append(name)
            else:
                unmeasured.append(name)
                if note and note != "missing":
                    input_errors.append(f"test {name}: {note}")
        if static_count == 0:
            vacuous.append(name)
        if index < max_tests_v:
            unique_lines = sorted({line for line, _ in sites if line > 0})
            details.append({
                "name": name,
                "parse_ok": True,
                "static_assert_sites": static_count,
                "assert_statement_sites": assert_count,
                "raises_sites": raises_count,
                "executed_assert_sites": exec_count,
                "executed_assert_ratio": exec_ratio,
                "vacuous": static_count == 0,
                "zero_executed_assertions": bool(
                    measured and static_count > 0 and exec_count == 0),
                "measured": measured,
                "assertion_lines": unique_lines[:max_lines_v],
                "assertion_lines_truncated": len(unique_lines) > max_lines_v,
            })
    if lookup is not None and measured_count > 0:
        result["executed_assert_sites"] = executed_total
        result["executed_assert_ratio"] = (
            round(executed_total / measured_static_total, 3)
            if measured_static_total > 0 else None)
        result["executed_assert_ratio_of_all_static"] = (
            round(executed_total / static_total, 3)
            if static_total > 0 else None)
    result["executed_assert_measurement_complete"] = bool(
        lookup is not None and measured_count == len(items))
    result["measured_test_count"] = measured_count
    result["unmeasured_test_count"] = (
        len(unmeasured) if lookup is not None else 0)
    result["static_assert_sites"] = static_total
    result["static_assert_statement_sites"] = assert_total
    result["static_raises_sites"] = raises_total
    result["vacuous_tests"] = _bounded_names(vacuous, max_names_v)
    result["vacuous_test_count"] = len(vacuous)
    result["zero_executed_assertion_tests"] = _bounded_names(
        zero_executed, max_names_v)
    result["zero_executed_assertion_count"] = len(zero_executed)
    result["unmeasured_tests"] = _bounded_names(unmeasured, max_names_v)
    parse_error_names = _bounded_names(parse_errors, max_names_v)
    result["parse_errors"] = parse_error_names
    result["parse_error_count"] = len(parse_errors)
    result["input_errors"] = _bounded_errors(input_errors, max_names_v)
    result["tests"] = details

    quality_entries = [
        entry for entry in items if isinstance(entry, Mapping)]
    quality = _assertion_quality.assertion_quality_problems(quality_entries)
    raw_stats = quality.get("stats") if isinstance(quality, Mapping) else {}
    if not isinstance(raw_stats, Mapping):
        raw_stats = {}
    stats = {
        key: int(raw_stats.get(key) or 0)
        for key in _QUALITY_STAT_KEYS
    }
    assertions_q = stats["assertions"]
    weak_q = stats["weak"]
    result["assertion_quality_stats"] = stats
    result["weak_assertion_sites"] = weak_q
    result["weak_assertion_ratio"] = (
        round(weak_q / assertions_q, 3) if assertions_q > 0 else 0.0)

    assumptions = [
        "static_assert_sites counts ast.Assert statements and raises-style "
        "call sites (for example pytest.raises) across the test source; "
        "conditionally executed, skipped or inactive sites cannot be known "
        "statically",
        "executed assertion counts intersect static site line numbers with "
        "supplied executed lines; this is line-based, so every static site "
        "on an executed line counts as executed",
        "weak_assertion_ratio uses assertion_quality stats over ast.Assert "
        "statements only; raises checks are not in its denominator",
    ]
    if not execution_provided:
        assumptions.append(
            "per_test_executed_lines was not provided; executed assertion "
            "metrics are None (unavailable) rather than assumed zero")
    elif lookup is None:
        assumptions.append(
            "per_test_executed_lines was provided in an unsupported form; "
            "executed assertion metrics are unavailable")
    elif not result["executed_assert_measurement_complete"]:
        assumptions.append(
            "some tests have no executed line data; executed assertion "
            "ratio is computed only over measured tests")
    result["assumptions"] = assumptions
    result["ok"] = not parse_errors and not result["input_errors"]
    return result
