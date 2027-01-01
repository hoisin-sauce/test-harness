"""Non-scoring mutation diagnostics tied to baseline-failing tests.

Official mutation scoring remains unchanged: only baseline-passing tests are
scored and ``valid_mutants``/``caught_mutants``/``mutation_score``/``verdict``
are calculated exactly as before.  This module only attaches a separate
``mutation_diagnostics`` report that lists surviving mutants, excluded
baseline-failing tests, and optional coverage ties when a surviving mutant's
target edit lines intersect lines executed by baseline-failing tests.

Diagnostic labels are never ``caught``/``valid`` and never affect official
counts or verdicts.  The optional deep failure-difference probe is off by
default and only classifies ``unchanged_failure`` / ``failure_changed`` /
``passes_on_mutant``.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

SCHEMA_VERSION = 1
DEFAULT_MAX_FAILING_TESTS = 8
DEFAULT_MAX_SURVIVORS = 24
DEFAULT_MAX_PROBE_MUTANTS = 2
DEFAULT_MAX_PROBE_TESTS = 4
MAX_DESCRIPTION_CHARS = 180
MAX_LINES_PER_MUTANT = 200
MAX_SOURCE_BYTES = 2_000_000
PROBE_CLASSIFICATIONS = (
    "unchanged_failure", "failure_changed", "passes_on_mutant",
)
_TRUTHY_FALSE = frozenset({"", "0", "false", "no", "off"})
_ERROR_TOKEN = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\b")


def _flag(value: object, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in _TRUTHY_FALSE


def diagnostics_enabled(value: object = None) -> bool:
    """Return whether diagnostics are enabled (env default: off / ``0``)."""
    if value is not None:
        return _flag(value, False)
    return _flag(os.environ.get("INVARIANT_MUTATION_DIAGNOSTICS", "0"), False)


# Compatibility alias with the feature flag name.
mutation_diagnostics_enabled = diagnostics_enabled


def probe_enabled(value: object = None) -> bool:
    """Return whether the optional failure-difference probe is enabled."""
    if value is not None:
        return _flag(value, False)
    return _flag(os.environ.get("INVARIANT_MUTATION_PROBE", "0"), False)


def _text(value: object, limit: int = MAX_DESCRIPTION_CHARS) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if limit > 0 and len(text) > limit:
        return text[: max(0, limit - 3)].rstrip() + "..."
    return text


def _int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        out = int(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0 else None


def _int_list(value: object, limit: int = MAX_LINES_PER_MUTANT) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = [value]
    if isinstance(value, dict):
        if any(key in value for key in (
                "line", "lines", "target_line", "target_lines",
                "start_line", "end_line")):
            out: set[int] = set()
            for key in ("line", "lines", "target_line", "target_lines"):
                if key in value:
                    out.update(_int_list(value.get(key), limit))
            start = _int(value.get("start_line"))
            end = _int(value.get("end_line"))
            if start:
                out.add(start)
                if end and end >= start and end - start <= 200:
                    out.update(range(start, end + 1))
            return sorted(out)[:limit]
        out = set()
        for item in list(value.values())[:64]:
            out.update(_int_list(item, limit))
        return sorted(out)[:limit]
    if isinstance(value, str) or not isinstance(
            value, (list, tuple, set, frozenset)):
        return []
    out = set()
    for item in value:
        line = _int(item)
        if line:
            out.add(line)
        if len(out) >= limit:
            break
    return sorted(out)[:limit]


def _norm_path(path: object) -> str:
    return str(path or "").replace("\\", "/").lstrip("./").lower()


def _paths_match(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return (left == right or left.endswith("/" + right)
            or right.endswith("/" + left)
            or left.rsplit("/", 1)[-1] == right.rsplit("/", 1)[-1])


def _mutant_paths(mutant: dict) -> list[str]:
    paths: list[str] = []
    edits = mutant.get("edits")
    if isinstance(edits, (list, tuple)):
        for edit in edits:
            if isinstance(edit, dict):
                path = _norm_path(edit.get("path"))
                if path and path not in paths:
                    paths.append(path)
    path = _norm_path(mutant.get("path") or mutant.get("target_file"))
    if path and path not in paths:
        paths.append(path)
    return paths


def _edits_lines(mutant: dict) -> list[int]:
    lines: set[int] = set()
    for key in ("target_line", "target_lines", "line", "lines",
                "edit_lines", "mutated_lines"):
        if key in mutant:
            lines.update(_int_list(mutant.get(key)))
    edits = mutant.get("edits")
    if isinstance(edits, (list, tuple)):
        for edit in edits:
            if not isinstance(edit, dict):
                continue
            for key in ("line", "lines", "target_line", "target_lines"):
                if key in edit:
                    lines.update(_int_list(edit.get(key)))
            start = _int(edit.get("start_line"))
            end = _int(edit.get("end_line"))
            if start:
                lines.add(start)
                if end and end >= start and end - start <= 200:
                    lines.update(range(start, end + 1))
    return sorted(lines)[:MAX_LINES_PER_MUTANT]


def _edit_path_lines_from_workspace(mutant: dict,
                                    workspace: object) -> list[int]:
    if not workspace:
        return []
    root = Path(str(workspace))
    lines: set[int] = set()
    edits = mutant.get("edits")
    if not isinstance(edits, (list, tuple)):
        return []
    for edit in edits:
        if not isinstance(edit, dict):
            continue
        rel = str(edit.get("path") or "").replace("\\", "/").lstrip("/")
        find = str(edit.get("find") or "")
        if not rel or not find:
            continue
        path = (root / rel).resolve()
        try:
            if root.resolve() not in path.parents and path != root.resolve():
                continue
            if not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except (OSError, UnicodeError, ValueError):
            continue
        start = text.find(find)
        if start < 0:
            continue
        first = text.count("\n", 0, start) + 1
        span = max(0, find.count("\n"))
        for lineno in range(first, first + span + 1):
            lines.add(lineno)
    return sorted(lines)[:MAX_LINES_PER_MUTANT]


def _lookup_target_lines(mutant: dict, index: int,
                         target_edit_lines: object) -> tuple[list[int], list[str]]:
    explicit_paths: list[str] = []
    if isinstance(target_edit_lines, (list, tuple)):
        if index < len(target_edit_lines):
            item = target_edit_lines[index]
            if isinstance(item, dict) and not any(
                    key in item for key in ("line", "lines", "target_line",
                                            "target_lines")):
                for path, value in item.items():
                    explicit_paths.append(_norm_path(path))
                return _int_list(item), explicit_paths
            return _int_list(item), explicit_paths
        return [], explicit_paths
    if isinstance(target_edit_lines, dict):
        keys = {str(key): key for key in target_edit_lines}
        identifiers = [str(index)]
        for key in ("id", "index", "description"):
            if mutant.get(key) is not None:
                identifiers.append(str(mutant.get(key)))
        for ident in identifiers:
            if ident in keys:
                value = target_edit_lines[keys[ident]]
                if isinstance(value, dict) and not any(
                        k in value for k in ("line", "lines", "target_line",
                                             "target_lines")):
                    for path, inner in value.items():
                        explicit_paths.append(_norm_path(path))
                    lines = _int_list(value)
                else:
                    lines = _int_list(value)
                if lines:
                    return lines, explicit_paths
        if any(k in target_edit_lines for k in (
                "line", "lines", "target_line", "target_lines")):
            return _int_list(target_edit_lines), explicit_paths
        mutant_paths = _mutant_paths(mutant)
        matched: set[int] = set()
        found_path = False
        for raw_path, value in list(target_edit_lines.items())[:64]:
            norm = _norm_path(raw_path)
            if mutant_paths and not any(
                    _paths_match(norm, mp) for mp in mutant_paths):
                continue
            if mutant_paths:
                found_path = True
            matched.update(_int_list(value))
            if norm:
                explicit_paths.append(norm)
        if found_path or matched:
            return sorted(matched)[:MAX_LINES_PER_MUTANT], explicit_paths
    return [], explicit_paths


def mutant_target_lines(mutant: dict, index: int = 0,
                        target_edit_lines: object = None,
                        workspace: object = None) -> list[int]:
    """Return bounded target line numbers for one mutant (public helper)."""
    if not isinstance(mutant, dict):
        return []
    lines, _paths = _lookup_target_lines(mutant, index, target_edit_lines)
    if not lines:
        lines = _edits_lines(mutant)
    if not lines:
        lines = _edit_path_lines_from_workspace(mutant, workspace)
    return sorted(set(lines))[:MAX_LINES_PER_MUTANT]


def _target_paths_for(mutant: dict, index: int,
                      target_edit_lines: object) -> list[str]:
    _lines, explicit = _lookup_target_lines(mutant, index, target_edit_lines)
    paths = list(explicit)
    for path in _mutant_paths(mutant):
        if path not in paths:
            paths.append(path)
    return paths


def _normalize_baseline_failing(result: object,
                                baseline_failing_tests: object
                                ) -> list[str]:
    names: list[str] = []
    if baseline_failing_tests is not None:
        raw = baseline_failing_tests
        if isinstance(raw, dict):
            values = list(raw.keys())
        elif isinstance(raw, (list, tuple, set, frozenset)):
            values = list(raw)
        else:
            values = [raw]
        for item in values:
            if isinstance(item, dict):
                name = item.get("name") or item.get("test")
            else:
                name = item
            name = _text(name, 200)
            if name and name not in names:
                names.append(name)
    if isinstance(result, dict):
        tests = result.get("tests")
        if isinstance(tests, (list, tuple)):
            for entry in tests:
                if not isinstance(entry, dict):
                    continue
                if entry.get("flaky"):
                    continue
                baseline = entry.get("baseline")
                ok = bool(baseline.get("ok")) if isinstance(baseline,
                                                             dict) else False
                if ok:
                    continue
                name = _text(entry.get("name") or entry.get("test_name"), 200)
                if name and name not in names:
                    names.append(name)
    return sorted(set(names))


def _normalize_executed(executed: object) -> dict:
    """Normalize one test's executed-line data into flat + path mappings."""
    flat: set[int] = set()
    by_path: dict[str, set[int]] = {}
    if isinstance(executed, dict):
        for key, value in list(executed.items())[:256]:
            path = _norm_path(key)
            lines = set(_int_list(value))
            if path and lines:
                by_path.setdefault(path, set()).update(lines)
            elif lines:
                flat.update(lines)
    elif isinstance(executed, (list, tuple, set, frozenset)):
        flat.update(_int_list(executed))
    return {"flat": flat, "by_path": by_path}


def _intersects_target(executed: dict, target_lines: set[int],
                       target_paths: list[str]) -> bool:
    if not target_lines:
        return False
    by_path = executed.get("by_path") or {}
    flat = executed.get("flat") or set()
    if by_path and target_paths:
        matched: set[int] = set()
        for path, lines in by_path.items():
            if any(_paths_match(path, tp) for tp in target_paths):
                matched.update(lines)
        return bool(matched & target_lines)
    if by_path and not target_paths:
        union: set[int] = set()
        for lines in by_path.values():
            union.update(lines)
        return bool(union & target_lines)
    return bool(flat & target_lines)


def _tests_covering(executed_map: object, target_lines: list[int],
                    target_paths: list[str],
                    failing_names: list[str]) -> list[str]:
    line_set = set(target_lines)
    if not line_set or not isinstance(executed_map, dict):
        return []
    covering: list[str] = []
    for name in failing_names:
        normalized = _normalize_executed(executed_map.get(name))
        if not normalized["flat"] and not normalized["by_path"]:
            continue
        if _intersects_target(normalized, line_set, target_paths):
            covering.append(name)
    return sorted(set(covering))


def _is_survivor(mutant: dict) -> bool:
    if mutant.get("caught") is True:
        return False
    if "valid" in mutant:
        return bool(mutant.get("valid"))
    if mutant.get("invalid") is True:
        return False
    return mutant.get("applied", True) is not False


def _sanitize_probe_entries(probe_results: object,
                            max_mutants: int,
                            max_tests: int) -> list[dict]:
    raw = probe_results
    if isinstance(raw, dict):
        raw = raw.get("entries")
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict] = []
    cap = max(1, max_mutants * max_tests)
    for item in raw:
        if not isinstance(item, dict):
            continue
        classification = str(item.get("classification") or "").strip()
        if classification not in PROBE_CLASSIFICATIONS:
            continue
        entry = {
            "mutant_index": item.get("mutant_index"),
            "test": _text(item.get("test"), 200),
            "classification": classification,
            "diagnostic_only": True,
            "score_impact": "none",
        }
        out.append(entry)
        if len(out) >= cap:
            break
    out.sort(key=lambda e: (
        e.get("mutant_index") if isinstance(e.get("mutant_index"), int) else -1,
        e.get("test") or "", e.get("classification") or ""))
    return out


def build_mutation_diagnostics(source, baseline_failing_tests=None,
                               executed_lines_by_test=None,
                               target_edit_lines=None, *, probe_results=None,
                               workspace=None,
                               max_failing_tests=DEFAULT_MAX_FAILING_TESTS,
                               max_survivors=DEFAULT_MAX_SURVIVORS,
                               max_probe_mutants=DEFAULT_MAX_PROBE_MUTANTS,
                               max_probe_tests=DEFAULT_MAX_PROBE_TESTS) -> dict:
    """Build a non-scoring ``mutation_diagnostics`` report.

    ``source`` may be an execution result dict (with ``mutations``/``tests``) or
    a mutant list / ``{"mutants": [...]}`` mapping.  Official counts are only
    copied through; this function never changes them and never scores
    baseline-failing tests.
    """
    official: dict = {}
    mutants: list = []
    if isinstance(source, dict):
        raw = source.get("mutations")
        if not isinstance(raw, (list, tuple)):
            raw = source.get("mutants")
        if isinstance(raw, (list, tuple)):
            mutants = list(raw)
        for key in ("mutation_score", "valid_mutants", "caught_mutants",
                    "verdict"):
            if key in source:
                official[key] = source.get(key)
    elif isinstance(source, (list, tuple)):
        mutants = list(source)
    max_fail = max(1, min(64, int(max_failing_tests or 0) or 1))
    max_surv = max(1, min(128, int(max_survivors or 0) or 1))
    max_pm = max(0, min(16, int(max_probe_mutants or 0)))
    max_pt = max(1, min(32, int(max_probe_tests or 0) or 1))

    all_failing = _normalize_baseline_failing(source, baseline_failing_tests)
    failing_names = all_failing[:max_fail]
    executed_map = executed_lines_by_test \
        if isinstance(executed_lines_by_test, dict) else {}
    coverage_names = [n for n in failing_names if n in executed_map]
    coverage_available = any(
        _normalize_executed(executed_map.get(n))["flat"]
        or _normalize_executed(executed_map.get(n))["by_path"]
        for n in coverage_names)

    survivors: list[dict] = []
    tied_count = 0
    total_survivors = 0
    for index, mutant in enumerate(mutants):
        if not isinstance(mutant, dict) or not _is_survivor(mutant):
            continue
        total_survivors += 1
        lines = mutant_target_lines(
            mutant, index, target_edit_lines, workspace)
        paths = _target_paths_for(mutant, index, target_edit_lines)
        covering = _tests_covering(
            executed_map, lines, paths, failing_names)
        if covering:
            tied_count += 1
        if len(survivors) >= max_surv:
            continue
        survivors.append({
            "mutant_index": index,
            "description": _text(mutant.get("description")),
            "target_lines": lines,
            "covered_by_baseline_failing": covering,
            "baseline_coverage_tie": bool(covering),
            "diagnostic_only": True,
            "score_impact": "none",
        })
    probe_entries = _sanitize_probe_entries(
        probe_results, max_pm, max_pt)
    probe_enabled_flag = bool(
        probe_results is not None or probe_enabled())
    report = {
        "schema_version": SCHEMA_VERSION,
        "diagnostic_only": True,
        "scoring_impact": "none",
        "official_counts_unchanged": True,
        "official": official,
        "excluded_failing_tests": failing_names,
        "excluded_failing_test_count": len(all_failing),
        "excluded_failing_tests_truncated": len(all_failing) > len(
            failing_names),
        "surviving_mutants": survivors,
        "surviving_mutant_count": total_survivors,
        "survivors_truncated": total_survivors > len(survivors),
        "tied_survivor_count": tied_count,
        "untied_survivor_count": max(0, total_survivors - tied_count),
        "baseline_failing_coverage_available": coverage_available,
        "baseline_failing_tests_with_coverage": coverage_names,
        "probe": {
            "enabled": probe_enabled_flag,
            "classifications": list(PROBE_CLASSIFICATIONS),
            "max_mutants": max_pm,
            "max_tests": max_pt,
            "entries": probe_entries,
            "evaluated": len(probe_entries),
            "diagnostic_only": True,
        },
        "caps": {
            "max_failing_tests": max_fail,
            "max_survivors": max_surv,
            "max_probe_mutants": max_pm,
            "max_probe_tests": max_pt,
        },
    }
    return _json_safe(report)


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
        return sorted(_json_safe(item) for item in value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return _text(value)


def _outcome_parts(result: object) -> tuple[bool, str, str]:
    if isinstance(result, bool):
        return result, "", ""
    if not isinstance(result, dict):
        return bool(result), "", _text(result, 4000)
    ok = result.get("ok")
    if ok is None:
        ok = result.get("passed")
    if ok is None:
        rc = result.get("rc")
        ok = rc == 0 if isinstance(rc, int) else False
    tail = result.get("tail")
    if tail is None:
        tail = result.get("output")
    if tail is None:
        tail = result.get("stdout")
    if tail is None:
        tail = result.get("stderr")
    text = str(tail or "")[-4000:]
    err_class = ""
    for raw in text.splitlines()[-160:]:
        stripped = raw.strip()
        if not stripped:
            continue
        candidate = stripped[1:].strip() if stripped.startswith("E") else stripped
        m = _ERROR_TOKEN.match(candidate)
        if m and re.search(
                r"(?:Error|Exception|Warning|Failed)$", m.group(1)):
            err_class = m.group(1)
    normalized = re.sub(r"\s+", " ", text).strip()
    normalized = re.sub(r"0x[0-9a-fA-F]+", "0x?", normalized)
    return bool(ok), err_class, normalized


def classify_probe_outcome(baseline_result: object,
                           mutant_result: object) -> str:
    """Classify one diagnostic mutant rerun without scoring it.

    Returns one of ``unchanged_failure``, ``failure_changed``, or
    ``passes_on_mutant``.  Never returns a caught/valid label.
    """
    _baseline_ok, baseline_cls, baseline_tail = _outcome_parts(
        baseline_result)
    mutant_ok, mutant_cls, mutant_tail = _outcome_parts(mutant_result)
    if mutant_ok:
        return "passes_on_mutant"
    if (baseline_cls == mutant_cls and baseline_tail == mutant_tail):
        return "unchanged_failure"
    return "failure_changed"


def probe_mutant_outcome(baseline_result: object, mutant_result: object, *,
                         test_name: object = "",
                         mutant_index: object = None) -> dict:
    """Return a sanitized diagnostic probe record for one rerun."""
    classification = classify_probe_outcome(baseline_result, mutant_result)
    return {
        "mutant_index": mutant_index,
        "test": _text(test_name, 200),
        "classification": classification,
        "diagnostic_only": True,
        "score_impact": "none",
    }


def run_mutation_failure_probe(mutants, baseline_failing_tests,
                               run_fn, baseline_outcomes=None, *,
                               max_mutants=DEFAULT_MAX_PROBE_MUTANTS,
                               max_tests=DEFAULT_MAX_PROBE_TESTS) -> dict:
    """Optional bounded diagnostic probe over surviving mutants (off default).

    ``run_fn(mutant, test_name)`` must return a result dict/bool.  The caller
    is responsible for checking ``probe_enabled()`` before invoking this
    helper.  Probe calls never change official mutation counts.
    """
    max_m = max(0, min(16, int(max_mutants or 0)))
    max_t = max(1, min(32, int(max_tests or 0) or 1))
    if max_m <= 0 or not callable(run_fn):
        return {
            "enabled": False, "entries": [], "evaluated": 0,
            "calls": 0, "truncated": False, "diagnostic_only": True,
            "max_mutants": max_m, "max_tests": max_t,
        }
    survivors = [
        (index, mutant) for index, mutant in enumerate(mutants or [])
        if isinstance(mutant, dict) and _is_survivor(mutant)
    ]
    survivor_truncated = len(survivors) > max_m
    survivors = survivors[:max_m]
    failing = _normalize_baseline_failing({}, baseline_failing_tests)
    failing_truncated = len(failing) > max_t
    failing = failing[:max_t]
    outcomes = baseline_outcomes if isinstance(baseline_outcomes, dict) else {}
    entries: list[dict] = []
    calls = 0
    errors = 0
    for index, mutant in survivors:
        for test_name in failing:
            try:
                mutant_result = run_fn(mutant, test_name)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError,
                    AttributeError, TimeoutError):
                errors += 1
                continue
            calls += 1
            entries.append(probe_mutant_outcome(
                outcomes.get(test_name), mutant_result,
                test_name=test_name, mutant_index=index))
    entries.sort(key=lambda e: (
        e.get("mutant_index") if isinstance(e.get("mutant_index"), int)
        else -1, e.get("test") or ""))
    return _json_safe({
        "enabled": True,
        "entries": entries,
        "evaluated": len(entries),
        "calls": calls,
        "errors": errors,
        "truncated": bool(survivor_truncated or failing_truncated),
        "diagnostic_only": True,
        "score_impact": "none",
        "max_mutants": max_m,
        "max_tests": max_t,
    })


def collect_failing_coverage(result: object, pending_baseline,
                             coverage_runner, *,
                             max_tests=DEFAULT_MAX_FAILING_TESTS) -> dict:
    """Collect coverage only for baseline-failing tests (bounded, optional)."""
    if not isinstance(result, dict) or not callable(coverage_runner):
        return {}
    cap = max(1, min(8, int(max_tests or 0) or 1))
    failing = _normalize_baseline_failing(result, None)[:cap]
    files: dict[str, object] = {}
    if isinstance(pending_baseline, (list, tuple)):
        for item in pending_baseline:
            if not isinstance(item, dict):
                continue
            entry = item.get("entry")
            if not isinstance(entry, dict):
                continue
            name = _text(entry.get("name") or entry.get("test_name"), 200)
            if name in failing and name not in files:
                file_obj = item.get("file")
                if file_obj is None:
                    file_obj = item.get("path")
                if file_obj is not None:
                    files[name] = file_obj
    out: dict[str, dict] = {}
    for name in failing:
        file_obj = files.get(name)
        if file_obj is None:
            continue
        try:
            run = coverage_runner(file_obj)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError,
                AttributeError, TimeoutError):
            continue
        if isinstance(run, dict) and isinstance(run.get("executed"), dict):
            executed = {}
            for path, lines in run["executed"].items():
                clean_lines = _int_list(lines)
                if clean_lines:
                    executed[str(path)] = clean_lines
            if executed:
                out[name] = executed
    return out


def attach_mutation_diagnostics(result, *, baseline_failing_tests=None,
                                executed_lines_by_test=None,
                                target_edit_lines=None, probe_results=None,
                                workspace=None,
                                max_failing_tests=DEFAULT_MAX_FAILING_TESTS,
                                max_survivors=DEFAULT_MAX_SURVIVORS) -> dict:
    """Attach ``mutation_diagnostics`` to a result dict without mutation.

    Returns a new dict with the diagnostics key appended last.  Existing
    official fields/order are preserved for every key; the input dict is not
    modified.
    """
    if not isinstance(result, dict):
        return {"mutation_diagnostics": build_mutation_diagnostics(
            result, baseline_failing_tests=baseline_failing_tests,
            executed_lines_by_test=executed_lines_by_test,
            target_edit_lines=target_edit_lines,
            probe_results=probe_results, workspace=workspace,
            max_failing_tests=max_failing_tests,
            max_survivors=max_survivors)}
    report = build_mutation_diagnostics(
        result, baseline_failing_tests=baseline_failing_tests,
        executed_lines_by_test=executed_lines_by_test,
        target_edit_lines=target_edit_lines,
        probe_results=probe_results, workspace=workspace,
        max_failing_tests=max_failing_tests,
        max_survivors=max_survivors)
    updated = dict(result)
    updated["mutation_diagnostics"] = report
    return updated


def maybe_attach_mutation_diagnostics(result, pending_baseline, workspace,
                                      coverage_runner,
                                      coverage_timeout=None,
                                      source_mutations=None) -> dict:
    """Env-gated validate_one hook: diagnostics only when enabled.

    ``INVARIANT_MUTATION_DIAGNOSTICS`` defaults to ``0``.  When disabled the
    original result is returned unchanged.  When enabled failed-test coverage
    is collected with the existing coverage runner and diagnostics are
    appended without touching official counts/verdict/coverage.
    """
    if not diagnostics_enabled():
        return result
    if not isinstance(result, dict):
        return result
    failing_cov = collect_failing_coverage(
        result, pending_baseline, coverage_runner)
    target_lines = {}
    if isinstance(source_mutations, (list, tuple)):
        for index, mutant in enumerate(source_mutations):
            if isinstance(mutant, dict):
                lines = mutant_target_lines(
                    mutant, index, None, workspace)
                if lines:
                    target_lines[str(index)] = lines
    updated = attach_mutation_diagnostics(
        result, executed_lines_by_test=failing_cov,
        target_edit_lines=target_lines or None, workspace=workspace)
    result["mutation_diagnostics"] = updated["mutation_diagnostics"]
    return result


compute_mutation_diagnostics = build_mutation_diagnostics
mutation_diagnostics_report = build_mutation_diagnostics
attach_diagnostics = attach_mutation_diagnostics
