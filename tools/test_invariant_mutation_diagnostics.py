"""Synthetic CPU tests for non-scoring mutation diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant import execution as it  # noqa: E402
from harness.invariant.support import mutation_diagnostics as md  # noqa: E402


def _mutation(description="mutant", *, valid=True, caught=False, **extra):
    item = {
        "description": description,
        "applied": True,
        "valid": valid,
        "caught": caught,
        "runs": [],
    }
    item.update(extra)
    return item


def _survivor_report():
    mutants = [
        # survivor, target line via explicit edit line
        {"description": "return wrong value", "applied": True,
         "valid": True, "caught": False,
         "edits": [{"path": "pkg/mod.py", "find": "x",
                    "replace": "y", "line": 10}]},
        # caught mutant is not a survivor
        _mutation("caught one", valid=True, caught=True,
                  edits=[{"path": "pkg/mod.py", "line": 10}]),
        # invalid mutant is not a survivor
        _mutation("invalid one", valid=False, caught=False,
                  edits=[{"path": "pkg/mod.py", "line": 10}]),
        # survivor whose line is not executed by failing tests
        {"description": "other line", "applied": True, "valid": True,
         "caught": False, "edits": [{"path": "pkg/mod.py", "line": 20}]},
    ]
    executed = {
        "test_fail_a": {"ws/pkg/mod.py": [10, 11]},
        "test_fail_b": {"ws/pkg/mod.py": [20, 99]},
        "test_pass": {"ws/pkg/mod.py": [10, 20]},
    }
    return md.build_mutation_diagnostics(
        {"mutations": mutants, "mutation_score": 0.5,
         "valid_mutants": 3, "caught_mutants": 1, "verdict": "enforced",
         "tests": [
             {"name": "test_pass", "baseline": {"ok": True}},
             {"name": "test_fail_a", "baseline": {"ok": False}},
             {"name": "test_fail_b", "baseline": {"ok": False}},
             {"name": "test_flaky", "flaky": True,
              "baseline": {"ok": True}},
         ]},
        baseline_failing_tests=["test_fail_a", "test_fail_b"],
        executed_lines_by_test=executed,
    )


def test_survivors_tie_to_baseline_failing_coverage_only():
    report = _survivor_report()
    assert report["diagnostic_only"] is True
    assert report["scoring_impact"] == "none"
    assert report["official_counts_unchanged"] is True
    assert report["official"] == {
        "mutation_score": 0.5, "valid_mutants": 3,
        "caught_mutants": 1, "verdict": "enforced"}
    assert report["excluded_failing_tests"] == [
        "test_fail_a", "test_fail_b"]
    assert report["excluded_failing_test_count"] == 2
    assert report["surviving_mutant_count"] == 2
    survivors = report["surviving_mutants"]
    assert len(survivors) == 2
    first = survivors[0]
    assert first["description"] == "return wrong value"
    assert first["target_lines"] == [10]
    assert first["covered_by_baseline_failing"] == ["test_fail_a"]
    assert first["baseline_coverage_tie"] is True
    assert first["diagnostic_only"] is True
    assert "caught" not in first and "valid" not in first
    second = survivors[1]
    assert second["covered_by_baseline_failing"] == ["test_fail_b"]
    assert report["tied_survivor_count"] == 2
    assert report["untied_survivor_count"] == 0
    # Passing tests are never used as tie labels.
    text = json.dumps(report, sort_keys=True)
    assert "test_pass" not in text
    assert "caught_mutant" not in json.dumps(survivors).lower()
    json.dumps(report, sort_keys=True)


def test_target_edit_lines_mapping_and_workspace_fallback(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "mod.py").write_text(
        "def f(x):\n    value = x + 1\n    return value\n",
        encoding="utf-8")
    mutant = {
        "description": "edit return", "applied": True, "valid": True,
        "caught": False,
        "edits": [{"path": "pkg/mod.py", "find": "return value",
                   "replace": "return value * 2"}],
    }
    report = md.build_mutation_diagnostics(
        [mutant],
        baseline_failing_tests=["test_f"],
        executed_lines_by_test={"test_f": {"pkg/mod.py": [3]}},
        workspace=ws,
    )
    survivor = report["surviving_mutants"][0]
    assert survivor["target_lines"] == [3]
    assert survivor["covered_by_baseline_failing"] == ["test_f"]

    mapped = md.build_mutation_diagnostics(
        [mutant], baseline_failing_tests=["test_f"],
        target_edit_lines={"pkg/mod.py": [2]},
        executed_lines_by_test={"test_f": {"pkg/mod.py": [3]}})
    assert mapped["surviving_mutants"][0]["target_lines"] == [2]
    assert mapped["surviving_mutants"][0][
        "covered_by_baseline_failing"] == []

    flat = md.build_mutation_diagnostics(
        [mutant], baseline_failing_tests=["test_f"],
        target_edit_lines=[3],
        executed_lines_by_test={"test_f": [3, 4]})
    assert flat["surviving_mutants"][0][
        "covered_by_baseline_failing"] == ["test_f"]


def test_caps_determinism_and_no_coverage_map():
    mutants = [
        {"description": f"m{i}", "applied": True, "valid": True,
         "caught": False, "edits": [{"path": "pkg/mod.py", "line": 6}]}
        for i in range(40)
    ]
    failing = [f"test_{i:02d}" for i in range(12)]
    report = md.build_mutation_diagnostics(
        mutants, baseline_failing_tests=failing)
    assert len(report["excluded_failing_tests"]) == 8
    assert report["excluded_failing_test_count"] == 12
    assert report["excluded_failing_tests_truncated"] is True
    assert len(report["surviving_mutants"]) == 24
    assert report["surviving_mutant_count"] == 40
    assert report["survivors_truncated"] is True
    assert report["baseline_failing_coverage_available"] is False
    again = md.build_mutation_diagnostics(
        mutants, baseline_failing_tests=failing)
    assert json.dumps(report, sort_keys=True) == json.dumps(
        again, sort_keys=True)

    custom = md.build_mutation_diagnostics(
        mutants, baseline_failing_tests=failing,
        max_failing_tests=3, max_survivors=2,
        executed_lines_by_test={
            "test_00": [6], "test_01": [6], "test_02": [6]})
    assert len(custom["excluded_failing_tests"]) == 3
    assert len(custom["surviving_mutants"]) == 2
    assert custom["tied_survivor_count"] == 40


def test_probe_helpers_are_off_by_default_and_never_score():
    assert md.probe_enabled() is False
    report = _survivor_report()
    assert report["probe"]["enabled"] is False
    assert report["probe"]["entries"] == []

    baseline = {"ok": False, "tail": "E   AssertionError: assert 1 == 2"}
    same = {"ok": False, "tail": "E   AssertionError: assert 1 == 2"}
    changed = {"ok": False, "tail": "E   TypeError: other failure"}
    passing = {"ok": True, "tail": ""}
    assert md.classify_probe_outcome(baseline, same) == "unchanged_failure"
    assert md.classify_probe_outcome(baseline, changed) == "failure_changed"
    assert md.classify_probe_outcome(baseline, passing) == "passes_on_mutant"
    record = md.probe_mutant_outcome(
        baseline, passing, test_name="test_fail", mutant_index=2)
    assert record["classification"] == "passes_on_mutant"
    assert record["diagnostic_only"] is True
    assert record["score_impact"] == "none"
    assert "caught" not in record and "valid" not in record

    mutants = [
        {"description": f"m{i}", "applied": True, "valid": True,
         "caught": False} for i in range(4)
    ]
    calls = {"n": 0}

    def run_fn(mutant, test_name):
        calls["n"] += 1
        if test_name == "test_b":
            return {"ok": True, "tail": ""}
        return baseline

    probe = md.run_mutation_failure_probe(
        mutants, ["test_a", "test_b", "test_c"], run_fn,
        baseline_outcomes={
            "test_a": baseline, "test_b": baseline, "test_c": baseline},
        max_mutants=2, max_tests=2)
    assert probe["enabled"] is True
    assert calls["n"] == 4
    assert probe["calls"] == 4
    assert probe["truncated"] is True
    assert len(probe["entries"]) == 4
    assert {e["classification"] for e in probe["entries"]} == {
        "unchanged_failure", "passes_on_mutant"}
    assert all(e["classification"] in md.PROBE_CLASSIFICATIONS
               for e in probe["entries"])
    assert "caught" not in json.dumps(probe["entries"]).lower()

    attached_probe = md.build_mutation_diagnostics(
        mutants, baseline_failing_tests=["test_a"],
        probe_results=[{"mutant_index": 0, "test": "test_a",
                        "classification": "unchanged_failure"},
                       {"mutant_index": 1, "test": "test_a",
                        "classification": "caught"}])
    entries = attached_probe["probe"]["entries"]
    assert len(entries) == 1
    assert entries[0]["classification"] == "unchanged_failure"


def test_attach_is_non_mutating_and_preserves_key_order():
    result = {
        "id": "I1", "verdict": "weak", "problems": [],
        "tests": [{"name": "test_fail",
                   "baseline": {"ok": False}}],
        "mutations": [{"description": "m", "applied": True,
                       "valid": True, "caught": False,
                       "edits": [{"path": "pkg/mod.py", "line": 2}]}],
        "mutation_score": 0.0, "valid_mutants": 1, "caught_mutants": 0,
        "coverage": None, "wall_s": 1.0,
    }
    original_keys = list(result)
    attached = md.attach_mutation_diagnostics(
        result, executed_lines_by_test={"test_fail": {"pkg/mod.py": [2]}})
    assert list(result) == original_keys
    assert "mutation_diagnostics" not in result
    assert list(attached) == original_keys + ["mutation_diagnostics"]
    for key in original_keys:
        assert attached[key] == result[key]
    diag = attached["mutation_diagnostics"]
    assert diag["official"]["mutation_score"] == 0.0
    assert diag["official"]["verdict"] == "weak"
    assert diag["excluded_failing_tests"] == ["test_fail"]
    assert diag["surviving_mutants"][0][
        "covered_by_baseline_failing"] == ["test_fail"]
    assert md.attach_diagnostics is md.attach_mutation_diagnostics
    assert md.compute_mutation_diagnostics is md.build_mutation_diagnostics


def test_collect_failing_coverage_caps_and_handles_runner_errors():
    result = {"tests": [
        {"name": f"test_{i}", "baseline": {"ok": False}}
        for i in range(12)
    ]}
    pending = [
        {"entry": {"name": f"test_{i}"}, "file": f"file_{i}.py"}
        for i in range(12)
    ]
    calls = []

    def runner(file_obj):
        calls.append(file_obj)
        if file_obj == "file_1.py":
            raise RuntimeError("coverage timeout")
        return {"ok": False, "executed": {"pkg/mod.py": [3]}}

    coverage = md.collect_failing_coverage(
        result, pending, runner, max_tests=4)
    assert len(calls) == 4
    assert "test_0" in coverage
    assert "test_1" not in coverage
    assert coverage["test_0"] == {"pkg/mod.py": [3]}

    timeout_runner = lambda file_obj: {
        "ok": False, "executed": {}, "tail": "coverage timeout after 5s"}
    assert md.collect_failing_coverage(
        result, pending, timeout_runner, max_tests=2) == {}


def _make_ws(tmp_path):
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


def test_execution_integration_score_identical_on_off(tmp_path, monkeypatch):
    ws = _make_ws(tmp_path)
    inv = it.normalize_invariants([{
        "id": "I1", "statement": "add returns a difference",
        "target": "mypkg.core:add"}])[0]
    rec = {"invariant": inv,
           "generation": {
               "tests": [
                   {"name": "test_weak", "kind": "positive",
                    "code": ("from mypkg.core import add\n\n"
                             "def test_weak():\n"
                             "    assert add(2, 3) is not None\n")},
                   {"name": "test_bad_assertion", "kind": "positive",
                    "code": ("from mypkg.core import add\n\n"
                             "def test_bad_assertion():\n"
                             "    assert add(2, 3) == 6\n")},
               ],
               "mutations": [{
                   "description": "subtract instead of add",
                   "edits": [{"path": "mypkg/core.py",
                              "find": "return a + b",
                              "replace": "return a - b"}],
               }],
           }}
    monkeypatch.delenv("INVARIANT_MUTATION_DIAGNOSTICS", raising=False)
    monkeypatch.delenv("INVARIANT_MUTATION_PROBE", raising=False)
    work_off = tmp_path / "work_off"
    work_off.mkdir()
    off = it.validate_one(
        rec, ws, work_off, min_mutation_score=0.5,
        min_valid_mutants=1, coverage=True, eval_fanout=1)
    assert "mutation_diagnostics" not in off

    monkeypatch.setenv("INVARIANT_MUTATION_DIAGNOSTICS", "1")
    work_on = tmp_path / "work_on"
    work_on.mkdir()
    on = it.validate_one(
        rec, ws, work_on, min_mutation_score=0.5,
        min_valid_mutants=1, coverage=True, eval_fanout=1)
    assert "mutation_diagnostics" in on
    assert list(on)[:len(off)] == list(off)
    assert list(on)[-1] == "mutation_diagnostics"
    for key in ("verdict", "mutation_score", "valid_mutants",
                "caught_mutants", "problems", "baseline"):
        assert on[key] == off[key], key
    assert on["mutations"] == off["mutations"]
    assert on["coverage"] == off["coverage"]
    diag = on["mutation_diagnostics"]
    assert diag["diagnostic_only"] is True
    assert diag["official"]["mutation_score"] == on["mutation_score"]
    assert diag["official"]["verdict"] == on["verdict"]
    assert diag["official"]["valid_mutants"] == on["valid_mutants"]
    assert diag["official"]["caught_mutants"] == on["caught_mutants"]
    assert diag["excluded_failing_tests"] == ["test_bad_assertion"]
    assert diag["surviving_mutant_count"] == 1
    survivor = diag["surviving_mutants"][0]
    assert survivor["description"] == "subtract instead of add"
    assert survivor["covered_by_baseline_failing"] == ["test_bad_assertion"]
    assert "caught" not in survivor and "valid" not in survivor
    assert diag["probe"]["enabled"] is False
    # Failing test does not appear in official mutation runs.
    for mutant in on["mutations"]:
        for run in mutant.get("runs") or []:
            assert run.get("test") != "test_bad_assertion"

    monkeypatch.setenv("INVARIANT_MUTATION_DIAGNOSTICS", "false")
    work_off2 = tmp_path / "work_off2"
    work_off2.mkdir()
    disabled = it.validate_one(
        rec, ws, work_off2, min_mutation_score=0.5,
        min_valid_mutants=1, coverage=True, eval_fanout=1)
    assert "mutation_diagnostics" not in disabled
    assert disabled["mutation_score"] == off["mutation_score"]
    assert disabled["verdict"] == off["verdict"]


def test_execution_integration_keeps_no_baseline_early_return(tmp_path,
                                                              monkeypatch):
    ws = _make_ws(tmp_path)
    inv = it.normalize_invariants([{
        "id": "I1", "statement": "add returns a sum",
        "target": "mypkg.core:add"}])[0]
    rec = {"invariant": inv,
           "generation": {
               "tests": [{
                   "name": "test_bad_assertion", "kind": "positive",
                   "code": ("from mypkg.core import add\n\n"
                            "def test_bad_assertion():\n"
                            "    assert add(2, 3) == 6\n")}],
               "mutations": [],
           }}
    monkeypatch.setenv("INVARIANT_MUTATION_DIAGNOSTICS", "1")
    work = tmp_path / "work"
    work.mkdir()
    result = it.validate_one(rec, ws, work, eval_fanout=1)
    assert result["verdict"] == "invalid"
    assert result["problems"] == ["no test passes the baseline"]
    diag = result["mutation_diagnostics"]
    assert diag["diagnostic_only"] is True
    assert diag["official"]["verdict"] == "invalid"
    assert diag["official"]["mutation_score"] is None
    assert diag["excluded_failing_tests"] == ["test_bad_assertion"]
    assert diag["surviving_mutant_count"] == 0
    assert isinstance(result["wall_s"], (int, float))
