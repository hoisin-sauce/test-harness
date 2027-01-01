"""Synthetic CPU integration tests for additive evaluation quality metrics."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT), str(ROOT / "tools"), str(ROOT / "buildchain")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from harness.invariant import execution as ex  # noqa: E402
from harness.invariant.support import execution_quality as eq  # noqa: E402
import design_heldout_bench as dh  # noqa: E402


def _write_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "synthpkg").mkdir(parents=True)
    (ws / "synthpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "synthpkg" / "ops.py").write_text(
        "def clamp(x):\n"
        "    if x < 0:\n"
        "        return 0\n"
        "    return x\n",
        encoding="utf-8",
    )
    return ws


def _invariant() -> dict:
    return {
        "id": "I1",
        "statement": "clamp(x) returns x for non-negative x and 0 for negatives",
        "target": "synthpkg.ops:clamp",
        "covers": ["clamp"],
        "oracle": "relation",
    }


def _rec(*mutations: dict, tests: list[dict] | None = None) -> dict:
    if tests is None:
        tests = [{
            "name": "test_clamp_basic",
            "kind": "positive",
            "code": ("from synthpkg.ops import clamp\n\n"
                     "def test_clamp_basic():\n"
                     "    assert clamp(3) == 3\n"),
        }]
    return {
        "invariant": _invariant(),
        "generation": {"tests": tests, "mutations": list(mutations)},
    }


def test_validate_one_rich_outcomes_timeout_infra_excluded_clean_only(
        tmp_path, monkeypatch):
    ws = _write_ws(tmp_path)
    markers = {
        "return x * 2": "return x * 2  # MARK_PASS",
    }
    mutations = [
        {"description": "replace with timeout marker",
         "edits": [{"path": "synthpkg/ops.py", "find": "return x",
                    "replace": "return x  # MARK_TIMEOUT"}]},
        {"description": "replace with infra marker",
         "edits": [{"path": "synthpkg/ops.py", "find": "return 0",
                    "replace": "return 0  # MARK_INFRA"}]},
        {"description": "replace with assertion failure marker",
         "edits": [{"path": "synthpkg/ops.py", "find": "return 0",
                    "replace": "return 0  # MARK_ASSERT_FAIL"}]},
        {"description": "replace with pass marker",
         "edits": [{"path": "synthpkg/ops.py", "find": "return x",
                    "replace": "return x  # MARK_PASS"}]},
    ]
    assert markers

    def fake_run_pytest(scratch, test_file, timeout=30):
        source = (Path(scratch) / "synthpkg" / "ops.py").read_text(
            encoding="utf-8")
        if "MARK_TIMEOUT" in source:
            return {"ok": False, "rc": None,
                    "tail": "timeout after 5s" + "x" * 500}
        if "MARK_INFRA" in source:
            return {"ok": False, "rc": None, "tail": "error: worker crashed"}
        if "MARK_ASSERT_FAIL" in source:
            return {"ok": False, "rc": 1,
                    "tail": "X" * 500 + "\nE   AssertionError: assert 1 == 2"}
        if "MARK_PASS" in source:
            return {"ok": True, "rc": 0, "tail": "1 passed"}
        return {"ok": True, "rc": 0, "tail": "1 passed"}

    monkeypatch.setattr(ex, "run_pytest", fake_run_pytest)
    work = tmp_path / "work"
    work.mkdir()
    result = ex.validate_one(
        _rec(*mutations), ws, work, min_mutation_score=0.5,
        min_valid_mutants=1, coverage=False, eval_fanout=1)

    # Legacy mutation fields/score/verdict semantics stay identical.
    assert result["verdict"] == "enforced"
    assert result["mutation_score"] == 0.75
    assert result["valid_mutants"] == 4
    assert result["caught_mutants"] == 3
    assert [m["result"] for m in result["mutations"][0]["runs"]] == ["fail"]
    for mutant in result["mutations"]:
        assert {"description", "applied", "valid", "caught", "runs"} \
            <= set(mutant)
        assert mutant["applied"] is True
        run = mutant["runs"][0]
        assert run["test"] == "test_clamp_basic"
        assert len(run.get("tail") or "") <= eq.MUTANT_TAIL_CHARS

    outcomes = result["mutation_outcome_summary"]
    assert outcomes["measured"] is True
    assert outcomes["outcome_counts"]["timeout"] == 1
    assert outcomes["outcome_counts"]["infra_error"] == 1
    assert outcomes["outcome_counts"]["assertion_fail"] == 1
    assert outcomes["outcome_counts"]["pass"] == 1
    assert outcomes["mutation_score_legacy"] == 0.75
    assert outcomes["valid_clean"] == 2
    assert outcomes["caught_clean"] == 1
    assert outcomes["survivors_clean"] == 1
    assert outcomes["mutation_score_clean"] == 0.5
    assert result["mutation_score_clean"] == 0.5
    assert result["mutation_metrics"]["unique_killers"] == 1
    assert result["mutation_metrics"]["kill_count_by_test"] == {
        "test_clamp_basic": 1}
    assert result["mutation_metrics"]["mutations_attempted"] == 4
    assert result["mutation_metrics"]["outcome_summary"]["timeout_count"] == 1


def test_validate_one_coverage_body_branch_line_fallback_and_legacy_keys(
        tmp_path, monkeypatch):
    ws = _write_ws(tmp_path)

    def fake_run_pytest(scratch, test_file, timeout=30):
        return {"ok": True, "rc": 0, "tail": "1 passed"}

    monkeypatch.setattr(ex, "run_pytest", fake_run_pytest)
    for name, lines in (("import_only", [1]), ("body_call", [1, 2, 4])):
        def fake_coverage(scratch, test_file, timeout=20, _lines=lines):
            return {"ok": True,
                    "executed": {"synthpkg/ops.py": list(_lines)},
                    "tail": ""}

        monkeypatch.setattr(ex, "run_pytest_with_coverage", fake_coverage)
        work = tmp_path / f"work_{name}"
        work.mkdir()
        result = ex.validate_one(
            _rec(), ws, work, coverage=True, eval_fanout=1)
        cov = result["coverage"]
        assert cov["targets"] == ["synthpkg/ops.py"]
        assert "ratio" in cov and "target_reached" in cov
        assert cov["files"]["synthpkg/ops.py"]["ratio"] == cov["ratio"]
        assert cov["branch_mode"] == "line_fallback"
        assert cov["branch_approximate"] is True
        if name == "import_only":
            assert cov["target_reached"] is True
            assert cov["body_target_reached"] is False
            assert cov["body_ratio"] == 0.0
            assert cov["body_covered"] == 0
            assert cov["branch_ratio"] == 0.0
        else:
            assert cov["body_target_reached"] is True
            assert cov["body_ratio"] > 0.0
            assert cov["body_covered"] >= 1
            assert cov["branch_ratio"] == 0.5

    direct = ex.coverage_of(
        {"synthpkg/ops.py": [1, 2, 4]}, ws, [ws / "synthpkg" / "ops.py"])
    assert direct["ratio"] == 0.75
    assert direct["body_ratio"] == 0.667
    assert direct["branch_mode"] == "line_fallback"


def _synthetic_case() -> dict:
    return {
        "id": "synthetic_eval_quality_case",
        "title": "Synthetic scaling helper",
        "package": "synthpkg",
        "rel": "synthpkg/ops.py",
        "target": "synthpkg.ops:twice",
        "required_files": ["synthpkg/ops.py"],
        "spec": [
            "Create synthpkg/ops.py exposing function twice(x).",
            "twice(x) returns twice x for every int x.",
        ],
        "visible_tests": [{
            "rel": "tests/test_visible_twice.py",
            "code": ("from synthpkg.ops import twice\n\n\n"
                     "def test_twice_probe():\n"
                     "    assert twice(3) == 6\n"),
        }],
        "gold_files": {
            "synthpkg/__init__.py": "",
            "synthpkg/ops.py": "def twice(x):\n    return x * 2\n",
        },
        "gold_contract": {"exports": [{
            "module": "synthpkg.ops", "symbol": "twice", "kind": "function",
            "signature": "twice(x)", "parameters": {"x": "int input value"},
            "returns": "int twice x", "raises": [],
            "behavior": ["returns twice x for every int x"],
            "testability": "pure in-memory function",
        }], "testability": ["pure in-memory function; no I/O"]},
        "reference_invariants": [{
            "id": "I1", "statement": "twice(x) returns twice x for every int x",
            "target": "synthpkg.ops:twice", "contract_refs": ["twice"],
            "covers": ["twice"], "oracle": "relation",
        }],
        "gold_tests": [{
            "name": "test_twice_values", "kind": "property",
            "covers": ["I1:clause:1", "I1:hint:idempotence"],
            "code": ("from synthpkg.ops import twice\n\n"
                     "def test_twice_values():\n"
                     "    assert twice(3) == 6\n"
                     "    assert twice(-2) == -4\n"
                     "    assert twice(twice(1)) == 4\n"),
        }],
        "clauses": [{"id": "c1",
                     "all_of": [["twice"], ["int"], ["x"]]}],
        "gold_mutations": [
            {"description": "triple instead of double",
             "edits": [{"path": "synthpkg/ops.py", "find": "return x * 2",
                        "replace": "return x * 3"}]},
            {"description": "add one instead of doubling",
             "edits": [{"path": "synthpkg/ops.py", "find": "return x * 2",
                        "replace": "return x + 1"}]},
            {"description": "constant zero",
             "edits": [{"path": "synthpkg/ops.py", "find": "return x * 2",
                        "replace": "return 0"}]},
            {"description": "offset zero only",
             "edits": [{"path": "synthpkg/ops.py", "find": "return x * 2",
                        "replace": "return (x * 2) + (1 if x == 0 else 0)"}]},
        ],
    }


def _weak_tests() -> list[dict]:
    code = (
        "from synthpkg.ops import twice\n\n"
        "def test_weak():\n"
        "    assert isinstance(twice(2), int)\n"
        "    assert twice(2) is not None\n"
        "    assert twice(2) == 4\n"
        "    assert twice(0) == 0\n"
    )
    return [{"name": "test_weak", "kind": "property", "covers": ["I1:clause:1"],
             "code": code, "executed_lines": [1, 2, 3, 4, 5, 6, 7]}]


def _diverse_tests() -> list[dict]:
    zero = (
        "from synthpkg.ops import twice\n\n"
        "def test_zero_boundary():\n"
        "    assert twice(0) == 0\n"
    )
    general = (
        "from synthpkg.ops import twice\n\n"
        "def test_general_values():\n"
        "    assert twice(3) == 6\n"
        "    assert twice(-2) == -4\n"
    )
    return [
        {"name": "test_zero_boundary", "kind": "property",
         "covers": ["I1:clause:1"], "code": zero,
         "executed_lines": [1, 2, 3, 4]},
        {"name": "test_general_values", "kind": "property",
         "covers": ["I1:clause:1"], "code": general,
         "executed_lines": [1, 2, 3, 4, 5]},
    ]


def test_run_case_quality_tier_diff_legacy_pass_strict_unchanged(tmp_path):
    case = _synthetic_case()
    weak = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        generated_tests=_weak_tests(), run_root=tmp_path / "weak")
    diverse = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        generated_tests=_diverse_tests(), run_root=tmp_path / "diverse")

    for report in (weak, diverse):
        assert report["pass"] is True, report.get("failure_class")
        assert report["strict_pass"] is True
        execution = report["execution"]
        assert execution["mutation_score"] == 1.0
        assert execution["strict"] is True
        assert execution["verdict"] == "enforced"
        # Additive summaries survive even though mutation details are trimmed.
        assert "runs" not in execution["mutations"][0]
        assert execution["mutation_outcome_summary"]["defined"] == 4
        assert execution["mutation_metrics"]["mutations_attempted"] == 4
        assert execution["mutation_score_clean"] == 1.0
        assert execution["quality"]["quality_tier"] == \
            report["quality_scorecard"]["tier"]
        assert report["public_validation_quality"]["measured"] is False
        assert report["quality_scorecard"]["metrics"]["suite_checks"][
            "measured"] is False

    assert weak["quality_scorecard"]["tier"] == "Q0"
    assert diverse["quality_scorecard"]["tier"] == "Q1"
    weak_metrics = weak["execution"]["mutation_metrics"]
    diverse_metrics = diverse["execution"]["mutation_metrics"]
    assert weak_metrics["unique_killers"] == 1
    assert diverse_metrics["unique_killers"] == 2
    assert diverse_metrics["distinct_kill_vectors"] >= 2
    assert weak_metrics["single_test_kills_all"] is True
    assert diverse_metrics["single_test_kills_all"] is False
    assert weak["execution"]["quality"]["body_ratio"] > 0
    assert diverse["execution"]["quality"]["body_ratio"] > 0
    assert weak["execution"]["quality"]["branch_mode"] == "line_fallback"

    summary = dh.summarize_report([weak, diverse])
    assert summary["passed"] == 2
    assert summary["strict_passed"] == 2
    assert summary["mean_mutation_score"] == 1.0
    assert summary["quality_tier_counts"] == {
        "Q0": 1, "Q1": 1, "Q2": 0, "Q3": 0}
    assert summary["quality_scored_cases"] == 2
    assert summary["mean_mutation_score_clean"] == 1.0
    assert summary["mean_coverage_body_ratio"] > 0
    assert summary["mean_mutation_unique_killers"] == 1.5
    json.dumps(summary, sort_keys=True)


def test_blind_synthetic_run_case_persists_public_validation_quality(
        tmp_path, monkeypatch):
    for name in ("DESIGN_HELDOUT_TEST_AUDIT",
                 "DESIGN_HELDOUT_INVARIANT_FEATURES",
                 "DESIGN_HELDOUT_INVARIANT_RECOVERY"):
        monkeypatch.delenv(name, raising=False)
    case = _synthetic_case()
    case["gold_mutations"] = case["gold_mutations"][:1]
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case), evaluation_mode="blind",
        min_mutation_score=0.5, min_valid_mutants=1,
        run_root=tmp_path / "blind_quality")
    assert report["pass"] is True, report.get("failure_class")
    entry = report["generated_tests"]["per_invariant"][0]
    static = entry["public_validator"]["static_quality"]
    for key in ("case_coverage", "exercised_coverage", "negative_profile",
                "partition_profile", "assertion_profile", "obligations"):
        assert key in static
    assert report["public_validation_quality"]["available"] is True
    assert report["public_validation_quality"]["measured"] is True
    scorecard = report["quality_scorecard"]
    assert scorecard["metrics"]["public_validation"]["measured"] is True
    assert scorecard["metrics"]["suite_checks"]["measured"] is False
    assert report["execution"]["quality"]["public_validation_measured"] is True


def test_bench_metrics_row_adds_quality_fields_without_renaming_legacy(
        tmp_path):
    bench_path = ROOT / "buildchain" / "bench_full_suite_parallel.py"
    old_env = dict(os.environ)
    try:
        os.environ["BENCH_DIR"] = str(tmp_path / "bench_out")
        spec = importlib.util.spec_from_file_location(
            "bench_eval_quality_test", bench_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        report = {
            "id": "synthetic_case",
            "pass": True,
            "strict_pass": True,
            "early_abort": None,
            "failure_class": None,
            "generated_tests": {"test_audit": {}},
            "execution": {
                "verdict": "enforced",
                "baseline_ok": True,
                "mutation_score": 1.0,
                "mutation_score_clean": 0.8,
                "mutation_outcome_summary": {
                    "measured": True, "timeout_count": 1,
                    "infra_error_count": 0, "import_error_count": 1,
                    "collection_error_count": 0, "valid_clean": 4,
                    "caught_clean": 3, "survivors_clean": 1,
                    "mutation_score_clean": 0.8,
                },
                "mutation_metrics": {
                    "valid_mutant_ratio": 0.9,
                    "unique_killers": 2,
                    "distinct_kill_vectors": 3,
                    "behavioral_test_ratio": 1.0,
                    "max_kills_by_single_test": 2,
                    "single_test_kills_all": False,
                },
                "coverage": {
                    "ratio": 1.0, "target_reached": True,
                    "body_ratio": 0.75, "branch_ratio": 0.5,
                    "branch_mode": "line_fallback",
                },
            },
            "quality_scorecard": {
                "schema_version": 1, "tier": "Q2", "reasons": []},
            "public_validation_quality": {
                "measured": True, "weak_assertion_ratio": 0.1,
                "obligations": {"ratio": 1.0},
            },
        }
        row = mod._metrics(tmp_path, report, 1.25)
        # Legacy metrics stay present and unchanged.
        assert row["case"] == "synthetic_case"
        assert row["pass"] is True
        assert row["strict_pass"] is True
        assert row["verdict"] == "enforced"
        assert row["mutation_score"] == 1.0
        # Additive quality row metrics.
        assert row["quality_tier"] == "Q2"
        assert row["mutation_score_clean"] == 0.8
        assert row["mutation_valid_clean"] == 4
        assert row["mutation_caught_clean"] == 3
        assert row["mutation_timeout_count"] == 1
        assert row["mutation_unique_killers"] == 2
        assert row["mutation_distinct_kill_vectors"] == 3
        assert row["coverage_body_ratio"] == 0.75
        assert row["coverage_branch_ratio"] == 0.5
        assert row["coverage_branch_mode"] == "line_fallback"
        assert row["public_validation_weak_assertion_ratio"] == 0.1
        assert row["suite_checks_measured"] is False
        json.dumps(row, sort_keys=True)
    finally:
        os.environ.clear()
        os.environ.update(old_env)


def test_suite_checks_env_flag_default_off_and_scorecard_unmeasured(
        tmp_path, monkeypatch):
    monkeypatch.delenv("INVARIANT_SUITE_CHECKS", raising=False)
    assert eq.suite_checks_enabled() is False
    result = {}
    eq.maybe_attach_suite_checks(result, tmp_path, [], 1.0)
    assert result == {}
    monkeypatch.setenv("INVARIANT_SUITE_CHECKS", "1")
    assert eq.suite_checks_enabled() is True
    summary = eq.suite_quality_summary({
        "ok": True, "combined_ok": True, "reverse_order_ok": True,
        "repeat_ok": True, "order_dependent": False, "order_parseable": True,
        "repeat_unstable": False, "order_dependent_tests": [],
        "flaky_tests": [], "combined_failures": [], "reverse_failures": [],
        "repeat_failures": [], "file_count": 1,
        "files": ["tests/test_x.py"], "errors": [],
    })
    assert summary["measured"] is True and summary["ok"] is True
    assert "runs" not in summary and "commands" not in summary
    assert eq.unmeasured_suite_status()["measured"] is False


def test_validate_one_optional_suite_checks_wiring_env_gated(
        tmp_path, monkeypatch):
    from harness.invariant.support import suite_checks as sc

    ws = _write_ws(tmp_path)
    monkeypatch.setattr(ex, "run_pytest", lambda *a, **k: {
        "ok": True, "rc": 0, "tail": "1 passed"})
    monkeypatch.setenv("INVARIANT_SUITE_CHECKS", "1")
    calls: list[list[str]] = []

    def fake_suite(files, scratch, timeout=30):
        calls.append([str(p) for p in files])
        return {
            "ok": True, "combined_ok": True, "reverse_order_ok": True,
            "repeat_ok": True, "order_dependent": False,
            "order_parseable": True, "repeat_unstable": False,
            "order_dependent_tests": [], "flaky_tests": [],
            "combined_failures": [], "reverse_failures": [],
            "repeat_failures": [], "file_count": len(files),
            "files": ["tests/test_x.py"], "errors": [],
        }

    monkeypatch.setattr(sc, "check_suite_isolation", fake_suite)
    work = tmp_path / "work_suite"
    work.mkdir()
    result = ex.validate_one(
        _rec(), ws, work, coverage=False, eval_fanout=1)
    assert calls and len(calls[0]) == 1
    assert result["suite_checks"]["measured"] is True
    assert result["suite_checks"]["ok"] is True
    assert result["combined_suite_pass"] is True
    assert result["order_isolation"]["ok"] is True
    assert result["order_isolation"]["measured"] is True
    assert "runs" not in result["suite_checks"]
