"""CPU tests for the read-only case-fixture self-audit."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from harness.invariant.support import gold_fixture_audit as gfa

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
if str(BUILDCHAIN) not in sys.path:
    sys.path.insert(0, str(BUILDCHAIN))


def _clean_case() -> dict:
    return {
        "id": "synthetic_clean",
        "gold_files": {
            "samplepkg/__init__.py": "",
            "samplepkg/ops.py": (
                "def add(a, b):\n"
                "    return a + b\n"
            ),
        },
        "gold_tests": [{
            "name": "test_add",
            "kind": "positive",
            "code": (
                "from samplepkg.ops import add\n\n\n"
                "def test_add():\n"
                "    assert add(1, 2) == 3\n"
            ),
        }],
        "gold_mutations": [
            {
                "description": "subtract instead of add",
                "edits": [{
                    "path": "samplepkg/ops.py",
                    "find": "    return a + b",
                    "replace": "    return a - b",
                }],
            },
            {
                "description": "off-by-one addition",
                "edits": [{
                    "path": "samplepkg/ops.py",
                    "find": "    return a + b",
                    "replace": "    return a + b + 1",
                }],
            },
        ],
    }


def _rules(summary: dict) -> list[str]:
    return [str(e.get("rule")) for e in summary.get("fixture_errors") or []]


def test_clean_fixture_passes_with_fake_evaluator():
    case = _clean_case()
    before = copy.deepcopy(case)
    calls: list[dict] = []

    def fake_eval(case_obj, mutant, files):
        calls.append(dict(files))
        return True

    summary = gfa.audit_case_fixture(case, evaluate_fn=fake_eval)
    assert summary["ok"] is True, summary
    assert summary["fail_closed"] is False
    assert summary["defined"] == 2
    assert summary["applied"] == 2
    assert summary["syntax_ok"] == 2
    assert summary["valid"] == 2
    assert summary["caught_by_gold"] == 2
    assert summary["fixture_errors"] == []
    assert summary["fixture_errors_total"] == 0
    assert len(calls) == 2
    assert all(c["samplepkg/ops.py"] != before["gold_files"]["samplepkg/ops.py"]
               for c in calls)
    assert case == before


def test_literal_backslash_n_find_is_not_applied():
    case = _clean_case()
    case["gold_mutations"] = [{
        "description": "literal escape in find",
        "edits": [{
            "path": "samplepkg/ops.py",
            "find": "    return a + b\\n    # tail",
            "replace": "    return a - b",
        }],
    }]
    summary = gfa.audit_case_fixture(case, evaluate_fn=lambda *a: True)
    assert summary["ok"] is False
    assert summary["applied"] == 0
    assert summary["valid"] == 0
    assert "edit_not_found" in _rules(summary)


def test_literal_backslash_n_replace_is_syntax_error():
    case = _clean_case()
    case["gold_mutations"] = [{
        "description": "literal escape in replacement",
        "edits": [{
            "path": "samplepkg/ops.py",
            "find": "    return a + b",
            "replace": "    result = a + b\\n    return result",
        }],
    }]
    calls: list[int] = []

    def fake_eval(*args):
        calls.append(1)
        return True

    summary = gfa.audit_case_fixture(case, evaluate_fn=fake_eval)
    assert summary["ok"] is False
    assert summary["applied"] == 1
    assert summary["syntax_ok"] == 0
    assert summary["valid"] == 0
    assert summary["caught_by_gold"] == 0
    assert "mutant_syntax_error" in _rules(summary)
    assert calls == []


def test_syntax_breaking_replacement_and_invalid_mutation_detected():
    case = _clean_case()
    case["gold_mutations"] = [
        {
            "description": "broken expression",
            "edits": [{
                "path": "samplepkg/ops.py",
                "find": "    return a + b",
                "replace": "    return (a +",
            }],
        },
        {"description": "no edits", "edits": []},
    ]
    summary = gfa.audit_case_fixture(case, evaluate_fn=lambda *a: True)
    assert summary["defined"] == 2
    assert summary["applied"] == 1
    assert summary["syntax_ok"] == 0
    assert summary["ok"] is False
    rules = _rules(summary)
    assert "mutant_syntax_error" in rules
    assert "invalid_mutation" in rules


def test_uncaught_mutant_reported_as_gold_test_miss():
    case = _clean_case()
    summary = gfa.audit_case_fixture(
        case, evaluate_fn=lambda case_obj, mutant, files: False)
    assert summary["ok"] is False
    assert summary["valid"] == 2
    assert summary["caught_by_gold"] == 0
    assert summary["gold_test_misses"] == 2
    assert _rules(summary).count("gold_test_miss") == 2


def test_equivalent_annotation_is_allowed_only_when_explicit():
    case = _clean_case()
    case["gold_mutations"] = [{
        "description": "documented equivalent refactor",
        "equivalent": True,
        "edits": [{
            "path": "samplepkg/ops.py",
            "find": "    return a + b",
            "replace": "    return b + a",
        }],
    }]
    summary = gfa.audit_case_fixture(
        case, evaluate_fn=lambda *a: {"outcome": "pass"})
    assert summary["ok"] is True, summary
    assert summary["valid"] == 1
    assert summary["caught_by_gold"] == 0
    assert summary["equivalent_annotated"] == 1
    assert summary["fixture_errors"] == []

    # Same surviving mutant without the explicit annotation fails closed.
    case["gold_mutations"][0].pop("equivalent")
    unannotated = gfa.audit_case_fixture(
        case, evaluate_fn=lambda *a: {"outcome": "pass"})
    assert unannotated["ok"] is False
    assert "gold_test_miss" in _rules(unannotated)


def test_invalid_outcomes_never_count_as_caught():
    case = _clean_case()
    for outcome, rule in (("timeout", "mutant_timeout"),
                          ("import_error", "mutant_import_error"),
                          ("collection_error", "mutant_collection_error"),
                          ("infra_error", "mutant_infra_error")):
        summary = gfa.audit_case_fixture(
            case,
            evaluate_fn=lambda case_obj, mutant, files, o=outcome: {
                "outcome": o, "caught": True, "valid": True})
        assert summary["ok"] is False
        assert summary["valid"] == 0, outcome
        assert summary["caught_by_gold"] == 0, outcome
        assert rule in _rules(summary), (outcome, _rules(summary))


def test_apply_fn_injection_failure_is_fail_closed():
    case = _clean_case()
    summary = gfa.audit_case_fixture(
        case, apply_fn=lambda files, edits: None,
        evaluate_fn=lambda *a: True)
    assert summary["ok"] is False
    assert summary["applied"] == 0
    assert "mutation_apply_failed" in _rules(summary)


def test_deterministic_caps_are_reported():
    case = _clean_case()
    case["gold_mutations"] = [
        {
            "description": f"mutant {i}",
            "edits": [{
                "path": "samplepkg/ops.py",
                "find": "    return a + b",
                "replace": f"    return a + b + {i + 1}",
            }],
        }
        for i in range(5)
    ]
    first = gfa.audit_case_fixture(
        case, evaluate_fn=lambda *a: False, max_mutants=2)
    second = gfa.audit_case_fixture(
        case, evaluate_fn=lambda *a: False, max_mutants=2)
    assert first == second
    assert first["defined"] == 5
    assert first["audited"] == 2
    assert first["truncated"] is True
    assert first["ok"] is False
    assert first["fail_closed"] is True
    assert len(first["mutants"]) == 2
    assert "audit_truncated" in _rules(first)

    cases = [case]
    problems = gfa.fixture_audit_problems(
        cases, evaluate_fn=lambda *a: False, max_mutants=2)
    assert [p["rule"] for p in problems].count("audit_truncated") == 1

    capped = gfa.audit_case_fixture(
        case, evaluate_fn=lambda *a: False, max_mutants=None, max_errors=1)
    assert len(capped["fixture_errors"]) == 1
    assert capped["fixture_errors_total"] == 5
    assert capped["errors_truncated"] is True
    assert capped["ok"] is False
    capped_problems = gfa.fixture_audit_problems(capped)
    assert any(p["rule"] == "errors_truncated" for p in capped_problems)


def test_audit_all_returns_structured_per_case_summary():
    good = _clean_case()
    missing = {
        "id": "synthetic_missing",
        "gold_files": {},
        "gold_mutations": [{
            "description": "targets missing file",
            "edits": [{
                "path": "samplepkg/ops.py",
                "find": "return a + b",
                "replace": "return a - b",
            }],
        }],
    }
    cases = [good, missing]
    snapshot = copy.deepcopy(cases)
    summary = gfa.audit_all_case_fixtures(
        cases, evaluate_fn=lambda *a: True)
    assert cases == snapshot
    assert summary["ok"] is False
    assert summary["fail_closed"] is True
    assert len(summary["cases"]) == 2
    per_case = summary["cases"][0]
    for key in ("id", "defined", "applied", "syntax_ok", "valid",
                "caught_by_gold", "fixture_errors", "fail_closed"):
        assert key in per_case
    assert summary["defined"] == 3
    assert summary["applied"] == 2
    assert summary["valid"] == 2
    assert summary["caught_by_gold"] == 2
    rules = summary["rules"]
    assert rules.get("missing_gold_files") == 1
    assert rules.get("edit_missing_file") == 1
    problems = gfa.fixture_audit_problems(summary)
    assert any(p["rule"] == "missing_gold_files"
               and p["case"] == "synthetic_missing" for p in problems)


def test_default_evaluator_uses_temp_workspace(tmp_path):
    case = {
        "id": "synthetic_default_eval",
        "gold_files": {
            "samplepkg/__init__.py": "",
            "samplepkg/text.py": (
                "def trim(value):\n"
                "    return value.strip()\n"
            ),
        },
        "gold_tests": [{
            "name": "test_trim",
            "kind": "positive",
            "code": (
                "from samplepkg.text import trim\n\n\n"
                "def test_trim():\n"
                "    assert trim(' a ') == 'a'\n"
            ),
        }],
        "gold_mutations": [{
            "description": "do not strip",
            "edits": [{
                "path": "samplepkg/text.py",
                "find": "    return value.strip()",
                "replace": "    return value",
            }],
        }],
    }
    summary = gfa.audit_case_fixture(
        case, timeout=20.0, work_root=tmp_path)
    assert summary["baseline_ok"] is True, summary
    assert summary["ok"] is True, summary
    assert summary["valid"] == 1
    assert summary["caught_by_gold"] == 1
    assert summary["fixture_errors"] == []
    assert list(tmp_path.iterdir()) == []


def test_real_case_static_smoke_reports_counts_without_asserting_pass():
    import design_heldout_cases as cases_mod

    cases = cases_mod.discover_cases()
    assert cases
    summary = gfa.audit_all_case_fixtures(
        cases, evaluate=False, max_mutants=None)
    assert len(summary["cases"]) == len(cases)
    assert summary["defined"] == sum(
        len(c.get("gold_mutations") or []) for c in cases)
    assert summary["audited"] == summary["defined"]
    assert summary["truncated"] is False
    # Existing fixtures may currently fail the audit; only shape/counts are
    # asserted here so fixture repairs do not require editing this test.
    assert isinstance(summary["ok"], bool)
    assert isinstance(summary["fail_closed"], bool)
    for per_case in summary["cases"]:
        assert isinstance(per_case["defined"], int)
        assert isinstance(per_case["fixture_errors"], list)
