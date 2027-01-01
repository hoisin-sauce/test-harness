"""CPU integration tests for deterministic public preflight wiring."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.design import audit_guard_helpers as agh  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402
from harness.invariant.support import public_validator as pv  # noqa: E402
from harness.invariant.support import test_preflight as tp  # noqa: E402


def _contract(desc: str = "input", *, signature: str = "f(x)",
              parameters: dict | None = None, raises: list | None = None,
              symbol: str = "f", module: str = "pkg.mod") -> dict:
    return {"exports": [{
        "module": module, "symbol": symbol, "kind": "function",
        "signature": signature,
        "parameters": parameters if parameters is not None else {"x": desc},
        "returns": "list",
        "raises": [] if raises is None else raises,
        "behavior": [], "contract_refs": [],
    }]}


def _tests(code: str, name: str = "test_case") -> list[dict]:
    return [{"name": name, "code": code}]


def _rules(items: object) -> set[str]:
    return {str(item.get("rule")) for item in items or []
            if isinstance(item, dict)}


def _helper_contradiction_code() -> str:
    return (
        "import pytest\n"
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return [1, 2]\n"
        "@pytest.mark.parametrize('value, expected', [([2, 1], [2, 1])])\n"
        "def test_case(value, expected):\n"
        "    assert f(value) == expected\n"
        "    assert f(value) == helper(value)\n"
    )


def test_direct_call_helper_literal_contradiction_blocks_public_validator():
    contract = _contract("input", signature="f(value)",
                         parameters={"value": "input"})
    tests = _tests(_helper_contradiction_code())
    res = pv.validate_public_tests(tests, contract=contract, invariants=[])
    assert res["ok"] is False
    pre = res["preflight"]
    assert pre["ok"] is False
    assert "contradictory_result_assertions" in _rules(pre["blocking"])
    assert "contradictory_result_assertions" in _rules(res["blocking"])
    assert pre["rules"] == sorted(pre["rules"])
    assert "contradictory_result_assertions" in pre["rules"]
    # Deterministic, JSON-safe additive diagnostics.
    again = pv.validate_public_tests(tests, contract=contract, invariants=[])
    assert json.dumps(pre, sort_keys=True) == json.dumps(
        again["preflight"], sort_keys=True)
    for key in ("processed_tests", "deterministic_semantics",
                "public_contract_checks", "pytest_static"):
        assert key in res

    disabled = pv.validate_public_tests(
        tests, contract=contract, invariants=[],
        features={"preflight_oracle": False})
    assert disabled["preflight"]["blocking"] == []
    assert disabled["preflight"]["ok"] is True
    assert "contradictory_result_assertions" not in _rules(
        disabled["preflight"]["blocking"])


def test_valid_and_invented_string_raises_rows_block_through_preflight():
    bounded = _contract(
        "str of ASCII digits 0-9 with length at most 4", raises=["ValueError"])
    valid_code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('x', ['123'])\n"
        "def test_case(x):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(x)\n"
    )
    res = pv.validate_public_tests(
        _tests(valid_code), contract=bounded, invariants=[])
    assert res["ok"] is False
    assert "ungrounded_exception_row" in _rules(res["preflight"]["blocking"])
    assert "ungrounded_exception_row" in _rules(res["blocking"])

    unbounded = _contract(
        "non-empty string of ASCII digits 0-9",
        raises=["ValueError: non-str, empty, or non-ASCII digits"])
    invented_code = valid_code.replace("['123']", "['1234567890']")
    invented = pv.validate_public_tests(
        _tests(invented_code), contract=unbounded, invariants=[])
    assert invented["ok"] is False
    assert "invented_invalid_input_bound" in _rules(
        invented["preflight"]["blocking"])
    assert "invented_invalid_input_bound" in _rules(invented["blocking"])

    disabled = pv.validate_public_tests(
        _tests(valid_code), contract=bounded, invariants=[],
        features={"validation_grounding": False})
    assert "ungrounded_exception_row" not in _rules(
        disabled["preflight"]["blocking"])
    assert disabled["preflight"]["ok"] is True


def test_or_true_blocks_once_and_is_not_duplicated_by_preflight():
    code = "def test_case():\n    x = get()\n    assert x or True\n"
    res = pv.validate_public_tests(_tests(code), contract=None, invariants=[])
    assert res["ok"] is False
    tautologies = [
        item for item in res["blocking"]
        if isinstance(item, dict)
        and item.get("rule") == "tautological_assertion"]
    assert len(tautologies) == 1
    assert "tautological_assertion" in _rules(
        res["deterministic_semantics"]["blocking"])
    assert "tautological_assertion" not in _rules(
        res["preflight"]["blocking"])
    assert "tautological_assertion" not in _rules(
        res["preflight"]["warnings"])


def test_safe_param_label_rows_normalize_without_preflight_failure():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('items', "
        "[([1, 2], 'first_pair'), ([3], 'second_pair')], "
        "ids=['first_pair', 'second_pair'])\n"
        "def test_case(items):\n"
        "    assert items\n"
    )
    contract = _contract("list of ints", signature="f(items)",
                         parameters={"items": "list of ints"})
    res = pv.validate_public_tests(
        _tests(code), contract=contract, invariants=[])
    assert res["changed"] == ["test_case"]
    assert res["ok"] is True, res["blocking"]
    assert res["preflight"]["ok"] is True
    assert "parametrize_row_label_tuple" not in _rules(
        res["preflight"]["blocking"])
    processed = res["processed_tests"][0]["code"]
    assert "([1, 2], 'first_pair')" not in processed


def _candidate(original: str, patched: str, name: str = "test_case") -> dict:
    return {
        "name": name,
        "original_code": original,
        "code": patched,
        "weakening": ta._weakening_deltas(original, patched),
        "semantic_changes": ta._semantic_changes(original, patched),
    }


def test_raw_guard_precheck_rejects_new_schema_errors_after_preprocessing():
    contract = {"exports": []}
    valid = (
        "import pytest\n"
        "@pytest.mark.parametrize('a', [1, 2])\n"
        "def test_case(a):\n"
        "    assert a > 0\n"
    )
    ids_mismatch = (
        "import pytest\n"
        "@pytest.mark.parametrize('a', [1, 2], ids=['only'])\n"
        "def test_case(a):\n"
        "    assert a > 0\n"
    )
    reasons = ta._precheck_candidate(
        _candidate(valid, ids_mismatch), [], contract=contract,
        invariants=[])
    assert any("public validation blocker" in r
               and "parametrize_ids_mismatch" in r for r in reasons), reasons

    # The raw (value, label) shape is repair-hidden by preprocessing, so the
    # guard must reject it from the raw schema diff.
    original_items = (
        "import pytest\n"
        "@pytest.mark.parametrize('items', [[1, 2], [3]])\n"
        "def test_case(items):\n"
        "    assert items\n"
    )
    label_rows = (
        "import pytest\n"
        "@pytest.mark.parametrize('items', "
        "[([1, 2], 'first'), ([3], 'second')], "
        "ids=['first', 'second'])\n"
        "def test_case(items):\n"
        "    assert items\n"
    )
    reasons_label = ta._precheck_candidate(
        _candidate(original_items, label_rows), [], contract=contract,
        invariants=[])
    assert any("public validation blocker" in r
               and "parametrize_row_label_tuple" in r
               for r in reasons_label), reasons_label
    blockers = ta._validation_blocker_set(label_rows, contract, [])
    assert any(rule == "parametrize_row_label_tuple"
               for rule, _message in blockers), blockers

    # An identical raw schema problem already present in the original code
    # must not become a new false rejection.
    baseline_bad = (
        "import pytest\n"
        "@pytest.mark.parametrize('a', [1, 2], ids=['only'])\n"
        "def test_case(a):\n"
        "    assert a > 0\n"
    )
    changed_body = baseline_bad.replace("assert a > 0", "assert a >= 0")
    baseline_reasons = ta._precheck_candidate(
        _candidate(baseline_bad, changed_body), [], contract=contract,
        invariants=[])
    assert not any("public validation blocker" in r
                   for r in baseline_reasons), baseline_reasons
    diff = agh.validation_blocker_diff(
        _candidate(valid, valid), contract, [], {},
        ta._validation_blocker_set)
    assert diff == []


def test_legacy_tests_without_contract_or_invariants_still_pass_and_disable():
    code = "def test_legacy():\n    assert add(1, 2) == 3\n"
    legacy = pv.validate_public_tests(_tests(code))
    assert legacy["ok"] is True, legacy["blocking"]
    assert "preflight" in legacy
    assert legacy["preflight"]["ok"] is True
    assert legacy["preflight"]["blocking"] == []

    contract = _contract("input", signature="f(value)",
                         parameters={"value": "input"})
    tests = _tests(_helper_contradiction_code())
    disabled = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={"preflight": False})
    assert disabled["preflight"]["ok"] is True
    assert disabled["preflight"]["blocking"] == []
    assert disabled["preflight"]["warnings"] == []
    assert disabled["preflight"]["rules"] == []


def test_preflight_orchestrator_shape_history_and_recovery_adapter():
    contract = _contract("input", signature="f(value)",
                         parameters={"value": "input"})
    tests = _tests(_helper_contradiction_code())
    first = tp.preflight_tests(tests, contract=contract, invariants=[])
    second = tp.preflight_tests(tests, contract=contract, invariants=[])
    assert first["ok"] is False
    assert set(("ok", "blocking", "warnings", "findings", "stats", "rules",
                "evidence")) <= set(first)
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True)
    assert first["rules"] == sorted(first["rules"])
    assert first["blocking"] == second["blocking"]
    diag_keys = [
        (item.get("test", ""), item.get("function", ""),
         item.get("line", 0), item.get("row_index", 0),
         item.get("rule", ""), item.get("message", ""))
        for item in first["blocking"]]
    assert diag_keys == sorted(diag_keys)
    hints = tp.preflight_recovery_diagnostics(first)
    assert hints and hints[0]["recovery_hint"]
    disabled = tp.preflight_tests(
        tests, contract=contract, invariants=[],
        features={"preflight": False})
    assert disabled["ok"] is True
    assert disabled["blocking"] == [] and disabled["warnings"] == []
    assert disabled["rules"] == []
    # Assertion lint belongs to deterministic_semantics, not preflight.
    lint_only = tp.preflight_tests(
        _tests("def test_case():\n    x = get()\n    assert x or True\n"),
        contract={}, invariants=[])
    assert "tautological_assertion" not in _rules(lint_only["blocking"])
