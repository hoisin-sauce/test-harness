"""CPU tests for optional public contract formula/example rule checking."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "tools"), str(ROOT), str(ROOT / "buildchain")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_contract as dc  # noqa: E402
from harness.invariant.support import public_rules as pr  # noqa: E402

CONTRACT = {
    "exports": [{
        "module": "tpkg.mod", "symbol": "fn", "kind": "function",
        "signature": "fn(x, *, scale=1)", "returns": "int",
        "parameters": {"x": "amount", "scale": "multiplier"},
        "raises": [], "behavior": ["returns x * scale"],
        "rules": {"formula": "x * scale"},
        "examples": [{"args": [3], "kwargs": {"scale": 2}, "expected": 6}],
        "contract_refs": [],
    }],
    "testability": ["pure in-memory"],
}
INVS = [{"id": "I1", "statement": "fn returns x times scale",
         "target": "tpkg.mod:fn", "covers": ["fn"]}]


def _check(code: str) -> dict:
    return pr.public_contract_rule_problems(
        [{"name": "test_x", "code": code}], CONTRACT)


def test_normalize_contract_preserves_optional_public_rules():
    norm = dc.normalize_contract(CONTRACT)
    entry = norm["exports"][0]
    assert entry["rules"] == {"formula": "x * scale"}
    assert entry["examples"][0]["expected"] == 6


def test_formula_and_examples_accept_correct_literals_and_parametrize():
    code = (
        "import pytest\nfrom tpkg.mod import fn\n"
        "def test_direct():\n    assert fn(3, scale=2) == 6\n"
        "@pytest.mark.parametrize('x, expected', [(2, 4), (5, 10)])\n"
        "def test_param(x, expected):\n    assert fn(x, scale=2) == expected\n"
    )
    res = _check(code)
    assert res["ok"] is True, res


def test_formula_catches_wrong_expected_literal_and_param_row():
    bad_direct = (
        "from tpkg.mod import fn\n"
        "def test_direct():\n    assert fn(3, scale=2) == 7\n"
    )
    res = _check(bad_direct)
    assert res["ok"] is False
    assert any(x["rule"] in ("contract_formula_mismatch",
                             "contract_example_mismatch")
               for x in res["blocking"])
    import copy
    no_examples = copy.deepcopy(CONTRACT)
    no_examples["exports"][0].pop("examples", None)
    res_formula = pr.public_contract_rule_problems(
        [{"name": "test_direct", "code": bad_direct}], no_examples)
    assert any(x["rule"] == "contract_formula_mismatch"
               for x in res_formula["blocking"])
    bad_param = (
        "import pytest\nfrom tpkg.mod import fn\n"
        "@pytest.mark.parametrize('x, expected', [(2, 4), (5, 11)])\n"
        "def test_param(x, expected):\n"
        "    result = fn(x, scale=2)\n"
        "    assert result == expected\n"
    )
    res2 = _check(bad_param)
    assert res2["ok"] is False


def test_formula_takes_precedence_over_conflicting_contract_example():
    import copy
    conflicting = copy.deepcopy(CONTRACT)
    conflicting["exports"][0]["examples"] = [{
        "args": [3], "kwargs": {"scale": 2}, "expected": 7}]
    res = pr.public_contract_rule_problems(
        [{"name": "test_ok", "code": (
            "from tpkg.mod import fn\ndef test_ok():\n"
            "    assert fn(3, scale=2) == 6\n")}], conflicting)
    assert res["ok"] is True, res  # formula 6 wins over stale example 7
    res_bad = pr.public_contract_rule_problems(
        [{"name": "test_bad", "code": (
            "from tpkg.mod import fn\ndef test_bad():\n"
            "    assert fn(3, scale=2) == 7\n")}], conflicting)
    assert any(x["rule"] == "contract_formula_mismatch"
               for x in res_bad["blocking"])


def test_guarded_parametrize_expectations_only_check_active_branch():
    contract = {"exports": [{
        "module": "unitpkg.radix", "symbol": "to_base",
        "kind": "function", "signature": "to_base(n, base)",
        "parameters": {"n": "int >= 0", "base": "int 2..36"},
        "returns": "str", "raises": [], "behavior": [],
        "contract_refs": [],
        "examples": [
            {"args": [0, 2], "kwargs": {}, "expected": "0"},
            {"args": [10, 2], "kwargs": {}, "expected": "1010"},
            {"args": [255, 16], "kwargs": {}, "expected": "FF"},
        ],
    }]}
    code = (
        "import pytest\nfrom unitpkg.radix import to_base\n"
        "@pytest.mark.parametrize('n, base, expected', [\n"
        "    (0, 2, '0'), (10, 2, '1010'), (255, 16, 'FF'),\n"
        "    (35, 36, 'Z'), (0, 36, '0'),\n"
        "])\n"
        "def test_to_base(n, base, expected):\n"
        "    result = to_base(n, base)\n"
        "    if n == 0:\n"
        "        assert result == '0'\n"
        "    if (n, base) in [(0, 2), (10, 2), (255, 16)]:\n"
        "        assert result == expected\n"
    )
    res = pr.public_contract_rule_problems(
        [{"name": "test_to_base", "code": code}], contract)
    assert res["ok"] is True, res
    bad = code.replace("(10, 2, '1010')", "(10, 2, '1011')")
    res_bad = pr.public_contract_rule_problems(
        [{"name": "test_to_base", "code": bad}], contract)
    assert res_bad["ok"] is False
    assert any(x["rule"] == "contract_example_mismatch"
               for x in res_bad["blocking"])


def test_formula_distinguishes_bool_from_int_expected():
    contract = {
        "exports": [{
            "module": "tpkg.mod", "symbol": "fn", "kind": "function",
            "signature": "fn(x)", "parameters": {"x": "x"}, "returns": "int",
            "raises": [], "behavior": [], "contract_refs": [],
            "rules": {"formula": "x"},
        }]}
    code = "from tpkg.mod import fn\ndef test_x():\n    assert fn(1) is True\n"
    # `is` is not a formula equality comparison; direct == should still flag
    # bool/int conflation.
    code2 = "from tpkg.mod import fn\ndef test_x():\n    assert fn(1) == True\n"
    res = pr.public_contract_rule_problems(
        [{"name": "test_x", "code": code2}], contract)
    assert any(x["rule"] == "contract_formula_mismatch"
               for x in res["blocking"])


def test_example_mismatch_and_unsafe_formula_are_safe():
    bad_example_contract = {
        "exports": [{
            "module": "tpkg.mod", "symbol": "fn", "kind": "function",
            "signature": "fn(x)", "parameters": {"x": "x"}, "returns": "int",
            "raises": [], "behavior": [], "contract_refs": [],
            "examples": [{"args": [3], "kwargs": {}, "expected": 6}],
        }]
    }
    res = pr.public_contract_rule_problems(
        [{"name": "test_x", "code": (
            "from tpkg.mod import fn\ndef test_x():\n"
            "    assert fn(3) == 7\n")}], bad_example_contract)
    assert any(x["rule"] == "contract_example_mismatch"
               for x in res["blocking"])
    unsafe_contract = {
        "exports": [{
            "module": "tpkg.mod", "symbol": "fn", "kind": "function",
            "signature": "fn(x)", "parameters": {"x": "x"}, "returns": "int",
            "raises": [], "behavior": [], "contract_refs": [],
            "rules": {"formula": "__import__('os').system('x')"},
        }]
    }
    res2 = pr.public_contract_rule_problems(
        [{"name": "test_x", "code": (
            "from tpkg.mod import fn\ndef test_x():\n"
            "    assert fn(3) == 6\n")}], unsafe_contract)
    assert res2["ok"] is True  # unsafe formula is ignored, not executed
