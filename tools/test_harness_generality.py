"""Neutral synthetic tests for harness generality and structured parsing."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.invariant.support import case_coverage as ccov  # noqa: E402
from harness.invariant.support import case_obligations as co  # noqa: E402
from harness.invariant.support import constraint_model as cm  # noqa: E402
from harness.invariant.support import deterministic_semantics as ds  # noqa: E402
from harness.invariant.support import test_preprocess as tp  # noqa: E402
from harness.invariant.support import pytest_static as ps  # noqa: E402


def test_constraint_model_generic_parsing_variants():
    assert cm.primary_type("integer count; must be >= 2") == "int"
    assert cm.primary_type("string value") == "str"
    bounds = cm.numeric_bounds("int between 2 and 9, otherwise invalid")
    assert (">=", 2.0) in bounds and ("<=", 9.0) in bounds
    assert cm.numeric_bounds("int at least 3") == [(">=", 3.0)]
    assert cm.numeric_bounds("int at most 7") == [("<=", 7.0)]
    assert cm.length_constraints("exactly thirteen characters") == {
        "exact": 13}
    assert cm.length_constraints("at most 8 chars") == {"max": 8}
    flags = cm.charset_flags("non-empty str using ASCII digits 0-9 only; "
                             "otherwise ValueError")
    assert flags["nonempty_required"]
    assert flags["ascii_digits_rule"]
    schema = cm.container_schema(
        "list of two-field (left, right) records with left <= right")
    assert schema["pair"] and schema["pair_relation"] == ("left", "right",
                                                         "<=")
    assert not cm.is_callable_description("function name or URL string")


def test_try_except_and_local_scalar_negative_context_are_detected():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "parse", "kind": "function",
        "signature": "parse(text)", "parameters": {
            "text": "str; non-empty; ASCII digits 0-9 only; "
                    "otherwise raises ValueError"},
        "returns": "int", "raises": ["ValueError: invalid text"],
        "behavior": [], "contract_refs": [],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:parse",
           "statement": "parse(text) rejects invalid text with ValueError"}
    code = (
        "from pkg.mod import parse\n"
        "def test_invalid():\n"
        "    bad = ''\n"
        "    try:\n"
        "        parse(bad)\n"
        "        raise AssertionError('expected ValueError')\n"
        "    except ValueError:\n"
        "        pass\n"
        "    for value in [123, True, -1, 'abc']:\n"
        "        try:\n"
        "            parse(value)\n"
        "            assert False\n"
        "        except ValueError:\n"
        "            pass\n"
        "    assert parse('123') == 123\n"
    )
    res = ccov.case_coverage_problems(
        [{"name": "test_invalid", "code": code}], contract, invariant=inv)
    # The local scalar and try/except negative cases satisfy the obligation.
    assert not any("non-empty" in x["message"] for x in res["blocking"]), res
    assert not any("wrong-type" in x["message"] for x in res["blocking"]), res


def test_parametrized_branch_guards_filter_positive_and_raises_calls():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "Thing", "kind": "class",
        "signature": "Thing(limit)",
        "parameters": {"limit": "int (not bool) >= 1"},
        "returns": "Thing", "raises": ["ValueError: invalid limit"],
        "behavior": [], "contract_refs": [],
    }]}
    code = (
        "import pytest\n"
        "from pkg.mod import Thing\n"
        "@pytest.mark.parametrize('limit,should_raise', "
        "[(True, True), (0, True), ('x', True), (1, False), (5, False)])\n"
        "def test_thing(limit, should_raise):\n"
        "    if should_raise:\n"
        "        with pytest.raises(ValueError):\n"
        "            Thing(limit)\n"
        "    else:\n"
        "        assert isinstance(Thing(limit), Thing)\n"
    )
    res = ds.deterministic_semantic_problems(
        [{"name": "test_thing", "code": code}], contract)
    assert res["ok"] is True, res


def test_class_based_tests_are_scanned_by_coverage_and_semantics():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int (not bool) >= 0"},
        "returns": "int", "raises": ["ValueError: invalid x"],
        "behavior": [], "contract_refs": [],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": "f(x) requires int >= 0 and raises ValueError "
                        "otherwise"}
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "class TestF:\n"
        "    @pytest.mark.parametrize('x', [True, 'bad', -1])\n"
        "    def test_invalid(self, x):\n"
        "        with pytest.raises(ValueError):\n"
        "            f(x)\n"
        "    def test_valid(self):\n"
        "        assert f(0) == 0\n"
    )
    tests = [{"name": "TestF", "code": code}]
    cov = ccov.case_coverage_problems(tests, contract, invariant=inv)
    assert cov["ok"] is True, cov
    det = ds.deterministic_semantic_problems(tests, contract, invariants=[inv])
    assert det["ok"] is True, det


def test_keyword_parametrize_and_local_alias_rows_resolve():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int >= 0"},
        "returns": "int", "raises": ["ValueError: invalid x"],
        "behavior": [], "contract_refs": [],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": "f(x) rejects negative values with ValueError"}
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "CASES = [True, -1]\n"
        "@pytest.mark.parametrize(argnames='x', argvalues=CASES)\n"
        "def test_bad(x):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(x)\n"
        "def test_ok():\n"
        "    assert f(0) == 0\n"
    )
    cov = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": code}], contract, invariant=inv)
    assert not any("wrong-type" in x["message"] for x in cov["blocking"]), cov
    assert not any("boundary" in x["message"] for x in cov["blocking"]), cov


def test_split_and_pytest_static_handle_class_test_methods():
    code = (
        "import pytest\n"
        "class TestThing:\n"
        "    @pytest.fixture\n"
        "    def helper(self):\n"
        "        return 1\n"
        "    @pytest.mark.parametrize('x', [1, 2], ids=['a', 'b'])\n"
        "    def test_a(self, x, helper):\n"
        "        assert x > 0 and helper == 1\n"
        "    def test_b(self):\n"
        "        assert True\n"
    )
    res = ps.pytest_static_problems(
        [{"name": "TestThing", "code": code}])
    # No unknown fixture for the class-local fixture or parametrize argument.
    assert not any(x["rule"] == "unknown_test_fixture"
                   for x in res["blocking"]), res
    split = tp.split_multifunction_tests(
        [{"name": "TestThing", "kind": "positive", "code": code,
          "covers": ["I1:clause:1"]}])
    assert [t["name"] for t in split["tests"]] == ["test_a", "test_b"]
    for entry in split["tests"]:
        assert entry["code"].count("class TestThing:") == 1
        assert entry["name"] in entry["code"]


def test_split_multifunction_order_and_metadata():
    code = ("import pytest\nfrom pkg.mod import f\n"
            "def test_a():\n    assert f(1) == 1\n"
            "def test_b():\n    assert f(2) == 2\n")
    out = tp.split_multifunction_tests([{
        "name": "test_a", "kind": "property", "code": code,
        "covers": ["I1:clause:1"], "intent": "I1:clause:1"}])
    assert [t["name"] for t in out["tests"]] == ["test_a", "test_b"]
    assert all(t["covers"] == ["I1:clause:1"] for t in out["tests"])

def test_generic_rules_do_not_reintroduce_domain_specific_obligations():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(text, edges)",
        "parameters": {
            "text": "str",
            "edges": "list of two-element pairs of str values with indegree notes",
        },
        "returns": "int",
        "raises": ["ValueError: invalid input"],
        "behavior": [
            "returns False when empty or full",
            "uses status_code >= 400 classes",
            "requires ASCII letters and digits; every other character is a separator",
            "preserves characters in first-seen order with exact reconstruction",
        ],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": ("f rejects invalid input with ValueError; returns "
                         "False when empty or full; preserves order"),
           "covers": ["f"]}
    obs = co.derive_case_obligations(contract, inv)
    fams = {fam.get("family") for ob in obs
            for fam in (ob.get("families") or [])}
    for forbidden in (
            "shared_pair_target_positive", "status_class_guidance",
            "state_rejection_isolation", "underscore_separator_positive",
            "unicode_separator_positive", "string_case_distinction",
            "string_edge_whitespace", "ascii_punctuation_separator",
            "non_ascii_separator", "repeated_prefix_invalid",
            "output_alphabet_bounds"):
        assert forbidden not in fams, (forbidden, fams)


def test_ordered_time_heuristic_removed_from_semantic_validator():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(start_x, end_x)",
        "parameters": {"start_x": "time string", "end_x": "time string"},
        "returns": "int",
        "behavior": ["requires start_x strictly before end_x"],
    }]}
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('a,b', [('00:00','01:00')])\n"
        "def test_case(a, b):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(a, b)\n")
    res = ds.deterministic_semantic_problems(
        [{"name": "test_case", "code": code}], contract)
    assert not any(x["rule"] == "raises_context_valid_input_mismatch"
                   for x in res["blocking"]), res


def test_harness_has_no_test_case_domain_terms_in_added_rules():
    banned = (
        "H1_", "H24_", "overlap_minutes", "WindowLimiter", "ShoppingCart",
        "encode_runs", "parse_cents", "parse_date", "brackets_balanced",
        "normalize_account", "total_by_account", "to_base",
        "RETRYABLE", "BACKOFF", "indegree", "HH:MM", "3xx", "4xx", "5xx",
        "underscore separator", "duplicate plates",
    )
    hits = []
    for path in sorted((ROOT / "harness").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        for term in banned:
            if term.lower() in text:
                hits.append((str(path.relative_to(ROOT)), term))
    assert not hits, hits


def test_generality_gate_negative_controls_and_required_cpu_checks():
    import run_cpu_checks as rcc
    required = {
        "test_harness_purity.py", "test_harness_generality.py",
        "test_oracle_free_hygiene.py", "test_no_gold_leakage.py",
    }
    assert required <= set(rcc.CORE_TESTS)
    # Injected case ID / fixture token must be detected by the same style of
    # boundary-aware scan used above.
    sample = "H1_recent_window and WindowLimiter must not appear"
    assert re.search(r"(?<![A-Za-z0-9_])H1_recent_window(?![A-Za-z0-9_])",
                     sample)
    assert "windowlimiter" in sample.lower()
