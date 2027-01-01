"""Regression tests for deterministic public-validation false positives.

Each false-positive case from
``buildchain/DETERMINISTIC_PUBLIC_VALIDATION_FALSE_POSITIVE_AUDIT.md`` should
stay accepted (or only warn where documented), while genuine positive controls
remain blocking.
"""
from __future__ import annotations

import ast

import harness.invariant.prompts as prompts
from harness.invariant.support import assertion_quality as aq
from harness.invariant.support import contract_conformance as cc
from harness.invariant.support import deterministic_semantics as ds
from harness.invariant.support import public_rules as pr
from harness.invariant.support import pytest_static as ps
from harness.invariant.support import runtime_guards as rg
from harness.invariant.support import test_preprocess as tp
from harness.invariant.support import test_quality as tq
from harness.invariant.support import test_sizing as ts


def _contract(params, signature="f(x)", symbol="f", module="pkg.mod", **extra):
    entry = {
        "module": module, "symbol": symbol, "kind": "function",
        "signature": signature, "parameters": params, "returns": "int",
        "raises": [], "behavior": [], "contract_refs": [],
    }
    entry.update(extra)
    return {"exports": [entry]}


def _tests(code, name="test_case"):
    return [{"name": name, "code": code}]


def _rules(res):
    return {x.get("rule") for x in (res.get("blocking") or [])}


def _wrules(res):
    return {x.get("rule") for x in (res.get("warnings") or [])}


def test_deterministic_semantics_descriptor_and_scope_regressions():
    descriptors = [
        ("int (not bool) >= 1, strictly positive", 1, "f(1)"),
        ("bool; true if point is inside the interval", True, "f(True)"),
        ("list of floats representing coordinates of a point",
         [1.5, 2.5], "f([1.5, 2.5])"),
        ("int index into the list", 3, "f(3)"),
        ("dict mapping str keys to int counts", {"a": 1}, "f({'a': 1})"),
        ("list of int or str tokens", [1, 2], "f([1, 2])"),
        ("flat list of ints (not a list of lists)", [1, 2], "f([1, 2])"),
        ("list of non-empty lists of ints; rows may have different lengths",
         [[1], [2, 3]], "f([[1], [2, 3]])"),
        ("list of non-empty lists or tuples of ints", [(1, 2)],
         "f([(1, 2)])"),
        ("list of ints; pairwise distinct", [1, 2], "f([1, 2])"),
        ("list of (key, value) pairs with str keys and int values",
         [("a", 1)], "f([('a', 1)])"),
        ("nullable str", None, "f(None)"),
        ("int (not bool) >= 0; negative (< 0) raises ValueError", 5, "f(5)"),
        ("int seed; generated output lies in 0..100", 200, "f(200)"),
        ("non-empty string of ASCII digits 0-9; whitespace trimmed first",
         " 12 ", "f(' 12 ')"),
    ]
    for desc, value, call in descriptors:
        code = f"from pkg.mod import f\ndef test_case():\n    assert {call} == {value!r}\n"
        res = ds.deterministic_semantic_problems(
            _tests(code), _contract({"x": desc}))
        assert res["ok"] is True, (desc, res)
    # Negative tests, try/else guards, custom expect helpers, and param/loop
    # rebinding/control-flow are not mistaken for positive invalid calls.
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "def test_case():\n    try:\n        f(-1)\n"
        "    except ValueError:\n        pass\n"
        "    else:\n        pytest.fail('expected ValueError')\n")
    assert ds.deterministic_semantic_problems(
        _tests(code), _contract({"x": "int >= 1"}))["ok"] is True
    code = (
        "from pkg.mod import f\n"
        "def expect_error(fn):\n    try:\n        fn()\n"
        "    except ValueError:\n        return\n    raise AssertionError\n"
        "def test_case():\n    expect_error(lambda: f(-1))\n")
    assert ds.deterministic_semantic_problems(
        _tests(code), _contract({"x": "int >= 1"}))["ok"] is True
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('x', [-1, -2])\n"
        "def test_case(x):\n    x = -x\n    assert f(x) == x\n")
    assert ds.deterministic_semantic_problems(
        _tests(code), _contract({"x": "int >= 1"}))["ok"] is True
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n    x = float('nan')\n    assert x != x\n")
    assert ds.deterministic_semantic_problems(_tests(code), {})["ok"] is True
    # Positive controls.
    res = ds.deterministic_semantic_problems(
        _tests("from pkg.mod import f\ndef test_case():\n    assert f(0) == 0\n"),
        _contract({"x": "int >= 1"}))
    assert "contract_argument_bound_mismatch" in _rules(res)
    res = ds.deterministic_semantic_problems(
        _tests("from pkg.mod import f\ndef test_case():\n    assert f(True) == 1\n"),
        _contract({"x": "int >= 1"}))
    assert "contract_argument_type_mismatch" in _rules(res)
    res = ds.deterministic_semantic_problems(
        _tests("def test_case():\n    x = 1\n    assert x == x\n"), {})
    assert "tautological_assertion" in _rules(res)


def test_deterministic_semantics_parametrize_and_loop_regressions():
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('items', [[1], [2, 3]])\n"
        "def test_case(items):\n    assert f(items) == items\n")
    res = ds.deterministic_semantic_problems(
        _tests(code), _contract({"items": "list of ints"},
                                signature="f(items)"))
    assert res["ok"] is True, res
    code = (
        "from pkg.mod import f\n"
        "def test_case():\n    assert f(*[1, 2], 'ok') == 1\n")
    res = ds.deterministic_semantic_problems(
        _tests(code), _contract({"x": "int", "y": "int", "z": "str"},
                                signature="f(x, y, z)"))
    assert res["ok"] is True, res


def test_test_quality_false_positive_regressions_and_controls():
    tests = [
        {"name": "test_a", "code":
            "def test_a():\n    set_mode('fast')\n    assert compute(1) == 2\n"},
        {"name": "test_b", "code":
            "def test_b():\n    set_mode('slow')\n    assert compute(1) == 3\n"},
    ]
    assert tq.test_quality_problems(tests)["ok"] is True
    tests = [
        {"name": "test_mutated", "code":
            "def test_mutated():\n    result = build(1)\n"
            "    result.append(2)\n    assert result == [1, 2]\n"},
        {"name": "test_base", "code":
            "def test_base():\n    assert build(1) == [1]\n"},
    ]
    assert tq.test_quality_problems(tests)["ok"] is True
    tests = [
        {"name": "test_scope", "code":
            "def helper():\n    result = fn(1)\n    return result\n"
            "def test_scope():\n    result = 99\n    assert result == 99\n"},
        {"name": "test_other", "code":
            "def test_other():\n    assert fn(1) == 1\n"},
    ]
    assert tq.test_quality_problems(tests)["ok"] is True
    tests = [
        {"name": "test_shadow", "code":
            "def test_shadow():\n    def fn(x):\n        return x + 1\n"
            "    assert fn(1) == 2\n"},
        {"name": "test_base", "code":
            "def test_base():\n    assert fn(1) == 3\n"},
    ]
    assert tq.test_quality_problems(tests)["ok"] is True
    # Compound concrete assertion is not weak.
    res = tq.test_quality_problems(_tests(
        "def test_case():\n    result = 1\n"
        "    assert isinstance(result, int) and result == 1\n"))
    assert "weak_assertion_evidence" not in _wrules(res)
    # Positive control: direct literal contradiction still blocks.
    tests = [
        {"name": "test_a", "code":
            "def test_a():\n    assert fn(1) == 2\n"},
        {"name": "test_b", "code":
            "def test_b():\n    assert fn(1) == 3\n"},
    ]
    assert "contradictory_expected_values" in _rules(
        tq.test_quality_problems(tests))


def test_test_sizing_false_positive_regressions_and_controls():
    code = (
        "import pytest\nROW_1 = (1, 2)\nROW_2 = (3, 4)\n"
        "@pytest.mark.parametrize('a, b', [ROW_1, ROW_2])\n"
        "def test_case(a, b):\n    assert a + b != 0\n")
    assert ts.check_test_sizing(_tests(code))["ok"] is True
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('a, b', [pytest.param(*(1, 2)), (3, 4)])\n"
        "def test_case(a, b):\n    assert a != b\n")
    assert ts.check_test_sizing(_tests(code))["ok"] is True
    code = (
        "import pytest\ndef param(x):\n    return (x, x + 1)\n"
        "@pytest.mark.parametrize('a, b', [param(1), param(2)])\n"
        "def test_case(a, b):\n    assert b - a == 1\n")
    assert ts.check_test_sizing(_tests(code))["ok"] is True
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('mode', ['strict', 'lenient'], indirect=True)\n"
        "def test_parse(mode):\n    assert parse('1') == 1\n")
    assert ts.check_test_sizing(_tests(code))["ok"] is True
    code = (
        "import pytest\n@pytest.mark.parametrize('_case', [1, 2])\n"
        "def test_repeat(_case):\n    assert fn(1) == 1\n")
    assert ts.check_test_sizing(_tests(code))["ok"] is True
    code = (
        "import pytest\n@pytest.mark.parametrize('label', ['edge', 'zero'])\n"
        "def test_label(label):\n"
        "    assert fn(1) == 1, f'{label} failed'\n")
    assert ts.check_test_sizing(_tests(code))["ok"] is True
    res = ts.check_test_sizing([{
        "name": "test_x", "code": "def test_x():\n    assert fn(1) == 1\n",
        "covers": ["I1:clause:1"]}])
    assert "unknown_obligation" not in _rules(res)
    # Positive control: malformed row shape still blocks.
    code = (
        "import pytest\n@pytest.mark.parametrize('a, b', [(1, 2, 3)])\n"
        "def test_case(a, b):\n    assert a != b\n")
    assert "parametrize_row_shape" in _rules(ts.check_test_sizing(_tests(code)))


CC_CONTRACT = _contract(
    {"items": "list", "limit": "int"}, signature="fn(items, *, limit=5)",
    symbol="fn", raises=["ValueError: bad"])
CC_CONTRACT["exports"].append({
    "module": "pkg.mod", "symbol": "Boom", "kind": "exception",
    "signature": "Boom()", "returns": "", "parameters": {}, "raises": [],
    "behavior": [], "contract_refs": []})


def test_contract_conformance_import_alias_and_scope_regressions():
    res = cc.check_test_conformance(_tests(
        "from pkg.mod import fn as _fn\n"
        "def test_case():\n    assert _fn([], limit=1) == 1\n"),
        CC_CONTRACT, [])
    assert res["ok"] is True, res
    res = cc.check_test_conformance(_tests(
        "from pkg import mod\n"
        "def test_case():\n    assert mod.fn([], limit=1) == 1\n"),
        CC_CONTRACT, [])
    assert res["ok"] is True, res
    res = cc.check_test_conformance(_tests(
        "from pkg.mod import fn\n"
        "def test_case():\n    fn = lambda: 42\n    assert fn() == 42\n"),
        CC_CONTRACT, [])
    assert res["ok"] is True, res
    res = cc.check_test_conformance(_tests(
        "import pytest\nfrom pkg.mod import fn\n"
        "ValidationError = ValueError\n"
        "def test_bad():\n    with pytest.raises(ValidationError):\n"
        "        fn([], limit=0)\n"), CC_CONTRACT, [])
    assert res["ok"] is True, res
    res = cc.check_test_conformance(_tests(
        "import pytest\nfrom pkg.mod import fn\n"
        "def _bad_call():\n    fn()\n"
        "def test_bad():\n    with pytest.raises(TypeError):\n        _bad_call()\n"),
        CC_CONTRACT, [])
    assert res["ok"] is True, res
    empty = _contract({"items": "list"}, signature="fn(items)", symbol="fn",
                      returns="")
    res = cc.check_test_conformance(_tests(
        "from pkg.mod import fn\n"
        "def test_case():\n    out = fn([])\n    out, = [7]\n"
        "    assert out == 7\n"), empty, [])
    assert res["ok"] is True, res
    res = cc.check_test_conformance(_tests(
        "from pkg.mod import fn\n"
        "def test_case():\n    assert (fn([]), [1] == [1])[1]\n"), empty, [])
    assert res["ok"] is True, res
    contract_boom = _contract(
        {"x": "value"}, symbol="fn", raises=[],
        invariants=[{"id": "I1", "statement": "fn rejects invalid x by raising Boom"}])
    contract_boom["exports"].append({
        "module": "pkg.mod", "symbol": "Boom", "kind": "exception",
        "signature": "Boom()", "returns": "", "parameters": {}, "raises": [],
        "behavior": [], "contract_refs": []})
    res = cc.check_test_conformance(_tests(
        "import pytest\nfrom pkg.mod import fn, Boom\n"
        "def test_bad():\n    with pytest.raises(Boom):\n        fn(0)\n"),
        contract_boom, [{"id": "I1",
                         "statement": "fn rejects invalid x by raising Boom"}])
    assert res["ok"] is True, res


def test_contract_conformance_class_protocol_thirdparty_and_helpers():
    contract = {
        "exports": [
            {"module": "pkg.mod", "symbol": "Box", "kind": "class",
             "signature": "Box(size)", "returns": "", "parameters": {"size": "int"},
             "raises": [], "behavior": [], "contract_refs": []},
            {"module": "pkg.mod", "symbol": "fn", "kind": "function",
             "signature": "fn(x)", "returns": "int", "parameters": {"x": "value"},
             "raises": [], "behavior": ["accepts numpy.ndarray values"],
             "contract_refs": []},
        ],
    }
    for code in [
        "from pkg.mod import Box\n"
        "def test_case():\n    b = Box(2)\n    assert b.size == 2\n",
        "from pkg.mod import fn\n"
        "def test_case():\n    assert fn.__name__ == 'fn'\n",
        "import pkg\n"
        "def test_case():\n    assert pkg.fn(1) == 1\n",
        "import numpy as np\nfrom pkg.mod import fn\n"
        "def test_case():\n    assert fn(np.array([1]).shape) == 1\n",
        "import pytest\nfrom pkg.mod import fn\n"
        "class Fake:\n    def __call__(self, x):\n        return x\n"
        "def test_case():\n    assert fn(Fake()(1)) == 1\n",
        "import pytest\nfrom pkg.mod import fn\n"
        "def _expect(exc):\n    with pytest.raises(exc):\n        fn(1)\n"
        "def test_case():\n    _expect(ValueError)\n",
        "import pytest\nfrom pkg.mod import fn\n"
        "class Log:\n    def warns(self, x):\n        return x\n"
        "def test_case():\n    assert Log().warns(1) == 1\n",
    ]:
        res = cc.check_test_conformance(_tests(code), contract, [])
        assert res["ok"] is True, (code, res)
    # Positive controls.
    res = cc.check_test_conformance(_tests(
        "from pkg.mod import fn\ndef test_case():\n    assert fn() == 1\n"),
        contract, [])
    assert "missing_required_argument" in _rules(res)
    res = cc.check_test_conformance(_tests(
        "from pkg.mod import _hidden\ndef test_case():\n    assert _hidden\n"),
        contract, [])
    assert "private_import_symbol" in _rules(res)


def test_public_rules_false_positive_regressions_and_controls():
    contract = _contract({"x": "int"}, rules={"formula": "x * 2"})
    code = (
        "from pkg.mod import f\n"
        "def test_seq():\n    result = f(2)\n    assert result == 4\n"
        "    result = f(3)\n    assert result == 6\n")
    assert pr.public_contract_rule_problems(_tests(code), contract)["ok"] is True
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('x, expected', [(-1, None), (2, 4)])\n"
        "def test_rows(x, expected):\n    if x < 0:\n"
        "        pytest.skip('domain non-negative')\n"
        "    assert f(x) == expected\n")
    assert pr.public_contract_rule_problems(_tests(code), contract)["ok"] is True
    code = (
        "from pkg.mod import f\n"
        "def test_other():\n    assert f(3) == 9\n")
    assert pr.public_contract_rule_problems(
        _tests(code),
        _contract({"x": "int"}, rules={}, examples=[
            {"args": [3], "kwargs": {}, "expected": 9}]))["ok"] is True
    code = (
        "from other.pkg import f\n"
        "def test_other():\n    assert f(3) == 9\n")
    assert pr.public_contract_rule_problems(_tests(code), contract)["ok"] is True
    code = (
        "from pkg.mod import f\n"
        "def test_local():\n    def f(x):\n        return x + 1\n"
        "    assert f(3) == 4\n")
    assert pr.public_contract_rule_problems(_tests(code), contract)["ok"] is True
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('x, expected', [(2, 6)])\n"
        "def test_adjusted(x, expected):\n    x += 1\n"
        "    assert f(x) == expected\n")
    assert pr.public_contract_rule_problems(_tests(code), contract)["ok"] is True
    example_contract = _contract(
        {"x": "value"}, rules={},
        examples=[{"args": [[1, 2]], "kwargs": {}, "expected": 3}])
    code = "from pkg.mod import f\ndef test_tuple():\n    assert f((1, 2)) == 30\n"
    assert pr.public_contract_rule_problems(_tests(code), example_contract)["ok"] is True
    div_contract = _contract(
        {"x": "int"}, rules={"formula": "x / 2"},
        examples=[{"args": [6], "kwargs": {}, "expected": 4}])
    code = "from pkg.mod import f\ndef test_half():\n    assert f(6) == 3\n"
    assert pr.public_contract_rule_problems(_tests(code), div_contract)["ok"] is True
    # Positive controls.
    bad = "from pkg.mod import f\ndef test_bad():\n    assert f(3) == 7\n"
    assert "contract_formula_mismatch" in _rules(
        pr.public_contract_rule_problems(_tests(bad), contract))
    example_bad = _contract(
        {"x": "value"}, rules={},
        examples=[{"args": [3], "kwargs": {}, "expected": 6}])
    bad_ex = "from pkg.mod import f\ndef test_bad():\n    assert f(3) == 7\n"
    assert "contract_example_mismatch" in _rules(
        pr.public_contract_rule_problems(_tests(bad_ex), example_bad))


def test_assertion_quality_false_positive_regressions_and_controls():
    contract = _contract({"x": "int"}, rules={"formula": "x * 2"})
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_case():\n    assert f(3) != 0\n"),
        contract, None)
    assert "literal_expected_with_public_formula" not in _wrules(res)
    assert res["stats"]["literal_expected"] == 0
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\nfrom pkg.other import g\n"
               "def test_case():\n    result = g(3)\n    assert result == 21\n"
               "    result = f(3)\n    assert result == 6\n"),
        contract, None)
    assert not any("'21'" in w.get("message", "")
                   for w in res.get("warnings", []))
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_case():\n"
               "    assert f(3) + 1 == 3 * 2 + 1\n"), contract, None)
    assert res["stats"]["relational"] == 1
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_case():\n"
               "    assert f(2) - 4 == 0\n    assert f(3) - 6 == 0\n"),
        contract, None)
    assert "literal_only_assertion_suite" not in _wrules(res)
    no_formula = _contract({"x": "value"}, rules={})
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_case():\n"
               "    assert f('a') == 1\n    assert f('b') == 2\n"),
        no_formula, None)
    assert "literal_only_assertion_suite" not in _wrules(res)
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_case():\n"
               "    assert f(3) is not None and f(3) == 6\n"),
        contract, {"statement": "f is idempotent"})
    assert res["stats"]["weak"] == 0
    assert "relational_assertion_missing" not in _wrules(res)
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_case():\n"
               "    assert math.isclose(f(3), 6)\n"), contract, None)
    assert res["stats"]["relational"] == 1
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_summary():\n"
               "    assert f(3) == 6\n"), no_formula,
        {"statement": "summary formatting is stable"})
    assert "relational_assertion_missing" not in _wrules(res)
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\nfrom pkg.other import g\n"
               "def test_other():\n    assert g(3) == 9\n"), contract, None)
    assert "literal_expected_with_public_formula" not in _wrules(res)
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\n"
               "def test_var(*args, **kwargs) -> None:\n"
               "    assert f(3) == 6\n"), contract, None)
    assert res["typing"]["fully_annotated_test_functions"] == 0
    res = aq.assertion_quality_problems(
        _tests("import pytest\nfrom pkg.mod import f\n"
               "@pytest.mark.parametrize('x', [1])\n"
               "def test_in(x: int) -> None:\n    assert f(x) == 2\n"),
        contract, None)
    assert res["typing"]["fully_annotated_test_functions"] == 1
    # Positive control.
    res = aq.assertion_quality_problems(
        _tests("from pkg.mod import f\ndef test_literal():\n"
               "    assert f(3) == 6\n"), contract, {"statement": "idempotent"})
    assert "literal_expected_with_public_formula" in _wrules(res)
    assert "relational_assertion_missing" in _wrules(res)


def test_runtime_guards_false_positive_regressions_and_controls():
    for code in [
        "class Timer:\n    def time(self):\n        return 0\n"
        "def test_x():\n    timer = Timer()\n    assert timer.time() == 0\n",
        "def test_x():\n    time = FakeTime()\n    time.sleep(5)\n    assert True\n",
        "from datetime import datetime\n"
        "def test_x():\n    assert datetime(2020, 1, 1).year == 2020\n",
        "from time import strptime\n"
        "def test_x():\n    assert strptime('2020', '%Y').tm_year == 2020\n",
    ]:
        res = rg.runtime_guard_problems(code, "test_x")
        assert res["ok"] is True, (code, res)
        assert "nondeterministic_time_use" not in _rules(res)
        assert "nondeterministic_datetime_use" not in _rules(res)
    for code, rule in [
        ("import time\ndef test_x():\n    time.sleep(1)\n    assert True\n",
         "nondeterministic_time_use"),
        ("from datetime import datetime\n"
         "def test_x():\n    assert datetime.now().year > 2000\n",
         "nondeterministic_datetime_use"),
    ]:
        assert rule in _rules(rg.runtime_guard_problems(code, "test_x"))


def test_pytest_static_false_positive_regressions_and_controls():
    for code in [
        "import pytest\n@pytest.fixture()\ndef value():\n    return 3\n"
        "def test_x(value):\n    assert value == 3\n",
        "import pytest\nARGNAMES = 'a, b'\n"
        "@pytest.mark.parametrize(ARGNAMES, [(1, 2)])\n"
        "def test_x(a, b):\n    assert a != b\n",
        "import pytest\nCASE = (1, 2)\n"
        "@pytest.mark.parametrize('a, b', [CASE])\n"
        "def test_x(a, b):\n    assert a != b\n",
        "def test_x(cache):\n    assert cache is not None\n",
    ]:
        assert ps.pytest_static_problems(_tests(code))["ok"] is True, code
    bad = (
        "import pytest\n@pytest.mark.parametrize('a, b', [(1, 2, 3)])\n"
        "def test_x(a, b):\n    assert a != b\n")
    assert "parametrize_row_shape" in _rules(ps.pytest_static_problems(_tests(bad)))
    assert "unknown_test_fixture" in _rules(ps.pytest_static_problems(
        _tests("def test_x(unknown_dep):\n    assert unknown_dep\n")))


def test_test_preprocess_and_ast_problem_false_positive_regressions():
    tests_in = [{
        "name": "test_m",
        "code": "from __future__ import annotations\n"
                "def test_m(a: int) -> None:\n    assert a == 1\n",
        "parametrize": {"params": ["a"], "rows": [[1]]},
    }]
    out = tp.render_structured_parametrize(tests_in)["tests"][0]["code"]
    ast.parse(out)
    tests_in = [{
        "name": "test_m",
        "code": "from pytest import mark\n"
                "def test_m(a):\n    assert a == 1\n",
        "parametrize": {"params": ["a"], "rows": [[1]]},
    }]
    out = tp.render_structured_parametrize(tests_in)["tests"][0]["code"]
    assert "pytest.mark.parametrize" in out and "import pytest" in out
    tests_in = [{
        "name": "test_matrix",
        "code": "def test_helper():\n    assert True\n\n"
                "def test_matrix(a):\n    assert a == 1\n",
        "parametrize": {"params": ["a"], "rows": [[1]]},
    }]
    out = tp.render_structured_parametrize(tests_in)["tests"][0]["code"]
    assert out.find("parametrize") > out.find("def test_helper")
    assert out.find("parametrize") < out.find("def test_matrix")
    tests_in = [{
        "name": "test_m",
        "code": "def test_m(a):\n    '''Exercises @pytest.mark.parametrize.'''\n"
                "    assert a == 1\n",
        "parametrize": {"params": ["a"], "rows": [[1]]},
    }]
    assert tp.render_structured_parametrize(tests_in)["issues"] == []
    contract = _contract({"x": "value"})
    norm = tp.normalize_contract_imports(_tests(
        "from numpy import f\ndef test_x():\n    assert f(1) == 1\n"),
        contract)
    assert "from numpy import f" in norm["tests"][0]["code"]
    norm = tp.normalize_contract_imports(_tests(
        "from your_module import f\ndef test_x():\n    assert f(1) == 1\n"),
        contract)
    assert "from pkg.mod import f" in norm["tests"][0]["code"]
    # ast_problems guarded fallbacks and pure stdlib utilities are accepted.
    for code in [
        "def test_x():\n    try:\n        result = f(1)\n"
        "    except TypeError:\n        assert False, 'valid input'\n"
        "    assert result == 1\n",
        "def test_x():\n    for x in (1, 2):\n        if not accepts(x):\n"
        "            assert False, f'rejected {x}'\n    assert accepts(2)\n",
        "import pytest\ndef test_x():\n    with pytest.raises(ValueError):\n"
        "        int('bad')\n        assert False, 'should have raised'\n",
        "from urllib.parse import urlparse\nfrom http import HTTPStatus\n"
        "def test_x():\n    assert urlparse('/a').path == '/a'\n"
        "    assert HTTPStatus.OK.value == 200\n",
        "class TestFoo:\n    def test_bar(self):\n        assert 1 == 1\n",
    ]:
        assert prompts.ast_problems(code) == [], code
    # Positive controls remain blocked.
    assert any("tautology" in p for p in prompts.ast_problems(
        "def test_x():\n    assert False\n"))
    assert any("tautology" in p for p in prompts.ast_problems(
        "def test_x():\n    assert True\n"))
    assert any("network import" in p for p in prompts.ast_problems(
        "import requests\ndef test_x():\n    assert requests is not None\n"))


def test_contract_argument_type_mismatch_uses_entry_test_name():
    from harness.invariant.support import public_contract_checks as pcc
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)",
        "parameters": {
            "x": "list of (key, value) pairs with key is str and value is int"},
        "returns": "list", "raises": [], "behavior": [], "contract_refs": [],
    }]}
    code = (
        "from pkg.mod import f\n"
        "def test_inner_name():\n"
        "    assert f([('a', 'bad')]) == []\n")
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_entry_name", "code": code}], contract)
    issues = [item for item in res["blocking"]
              if item.get("rule") == "contract_argument_type_mismatch"]
    assert issues, res
    assert all(item.get("test") == "test_entry_name"
               for item in issues), issues
    contract2 = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int"},
        "returns": "int", "raises": [], "behavior": [], "contract_refs": [],
    }]}
    code2 = (
        "from pkg.mod import f\n"
        "def test_other_inner():\n"
        "    assert f('bad') == 1\n")
    res2 = pcc.public_contract_conflict_problems(
        [{"name": "test_entry_name", "code": code2}], contract2)
    issues2 = [item for item in res2["blocking"]
               if item.get("rule") == "contract_argument_type_mismatch"]
    assert issues2, res2
    assert all(item.get("test") == "test_entry_name"
               for item in issues2), issues2


def test_ast_problems_catches_non_syntax_parse_errors(monkeypatch):
    for exc in (ValueError("null byte"), TypeError("bad type"),
                RecursionError("too deep"), MemoryError("oom"),
                OverflowError("huge")):
        def boom(*args, _exc=exc, **kwargs):
            raise _exc
        fake_ast = type("FakeAst", (), {"parse": staticmethod(boom)})
        monkeypatch.setattr(prompts, "ast", fake_ast)
        probs = prompts.ast_problems("def test_x():\n    assert 1 == 1\n")
        assert len(probs) == 1, (exc, probs)
        assert probs[0].startswith("syntax:"), (exc, probs)
        assert len(probs[0]) < 300


def test_validation_blocker_set_catches_boundary_errors(monkeypatch):
    import harness.design.test_audit as ta
    from harness.invariant.support import public_validator as pv
    for exc in (RecursionError("deep"), OverflowError("big"),
                MemoryError("oom"), StopIteration("stop")):
        def boom(*args, _exc=exc, **kwargs):
            raise _exc
        monkeypatch.setattr(pv, "validate_public_tests", boom)
        assert ta._validation_blocker_set(
            "def test_x():\n    assert 1 == 1\n",
            {"exports": []}, []) == set()
