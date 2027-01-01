"""Synthetic tests for generic parametrize schema checks and safe unwrapping."""
from __future__ import annotations

import ast

from harness.invariant.support import parametrize_schema as psc
from harness.invariant.support import pytest_static as ps
from harness.invariant.support import test_preprocess as tp


def _tests(code: str) -> list[dict]:
    return [{"name": "test_case", "code": code}]


def _rules(result: dict, key: str = "blocking") -> set[str]:
    return {str(item.get("rule")) for item in result.get(key) or []
            if isinstance(item, dict)}


def _parametrize_call(code: str):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "parametrize":
            return node
    raise AssertionError(code)


def _kw(call, name: str):
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def test_single_arg_label_tuple_with_matching_ids_blocks_raw_schema():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('items', "
        "[([1, 2], 'first_pair'), ([3], 'second_pair')], "
        "ids=['first_pair', 'second_pair'])\n"
        "def test_case(items):\n"
        "    assert items\n"
    )
    raw = ps.raw_parametrize_schema_problems(_tests(code))
    assert raw["ok"] is False, raw
    label_issues = [x for x in raw["blocking"]
                    if x["rule"] == "parametrize_row_label_tuple"]
    assert len(label_issues) == 2, raw
    assert "row 1" in label_issues[0]["message"]
    assert "row 2" in label_issues[1]["message"]
    assert label_issues[0].get("line")
    assert label_issues[0].get("excerpt")
    assert "parametrize_row_id_warning" not in _rules(raw, "warnings")
    static = ps.pytest_static_problems(_tests(code))
    assert "parametrize_row_label_tuple" in _rules(static)
    mod_raw = psc.parametrize_schema_problems(_tests(code))
    assert "parametrize_row_label_tuple" in _rules(mod_raw)


def test_label_tuple_rows_are_safely_unwrapped_and_ids_preserved():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('items', "
        "[([1, 2], 'first_pair'), ([3], 'second_pair')], "
        "ids=['first_pair', 'second_pair'])\n"
        "def test_case(items):\n"
        "    assert items\n"
    )
    raw_tests = _tests(code)
    assert not ps.raw_parametrize_schema_problems(raw_tests)["ok"]
    pre = tp.preprocess_public_tests(raw_tests, None)
    assert pre["issues"] == []
    assert pre["changed"] == ["test_case"]
    new_code = pre["tests"][0]["code"]
    call = _parametrize_call(new_code)
    assert ast.literal_eval(call.args[1]) == [[1, 2], [3]]
    assert ast.literal_eval(_kw(call, "ids")) == [
        "first_pair", "second_pair"]
    # Preprocess+static does not double-report the normalized shape.
    post = ps.pytest_static_problems(pre["tests"])
    assert post["ok"] is True, post


def test_unique_label_rows_unwrap_only_with_contract_evidence():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('item', "
        "[('alpha', 'label_one'), (('beta', 1), 'label_two')])\n"
        "def test_case(item):\n"
        "    assert item\n"
    )
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(item)", "parameters": {"item": "input value"},
        "returns": "value", "raises": [], "behavior": [],
    }]}
    pre = tp.preprocess_public_tests(_tests(code), contract)
    assert pre["changed"] == ["test_case"], pre
    call = _parametrize_call(pre["tests"][0]["code"])
    assert ast.literal_eval(call.args[1]) == ["alpha", ("beta", 1)]
    assert _kw(call, "ids") is None
    assert ps.pytest_static_problems(pre["tests"])["ok"] is True
    assert "parametrize_row_label_tuple" not in _rules(
        ps.pytest_static_problems(pre["tests"]), "warnings")
    # Without ids or contract metadata, rows are not guess-rewritten.
    pre_no_contract = tp.preprocess_public_tests(_tests(code), None)
    assert pre_no_contract["changed"] == []
    assert "('alpha', 'label_one')" in pre_no_contract["tests"][0]["code"]
    raw = ps.raw_parametrize_schema_problems(_tests(code))
    assert raw["ok"] is True, raw
    assert "parametrize_row_label_tuple" in _rules(raw, "warnings")
    assert "parametrize_row_label_tuple" not in _rules(raw)
    # Contract without evidence for this parameter is also not guessed.
    no_param_contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(other)", "parameters": {"other": "input value"},
        "returns": "value", "raises": [], "behavior": [],
    }]}
    pre_unrelated = tp.preprocess_public_tests(
        _tests(code), no_param_contract)
    assert pre_unrelated["changed"] == []


def test_no_ids_ambiguous_label_rows_emit_diagnostic_per_row():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('item', "
        "[('alpha', 'label_one'), ('beta', 'label_two')])\n"
        "def test_case(item):\n"
        "    assert item\n"
    )
    raw = psc.parametrize_schema_problems(_tests(code))
    assert raw["ok"] is True, raw
    warnings = [x for x in raw["warnings"]
                if x.get("rule") == "parametrize_row_label_tuple"]
    assert len(warnings) == 2, raw
    assert "row 1" in warnings[0]["message"]
    assert "row 2" in warnings[1]["message"]
    assert warnings[0].get("line")
    assert "parametrize_row_label_tuple" not in _rules(raw)


def test_legitimate_tuple_values_are_not_unwrapped_or_blocked():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('pair', "
        "[(1, 'first_label'), (2, 'second_label')])\n"
        "def test_case(pair):\n"
        "    assert pair\n"
    )
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(pair)", "parameters": {
            "pair": "a two-element tuple of an int and a string"},
        "returns": "value", "raises": [], "behavior": [],
    }]}
    # Ambiguous single-arg tuple values pass static validation without ids;
    # only an advisory diagnostic is emitted for possible model/static repair.
    raw = ps.raw_parametrize_schema_problems(_tests(code))
    assert raw["ok"] is True, raw
    assert "parametrize_row_label_tuple" in _rules(raw, "warnings")
    static = ps.pytest_static_problems(_tests(code))
    assert static["ok"] is True, static
    # Contract tuple type blocks normalization and remains accepted.
    pre = tp.preprocess_public_tests(_tests(code), contract)
    assert pre["changed"] == []
    assert "(1, 'first_label')" in pre["tests"][0]["code"]
    assert ps.pytest_static_problems(pre["tests"])["ok"] is True
    # Non-label second values and duplicate labels are also preserved.
    for untouched in [
        "@pytest.mark.parametrize('item', [(1, 2), (3, 'label')])\n"
        "def test_case(item):\n    assert item\n",
        "@pytest.mark.parametrize('item', [(1, 'dup'), (2, 'dup')])\n"
        "def test_case(item):\n    assert item\n",
    ]:
        pre_untouched = tp.preprocess_public_tests(
            _tests("import pytest\n" + untouched), None)
        assert pre_untouched["changed"] == [], pre_untouched


def test_pytest_param_arity_single_and_multi():
    bad_single = (
        "import pytest\n"
        "@pytest.mark.parametrize('value', [pytest.param(1, 'label'), 2])\n"
        "def test_case(value):\n"
        "    assert value\n"
    )
    raw_single = ps.raw_parametrize_schema_problems(_tests(bad_single))
    assert raw_single["ok"] is False
    assert "pytest_param_arity" in _rules(raw_single)
    arity = next(x for x in raw_single["blocking"]
                 if x["rule"] == "pytest_param_arity")
    assert "row 1" in arity["message"]
    assert "2 value(s) for 1" in arity["message"]
    good_single = (
        "import pytest\n"
        "@pytest.mark.parametrize('value', "
        "[pytest.param(1, id='one'), 2])\n"
        "def test_case(value):\n"
        "    assert value\n"
    )
    assert ps.raw_parametrize_schema_problems(_tests(good_single))["ok"] is True
    assert ps.pytest_static_problems(_tests(good_single))["ok"] is True
    bad_multi = (
        "import pytest\n"
        "@pytest.mark.parametrize('left, right', "
        "[pytest.param(1, id='one'), (2, 3)])\n"
        "def test_case(left, right):\n"
        "    assert left != right\n"
    )
    raw_multi = ps.raw_parametrize_schema_problems(_tests(bad_multi))
    assert "pytest_param_arity" in _rules(raw_multi)
    good_multi = (
        "import pytest\n"
        "@pytest.mark.parametrize('left, right', "
        "[pytest.param(1, 2, id='one'), (3, 4)])\n"
        "def test_case(left, right):\n"
        "    assert left != right\n"
    )
    assert ps.raw_parametrize_schema_problems(_tests(good_multi))["ok"] is True
    assert ps.pytest_static_problems(_tests(good_multi))["ok"] is True


def test_missing_signature_argname_blocks_and_varargs_are_accounted():
    missing = (
        "import pytest\n"
        "@pytest.mark.parametrize('a, b', [(1, 2)])\n"
        "def test_case(a):\n"
        "    assert a\n"
    )
    raw = ps.raw_parametrize_schema_problems(_tests(missing))
    assert raw["ok"] is False, raw
    assert "parametrize_missing_argname" in _rules(raw)
    issue = next(x for x in raw["blocking"]
                 if x["rule"] == "parametrize_missing_argname")
    assert "'b'" in issue["message"]
    static = ps.pytest_static_problems(_tests(missing))
    assert "parametrize_missing_argname" in _rules(static)
    for args in [
        "a, *args",
        "a, **kwargs",
        "a, *args, **kwargs",
    ]:
        code = (
            "import pytest\n"
            "@pytest.mark.parametrize('a, b', [(1, 2)])\n"
            f"def test_case({args}):\n"
            "    assert a\n"
        )
        assert ps.raw_parametrize_schema_problems(_tests(code))["ok"] is True, args
        assert ps.pytest_static_problems(_tests(code))["ok"] is True, args
    method = (
        "import pytest\n"
        "class TestThing:\n"
        "    @pytest.mark.parametrize('value', [1, 2])\n"
        "    def test_case(self, value):\n"
        "        assert value\n"
    )
    assert ps.raw_parametrize_schema_problems(_tests(method))["ok"] is True
    assert ps.pytest_static_problems(_tests(method))["ok"] is True


def test_existing_ids_and_row_shape_checks_remain_blocking():
    cases = {
        "parametrize_ids_mismatch": (
            "import pytest\n"
            "@pytest.mark.parametrize('a', [1, 2, 3], ids=['x', 'y'])\n"
            "def test_case(a):\n    assert a\n"),
        "parametrize_duplicate_ids": (
            "import pytest\n"
            "@pytest.mark.parametrize('a', [1, 2], ids=['x', 'x'])\n"
            "def test_case(a):\n    assert a\n"),
        "parametrize_ids_shape": (
            "import pytest\n"
            "@pytest.mark.parametrize('a', [1], ids=3)\n"
            "def test_case(a):\n    assert a\n"),
        "parametrize_row_shape": (
            "import pytest\n"
            "@pytest.mark.parametrize('a, b', [(1, 2, 3)])\n"
            "def test_case(a, b):\n    assert a != b\n"),
    }
    for rule, code in cases.items():
        raw = ps.raw_parametrize_schema_problems(_tests(code))
        assert rule in _rules(raw), (rule, raw)
        static = ps.pytest_static_problems(_tests(code))
        assert rule in _rules(static), (rule, static)


def test_raw_schema_entry_catches_errors_preprocessing_would_repair():
    code = (
        "import pytest\n"
        "@pytest.mark.parametrize('a', [1, 2, 3], ids=['x', 'y'])\n"
        "def test_case(a):\n"
        "    assert a\n"
    )
    raw = ps.raw_parametrize_schema_problems(_tests(code))
    assert "parametrize_ids_mismatch" in _rules(raw)
    assert raw["checked_tests"] == 1
    assert psc.raw_parametrize_schema_problems(_tests(code)) == raw
    pre = tp.preprocess_public_tests(_tests(code), None)
    assert pre["changed"] == ["test_case"]
    assert all(kw.arg != "ids" for kw in _parametrize_call(
        pre["tests"][0]["code"]).keywords)
    # The normalized suite is accepted; raw diagnostics still expose the
    # newly introduced/raw mismatch for diff-based guard prechecks.
    assert ps.pytest_static_problems(pre["tests"])["ok"] is True
    assert ps.raw_parametrize_schema_problems(pre["tests"])["ok"] is True
