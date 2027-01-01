"""CPU tests for static pytest collection/schema validation."""
from __future__ import annotations

from harness.invariant.support import pytest_static as ps


def test_accepts_valid_parametrize_fixtures_and_pytest_param():
    tests = [
        {"name": "test_matrix", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a, b', [(1, 2), (3, 4)])\n"
            "def test_matrix(a, b):\n"
            "    assert a + b in (3, 7)\n")},
        {"name": "test_param", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a, b', "
            "[pytest.param(1, 2, id='x'), (3, 4)])\n"
            "def test_param(a, b):\n"
            "    assert a != b\n")},
        {"name": "test_fixture", "code": (
            "import pytest\n"
            "@pytest.fixture\n"
            "def local_value():\n"
            "    return 3\n"
            "def test_fixture(tmp_path, local_value):\n"
            "    assert local_value == 3 and tmp_path is not None\n")},
    ]
    res = ps.pytest_static_problems(tests)
    assert res["ok"] is True, res


def test_rejects_duplicate_functions_bad_rows_unknown_fixtures_and_params():
    bad = [
        {"name": "dup", "code": (
            "def test_a():\n    assert 1 == 1\n"
            "def test_a():\n    assert 1 == 1\n")},
        {"name": "row", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a, b', [(1, 2, 3)])\n"
            "def test_row(a, b):\n    assert a != b\n")},
        {"name": "fixture", "code": (
            "def test_fixture(unknown_dep):\n    assert unknown_dep\n")},
        {"name": "dupparams", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a, a', [(1, 2)])\n"
            "def test_dup_params(a, a):\n    assert a\n")},
        {"name": "paramarity", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a, b', "
            "[pytest.param(1, id='x'), (2, 3)])\n"
            "def test_param_arity(a, b):\n    assert a != b\n")},
    ]
    res = ps.pytest_static_problems(bad)
    rules = {x["rule"] for x in res["blocking"]}
    assert res["ok"] is False
    assert "duplicate_test_function" in rules
    assert "parametrize_row_shape" in rules
    assert "unknown_test_fixture" in rules
    assert "parametrize_duplicate_params" in rules
    assert "pytest_param_arity" in rules
    row_issue = next(x for x in res["blocking"]
                     if x["rule"] == "parametrize_row_shape")
    assert "parametrize row 1" in row_issue["message"]
    assert row_issue.get("line")
    assert row_issue.get("excerpt")


def test_rejects_ids_mismatch_stacked_overlap_and_generator_row():
    bad = [
        {"name": "ids_count", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a', [1, 2, 3], ids=['x', 'y'])\n"
            "def test_ids_count(a):\n    assert a\n")},
        {"name": "dup_ids", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a', [1, 2], ids=['x', 'x'])\n"
            "def test_dup_ids(a):\n    assert a\n")},
        {"name": "stacked", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a', [1, 2])\n"
            "@pytest.mark.parametrize('a, b', [(3, 4)])\n"
            "def test_stacked(a, b):\n    assert a != b\n")},
        {"name": "genrow", "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('a, b', [(x for x in range(2)), (1, 2)])\n"
            "def test_genrow(a, b):\n    assert a != b\n")},
    ]
    res = ps.pytest_static_problems(bad)
    rules = {x["rule"] for x in res["blocking"]}
    assert res["ok"] is False
    assert "parametrize_ids_mismatch" in rules
    assert "parametrize_duplicate_ids" in rules
    assert "parametrize_stacked_overlap" in rules
    assert "parametrize_row_shape" in rules

def test_single_param_rows_with_trailing_id_and_ids_kw_flagged():
    from harness.invariant.support import pytest_static as ps
    bad = (
        "import pytest\n"
        "@pytest.mark.parametrize('values', [([1, 2], 'first'), ([3], 'second')],"
        " ids=lambda v: v)\n"
        "def test_case(values):\n"
        "    assert values\n")
    res = ps.pytest_static_problems([{"name": "test_case", "code": bad}])
    assert any(x["rule"] == "parametrize_row_id_warning" for x in res["warnings"])
    assert res["ok"] is True
    good = (
        "import pytest\n"
        "@pytest.mark.parametrize('values', [[1, 2], [3]],"
        " ids=lambda v: str(v))\n"
        "def test_case(values):\n"
        "    assert values\n")
    res_good = ps.pytest_static_problems([{"name": "test_case", "code": good}])
    assert res_good["ok"] is True, res_good
