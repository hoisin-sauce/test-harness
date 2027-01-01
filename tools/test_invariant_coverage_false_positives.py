"""Generic synthetic regressions for coverage false-positive blockers."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import exercised_coverage as ec  # noqa: E402
from harness.invariant.support import negative_isolation as ni  # noqa: E402
from harness.invariant.support import partition_templates as pt  # noqa: E402
from harness.invariant.support import public_predicates as pp  # noqa: E402
from harness.invariant.support import validation_grounding as vg  # noqa: E402


def _contract(params: dict, raises: list[str], signature: str,
              symbol: str = "f") -> dict:
    return {"exports": [{
        "module": "pkg.mod", "symbol": symbol, "kind": "function",
        "signature": signature, "parameters": params, "returns": "int",
        "raises": raises, "behavior": [],
    }]}


def test_container_predicates_inapplicable_outside_containers():
    arity = pp.make_predicate("container_arity", param="xs", arity=2,
                              scope="pair")
    assert pp.evaluate_predicate(arity, "not a container") is True
    assert pp.evaluate_predicate(arity, [(1, 2)]) is True
    assert pp.evaluate_predicate(arity, [(1, 2, 3)]) is False


def test_single_param_fallback_does_not_inherit_unrelated_subject_clause():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "Box", "kind": "class",
        "signature": "Box(capacity)",
        "parameters": {"capacity": "maximum items; int (not bool) >= 1"},
        "behavior": ["Box(capacity) stores items"],
        "raises": ["ValueError: capacity must be an int >= 1"],
        "methods": ["push"],
    }, {
        "module": "pkg.mod", "symbol": "Box.push", "kind": "method",
        "signature": "Box.push(item)",
        "parameters": {"item": "item appended to the box"},
        "behavior": ["Box.push(item) appends item"],
    }]}
    invs = [{"id": "I1", "target": "pkg.mod:Box", "covers": ["Box"],
             "statement": "Box(capacity) keeps items: capacity must be an "
                          "int >= 1 otherwise ValueError is raised; push(item) "
                          "appends item"}]
    push = vg.extract_validation_domain(contract["exports"][1], invs)
    item = push.param("item")
    assert item is not None
    assert all(p.kind not in ("numeric_min", "numeric_max", "not_bool")
               for p in item.predicates)


def test_container_element_nonempty_does_not_mark_outer_container_nonempty():
    domain = pp.extract_param_domain(
        "nodes", "list or tuple of unique non-empty str names; empty allowed")
    kinds = {p.kind for p in domain.predicates}
    assert "container_outer" in kinds
    assert "non_empty" not in kinds
    explicit = pp.extract_param_domain(
        "nodes", "non-empty list of str names")
    assert "non_empty" in {p.kind for p in explicit.predicates}


def test_exercised_coverage_skips_protocol_and_accepts_dynamic_exception_rows():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "Client", "kind": "protocol",
        "signature": "Client", "methods": ["get"],
        "behavior": ["Client.get(url) returns a response"],
    }, {
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int"},
        "returns": "int", "behavior": ["f(x) returns x"],
        "raises": ["ValueError: when x is not an int"],
    }]}
    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('x, exc', [('bad', ValueError)])\n"
        "def test_bad(x, exc):\n"
        "    with pytest.raises(exc):\n"
        "        f(x)\n"
        "def test_good():\n"
        "    assert f(1) == 1\n")
    res = ec.exercised_coverage_problems(
        [{"name": "test_suite", "code": code}], contract)
    assert res["ok"] is True, res["blocking"]
    assert all("Client" not in rec["id"] for rec in res["exports"])


def test_multi_parameter_clause_scopes_bounds_without_false_blockers():
    contract = _contract(
        {"a": "int (not bool)", "b": "int (not bool)",
         "c": "int (not bool)"},
        ["ValueError: a, b and c must be ints (not bool) >= 0 and "
         "c must be an int (not bool) in 0..100"],
        "f(a, b, c)")
    domain = vg.extract_validation_domain(contract["exports"][0])
    assert domain.unparsed == ()
    assert all(not clause.unparsed for clause in domain.rejection_clauses)
    for name in ("a", "b"):
        preds = domain.param(name).predicates
        bounds = {(p.kind, p.get("bound")) for p in preds
                  if p.kind in ("numeric_min", "numeric_max")}
        assert bounds == {("numeric_min", 0.0)}, (name, bounds)
    c_bounds = {(p.kind, p.get("bound"))
                for p in domain.param("c").predicates
                if p.kind in ("numeric_min", "numeric_max")}
    assert c_bounds == {("numeric_min", 0.0), ("numeric_max", 100.0)}

    code = (
        "import pytest\n"
        "from pkg.mod import f\n"
        "@pytest.mark.parametrize('a,b,c', [(-1, 1, 50), (1, -1, 50), "
        "(1, 1, -1), (1, 1, 101)])\n"
        "def test_rejects(a, b, c):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(a, b, c)\n"
        "@pytest.mark.parametrize('a', [0, 1])\n"
        "def test_a(a):\n"
        "    assert f(a, 1, 50) == 0\n"
        "@pytest.mark.parametrize('b', [0, 1])\n"
        "def test_b(b):\n"
        "    assert f(1, b, 50) == 0\n"
        "@pytest.mark.parametrize('c', [0, 1, 99, 100])\n"
        "def test_c(c):\n"
        "    assert f(1, 1, c) == 0\n")
    tests = [{"name": "synthetic_suite", "code": code}]

    grounding = vg.validation_grounding_problems(tests, contract)
    assert grounding["ok"] is True, grounding
    assert grounding["warnings"] == []
    assert grounding["stats"]["grounded"] == 4

    isolation = ni.negative_isolation_problems(tests, contract)
    assert isolation["ok"] is True, isolation["blocking"]
    assert all(item["rule"] != "masked_negative"
               for item in isolation["blocking"])

    partitions = pt.partition_coverage_problems(tests, contract)
    assert partitions["ok"] is True, partitions["blocking"]
    assert all(item["rule"] != "missing_partition_obligation"
               for item in partitions["blocking"])
    assert {item["parameter"] for item in partitions["obligations"]} == {
        "a", "b", "c"}
    for item in partitions["obligations"]:
        if item["parameter"] in ("a", "b"):
            assert [bound["side"] for bound in item["spec"]["bounds"]] == [
                "lower"]
        else:
            assert sorted(bound["side"] for bound in item["spec"]["bounds"]) \
                == ["lower", "upper"]


def test_exercised_raises_arbitrary_helper_lambda_loop_is_linked():
    contract = _contract(
        {"value": "int"}, ["ValueError: invalid value"], "target(value)",
        symbol="target")
    code = (
        "import pytest\n"
        "from pkg.mod import target\n"
        "def _observe(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        return True\n"
        "    except Exception:\n"
        "        return False\n"
        "    return False\n"
        "def test_rejects():\n"
        "    for value in ('bad',):\n"
        "        assert _observe(lambda value=value: target(value))\n")
    res = ec.exercised_coverage_problems(
        [{"name": "test_rejects", "code": code,
          "covers": ["pkg.mod:target",
                     "contract:pkg.mod:target:raises:1"]}], contract)
    assert res["ok"] is True, res["blocking"]
    assert res["blocking"] == []
    assert res["stats"]["raises_exercised"] == 1
    evidence = res["exports"][0]["evidence"]
    assert evidence and all(item["linked"] and item["raises"]
                            for item in evidence)
    assert any("assert" in item["reasons"] and "raises" in item["reasons"]
               and "ValueError" in item["raises_names"]
               for item in evidence)


def test_partition_observes_arbitrary_helper_lambda_negative_rows():
    contract = _contract(
        {"p": "int (not bool) >= 0"}, ["ValueError: invalid p"], "f(p)")
    code = (
        "from pkg.mod import f\n"
        "def _observe(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        return True\n"
        "    return False\n"
        "def test_threshold():\n"
        "    for p in (-1,):\n"
        "        assert _observe(lambda p=p: f(p))\n"
        "    assert f(0) == 0\n"
        "    assert f(1) == 1\n")
    res = pt.partition_coverage_problems(
        [{"name": "test_threshold", "code": code}], contract)
    assert res["ok"] is True, res["blocking"]
    assert res["blocking"] == []
    observations, _stats = pt.extract_observations(
        [{"name": "test_threshold", "code": code}], contract)
    assert any(item["negative"]
               and (item.get("param_values") or {}).get("p") == -1
               for item in observations)


def test_exercised_raises_direct_and_named_function_argument_variants():
    contract = _contract(
        {"value": "int"}, ["ValueError: invalid value"], "target(value)",
        symbol="target")
    direct = (
        "from pkg.mod import target\n"
        "def _watch(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        return True\n"
        "    return False\n"
        "def test_direct():\n"
        "    value = 'bad'\n"
        "    assert _watch(target(value))\n")
    named = (
        "from pkg.mod import target\n"
        "def _watch(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        return True\n"
        "    return False\n"
        "def _invoke():\n"
        "    return target('bad')\n"
        "def test_named():\n"
        "    assert _watch(_invoke)\n")
    for name, code in (("test_direct", direct), ("test_named", named)):
        res = ec.exercised_coverage_problems(
            [{"name": name, "code": code,
              "covers": ["pkg.mod:target",
                         "contract:pkg.mod:target:raises:1"]}], contract)
        assert res["ok"] is True, (name, res["blocking"])
        assert res["blocking"] == []
        assert any(item["linked"] and item["raises"]
                   for item in res["exports"][0]["evidence"])
