"""Neutral synthetic tests for clause-derived partition obligations."""
from __future__ import annotations

import json

from harness.invariant.support import partition_templates as pt
from harness.invariant.support import partition_checks as pc


def _contract(params: dict, signature: str = "f(x)", symbol: str = "f",
              **extra) -> dict:
    entry = {
        "module": "pkg.mod", "symbol": symbol, "kind": "function",
        "signature": signature, "parameters": params, "returns": "int",
        "raises": ["ValueError: invalid input"], "behavior": [],
        "contract_refs": [],
    }
    entry.update(extra)
    return {"exports": [entry]}


def _inv(statement: str, target: str = "pkg.mod:f") -> dict:
    return {"id": "I1", "statement": statement, "target": target,
            "covers": [target.split(":")[-1]]}


def _tests(code: str, name: str = "test_case") -> list[dict]:
    return [{"name": name, "code": code}]


def _by_family(obligations: list[dict], family: str) -> list[dict]:
    return [ob for ob in obligations if ob.get("family") == family]


def test_fixed_format_separator_isolation_positive_and_negative():
    pattern = "[A-Z]{2}-[0-9]{3}"
    contract = _contract(
        {"code": f"str in format `{pattern}`"},
        signature="f(code)", raises=["ValueError: wrong format"])
    obligations = pt.derive_partition_obligations(contract)
    fixed = _by_family(obligations, "fixed_format")
    assert len(fixed) == 1
    ob = fixed[0]
    assert ob["severity"] == "blocking" and ob["hard_blocking"] is True
    assert "[A-Z]{2}" in ob["spec"]["pattern"]
    assert set(ob["spec"]["required_kinds"]) == {
        "wrong_separator_char", "wrong_separator_position"}
    assert ob["families"][0]["family"] == "partition:fixed_format"

    good_code = (
        "import pytest\nfrom pkg.mod import f\n"
        "def test_ok():\n    assert f('AA-111') == 1\n"
        "@pytest.mark.parametrize('code', ['AA:111', 'AA111-'])\n"
        "def test_bad(code):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(code)\n")
    good = _tests(good_code, "test_bad")
    res = pt.partition_coverage_problems(good, contract)
    assert res["ok"] is True, res
    assert res["stats"]["satisfied"] == 1

    only_char = _tests(
        good_code.replace(", 'AA111-'", ""), "test_bad")
    res_char = pt.partition_coverage_problems(only_char, contract)
    assert res_char["ok"] is False
    assert any("wrong separator position" in x["message"]
               for x in res_char["blocking"])

    non_isolating = _tests(
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('code', ['AAAA11', 'AA:1x1'])\n"
        "def test_bad(code):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(code)\n", "test_bad")
    res_bad = pt.partition_coverage_problems(non_isolating, contract)
    assert res_bad["ok"] is False
    message = " ".join(x["message"] for x in res_bad["blocking"])
    assert "wrong separator character" in message
    assert "wrong separator position" in message

    # Direct agreement with future case_coverage delegation surface.
    assert pt.check_partition_family(ob, tests=good, contract=contract) is None
    detail = pt.check_partition_family(
        ob["families"][0], obligation=ob, tests=non_isolating,
        contract=contract)
    assert detail and "wrong separator" in detail

    # Natural-language shape guesses must stay unmodeled/advisory-free.
    for desc in (
        "str value formatted clearly",
        "str of three comma-separated numeric parts",
        "str value described as a fixed shape",
    ):
        assert not _by_family(
            pt.derive_partition_obligations(_contract({"x": desc})),
            "fixed_format"), desc


def test_relation_neighbor_derives_only_stated_boundaries():
    contract = _contract(
        {"items": "list of strings; equality compares elements exactly"},
        signature="f(items)")
    inv = _inv("f(items) deduplicates string elements using exact equality")
    obligations = pt.derive_partition_obligations(
        contract, invariant=inv)
    rel = _by_family(obligations, "relation_neighbor")
    assert len(rel) == 1
    spec = rel[0]["spec"]
    assert spec["boundary_kinds"] == ["exact_equal", "exact_distinct"]
    for axis in ("casefold", "strip", "unicode_normalization",
                 "ascii_vs_non_ascii"):
        assert axis not in spec["boundary_kinds"]
    assert spec["adjacency_required"] is False
    assert rel[0]["severity"] == "warning"
    assert rel[0]["hard_blocking"] is False

    good_code = (
        "from pkg.mod import f\n"
        "def test_same():\n"
        "    assert f(['a', 'a']) == 1\n"
        "def test_distinct():\n"
        "    assert f(['a', 'b']) == 2\n")
    good = _tests(good_code, "test_rel")
    res = pt.partition_coverage_problems(good, contract, invariant=inv)
    assert res["ok"] is True and res["warnings"] == [], res
    assert res["stats"]["satisfied"] == 1

    missing_case = _tests(
        good_code.replace("    assert f(['a', 'a']) == 1\n", ""),
        "test_rel")
    res_missing = pt.partition_coverage_problems(
        missing_case, contract, invariant=inv)
    assert res_missing["ok"] is True  # advisory only
    assert any("exact equal" in x["message"]
               for x in res_missing["warnings"])

    unlinked = _tests(
        "from pkg.mod import f\n"
        "def test_calls():\n"
        "    f(['a', 'a'])\n"
        "    f(['a', 'b'])\n", "test_calls")
    res_unlinked = pt.partition_coverage_problems(
        unlinked, contract, invariant=inv)
    assert res_unlinked["ok"] is True
    assert res_unlinked["stats"]["missing"] == 1

    variants = (
        ("list of strings; case-insensitive equality compares elements",
         "f(items) deduplicates elements ignoring case", "casefold"),
        ("list of strings; comparison trims surrounding whitespace",
         "f(items) deduplicates elements after trimming", "strip"),
        ("list of strings; Unicode normalization before comparison",
         "f(items) deduplicates normalized elements",
         "unicode_normalization"),
        ("list of strings; ASCII-only equality distinguishes non-ASCII "
         "variants",
         "f(items) deduplicates elements treating non-ASCII variants",
         "ascii_vs_non_ascii"),
    )
    for desc, statement, expected in variants:
        variant = _contract({"items": desc}, signature="f(items)")
        v_obs = _by_family(pt.derive_partition_obligations(
            variant, invariant=_inv(statement)), "relation_neighbor")
        assert len(v_obs) == 1, (desc, v_obs)
        axes = {k for k in v_obs[0]["spec"]["boundary_kinds"]
                if k not in ("exact_equal", "exact_distinct")}
        assert axes == {expected}, (desc, axes)

    adj_contract = _contract(
        {"items": "list of ints; adjacent consecutive elements compare "
                  "exactly"}, signature="f(items)")
    adj_inv = _inv("f(items) groups consecutive runs of adjacent elements")
    adj_obs = pt.derive_partition_obligations(
        adj_contract, invariant=adj_inv)
    adj = _by_family(adj_obs, "relation_neighbor")
    assert adj and adj[0]["spec"]["adjacency_required"] is True
    adj_good = _tests(
        "from pkg.mod import f\n"
        "def test_runs():\n"
        "    assert f([1, 1, 2, 3]) == 2\n", "test_runs")
    res_adj_good = pt.partition_coverage_problems(
        adj_good, adj_contract, invariant=adj_inv)
    assert res_adj_good["ok"] is True and res_adj_good["warnings"] == []
    adj_bad = _tests(
        "from pkg.mod import f\n"
        "def test_runs():\n"
        "    assert f([1, 1, 2]) == 1\n", "test_runs")
    adj_res = pt.partition_coverage_problems(
        adj_bad, adj_contract, invariant=adj_inv)
    assert adj_res["ok"] is True
    assert any("non-adjacent" in x["message"]
               for x in adj_res["warnings"])

    # Generic string/pattern phrasing must not look like sequence adjacency.
    regex_contract = _contract({"text": "str value"}, signature="f(text)")
    regex_obs = pt.derive_partition_obligations(
        regex_contract,
        invariant=_inv("f(text) outputs a single run of formatted text "
                       "per pattern"))
    assert not _by_family(regex_obs, "relation_neighbor")

    ambiguous = _contract({"items": "list of strings"},
                          signature="f(items)")
    assert not _by_family(pt.derive_partition_obligations(
        ambiguous, invariant=_inv("f(items) processes strings")),
        "relation_neighbor")


def test_aggregate_cancellation_requires_explicit_semantics():
    statement = (
        "f(entries) sums the values and returns a mapping; the 'acc' key "
        "is retained even when the sum is zero and negative values cancel "
        "positive ones")
    contract = _contract({"entries": "list of int values"},
                         signature="f(entries)", returns="dict")
    inv = _inv(statement)
    obligations = pt.derive_partition_obligations(contract, invariant=inv)
    agg = _by_family(obligations, "aggregate_cancellation")
    assert len(agg) == 1
    assert agg[0]["severity"] == "warning"
    assert agg[0]["hard_blocking"] is False
    assert agg[0]["spec"]["result_key"] == "acc"
    assert agg[0]["spec"]["require_mixed_sign_zero"] is True

    good = _tests(
        "from pkg.mod import f\n"
        "def test_zero():\n"
        "    result = f([5, -5])\n"
        "    assert result['acc'] == 0\n", "test_zero")
    res = pt.partition_coverage_problems(good, contract, invariant=inv)
    assert res["ok"] is True and res["stats"]["satisfied"] == 1, res

    for code, needle in (
        ("from pkg.mod import f\ndef test_zero():\n"
         "    result = f([2, 3])\n    assert result['acc'] == 5\n",
         "mixed-sign zero-sum"),
        ("from pkg.mod import f\ndef test_zero():\n"
         "    result = f([5, -2])\n    assert result['acc'] == 3\n",
         "mixed-sign zero-sum"),
        ("from pkg.mod import f\ndef test_zero():\n"
         "    f([5, -5])\n", "linked assertion"),
        ("from pkg.mod import f\ndef test_zero():\n"
         "    result = f([5, -5])\n    assert result == 0\n",
         "result key 'acc'"),
    ):
        bad = _tests(code, "test_zero")
        res_bad = pt.partition_coverage_problems(
            bad, contract, invariant=inv)
        assert res_bad["ok"] is True, code
        assert any(needle in x["message"]
                   for x in res_bad["warnings"]), res_bad["warnings"]

    stated = _contract({"entries": "list of int values"},
                       signature="f(entries)", returns="dict")
    stated_inv = _inv(
        "f(entries) returns the total; an empty group has total 0 and "
        "negative-only groups retain the total")
    stated_obs = _by_family(
        pt.derive_partition_obligations(stated, invariant=stated_inv),
        "aggregate_cancellation")
    assert stated_obs[0]["spec"]["requires_empty"] is True
    assert stated_obs[0]["spec"]["requires_negative_only"] is True
    all_groups = _tests(
        "from pkg.mod import f\n"
        "def test_groups():\n"
        "    assert f([]) == {'total': 0}\n"
        "    assert f([-2, -3]) == {'total': -5}\n"
        "    result = f([5, -5])\n"
        "    assert result == {'total': 0}\n", "test_groups")
    res_groups = pt.partition_coverage_problems(
        all_groups, stated, invariant=stated_inv)
    assert res_groups["ok"] is True, res_groups
    only_mixed = _tests(
        "from pkg.mod import f\ndef test_zero():\n"
        "    assert f([5, -5]) == {'total': 0}\n", "test_zero")
    res_partial = pt.partition_coverage_problems(
        only_mixed, stated, invariant=stated_inv)
    partial_msg = " ".join(x["message"] for x in res_partial["warnings"])
    assert "empty-group" in partial_msg and "negative-only" in partial_msg

    # Generic aggregation clauses must not invent mixed-sign cancellation.
    generic = _contract({"entries": "list of int values"},
                        signature="f(entries)")
    generic_inv = _inv("f(entries) sums the values and returns the total")
    generic_agg = _by_family(
        pt.derive_partition_obligations(generic, invariant=generic_inv),
        "aggregate_cancellation")
    assert generic_agg
    for ob in generic_agg:
        assert ob["spec"]["require_mixed_sign_zero"] is False
        assert ob["spec"]["require_zero_sum"] is False
        assert "mixed-sign" not in ob["requirement"]
    generic_good = _tests(
        "from pkg.mod import f\ndef test_total():\n"
        "    result = f([2, 3])\n    assert result == 5\n", "test_total")
    res_generic = pt.partition_coverage_problems(
        generic_good, generic, invariant=generic_inv)
    assert res_generic["ok"] is True
    assert not any("mixed-sign" in x["message"]
                   for x in res_generic["warnings"])
    generic_missing = _tests(
        "from pkg.mod import f\ndef test_total():\n"
        "    f([2, 3])\n", "test_total")
    res_generic_missing = pt.partition_coverage_problems(
        generic_missing, generic, invariant=generic_inv)
    assert any("non-empty aggregation" in x["message"]
               for x in res_generic_missing["warnings"])
    assert not any("mixed-sign" in x["message"]
                   for x in res_generic_missing["warnings"])

    # Renamed/paraphrased explicit cancellation keeps the same semantics.
    renamed_contract = _contract(
        {"values": "list of int values"}, signature="combine(values)",
        symbol="combine")
    renamed = _by_family(pt.derive_partition_obligations(
        renamed_contract,
        invariant=_inv(
            "combine(values) aggregates entries; opposite-signed entries "
            "cancel and the 'out' key is preserved",
            "pkg.mod:combine")), "aggregate_cancellation")
    assert renamed and renamed[0]["parameter"] == "values"
    assert renamed[0]["spec"]["require_mixed_sign_zero"] is True
    assert renamed[0]["spec"]["result_key"] == "out"

    scalar = _contract({"x": "int"}, signature="f(x)")
    assert not _by_family(
        pt.derive_partition_obligations(
            scalar,
            invariant=_inv(
                "f(x) sums the values and negative values cancel positive "
                "ones")),
        "aggregate_cancellation")

    ambiguous = _contract({"entries": "list of int values"},
                          signature="f(entries)")
    assert not _by_family(pt.derive_partition_obligations(
        ambiguous, invariant=_inv("f(entries) returns values for entries")),
        "aggregate_cancellation")


def test_graph_order_generic_pair_graph_and_explicit_fanin():
    statement = (
        "f(pairs) returns an ordering where each pair (a, b) means a "
        "precedes b and dependencies are ordered before dependents")
    contract = _contract(
        {"pairs": "list or tuple of (a, b) pairs with str endpoints"},
        signature="f(pairs)")
    inv = _inv(statement)
    graph = _by_family(
        pt.derive_partition_obligations(contract, invariant=inv),
        "graph_order")
    assert len(graph) == 1
    assert graph[0]["severity"] == "warning"
    assert graph[0]["hard_blocking"] is False
    assert graph[0]["spec"]["require_multiple_predecessors"] is False
    assert "fanin_min" not in graph[0]["spec"]
    assert "two converging" not in graph[0]["requirement"]

    chain = _tests(
        "from pkg.mod import f\n"
        "def test_order():\n"
        "    edges = [('a', 'b'), ('b', 'c')]\n"
        "    result = f(edges)\n"
        "    assert result.index('a') < result.index('b')\n", "test_order")
    res_chain = pt.partition_coverage_problems(chain, contract, invariant=inv)
    assert res_chain["ok"] is True and res_chain["warnings"] == [], \
        res_chain["warnings"]

    good = _tests(
        "from pkg.mod import f\n"
        "def test_order():\n"
        "    edges = [('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd')]\n"
        "    result = f(edges)\n"
        "    assert result.index('a') < result.index('b')\n", "test_order")
    res = pt.partition_coverage_problems(good, contract, invariant=inv)
    assert res["ok"] is True and res["stats"]["satisfied"] == 1, res

    literal_assert = _tests(
        "from pkg.mod import f\n"
        "def test_order():\n"
        "    edges = [('a', 'b'), ('b', 'c')]\n"
        "    assert f(edges) == ['a', 'b', 'c']\n", "test_order")
    assert pt.partition_coverage_problems(
        literal_assert, contract, invariant=inv)["ok"] is True

    weak_assert = _tests(
        "from pkg.mod import f\n"
        "def test_order():\n"
        "    edges = [('a', 'b'), ('b', 'c')]\n"
        "    result = f(edges)\n"
        "    assert isinstance(result, list)\n", "test_order")
    res_weak = pt.partition_coverage_problems(
        weak_assert, contract, invariant=inv)
    assert res_weak["ok"] is True
    assert any("ordering assertion" in x["message"]
               for x in res_weak["warnings"])

    no_assert = _tests(
        "from pkg.mod import f\n"
        "def test_order():\n"
        "    f([('a', 'b'), ('b', 'c')])\n", "test_order")
    res_no = pt.partition_coverage_problems(no_assert, contract, invariant=inv)
    assert res_no["ok"] is True
    assert any("ordering assertion" in x["message"]
               for x in res_no["warnings"])

    multi_statement = (
        "f(pairs) returns an ordering where each pair (a, b) means a "
        "precedes b; converging predecessors with multiple dependencies "
        "are ordered before dependents")
    multi_inv = _inv(multi_statement)
    multi = _by_family(
        pt.derive_partition_obligations(contract, invariant=multi_inv),
        "graph_order")
    assert multi[0]["spec"]["require_multiple_predecessors"] is True
    assert multi[0]["spec"]["fanin_min"] == 2
    multi_missing = pt.partition_coverage_problems(
        chain, contract, invariant=multi_inv)
    assert multi_missing["warnings"]
    assert any("converging" in x["message"]
               for x in multi_missing["warnings"])
    assert pt.partition_coverage_problems(
        good, contract, invariant=multi_inv)["warnings"] == []

    cycle_statement = (
        "f(pairs) returns a dependency ordering where each pair (a, b) "
        "means a precedes b; a cycle raises ValueError")
    cycle_inv = _inv(cycle_statement)
    cycle_spec = _by_family(pt.derive_partition_obligations(
        contract, invariant=cycle_inv), "graph_order")[0]
    assert cycle_spec["spec"]["require_cycle_negative"] is True
    cycle_good = _tests(
        "import pytest\nfrom pkg.mod import f\n"
        "def test_order():\n"
        "    edges = [('a', 'b'), ('b', 'c')]\n"
        "    result = f(edges)\n"
        "    assert result.index('a') < result.index('b')\n"
        "def test_cycle():\n"
        "    with pytest.raises(ValueError):\n"
        "        f([('a', 'b'), ('b', 'a')])\n", "test_order")
    assert pt.partition_coverage_problems(
        cycle_good, contract, invariant=cycle_inv)["warnings"] == []

    renamed = _by_family(pt.derive_partition_obligations(
        _contract({"links": "list of (left, right) pairs with str endpoints"},
                  signature="arrange(links)", symbol="arrange"),
        invariant=_inv(
            "arrange(links) returns an ordering where each pair "
            "(left, right) means left precedes right",
            "pkg.mod:arrange")), "graph_order")
    assert renamed and renamed[0]["parameter"] == "links"
    assert renamed[0]["spec"]["require_multiple_predecessors"] is False

    ambiguous = _contract(
        {"pairs": "list or tuple of (a, b) pairs with str endpoints"},
        signature="f(pairs)")
    assert not _by_family(pt.derive_partition_obligations(
        ambiguous, invariant=_inv("f(pairs) returns a result")),
        "graph_order")
    named = _contract({"pairs": "list of pairs"},
                      signature="topological_order(pairs)",
                      symbol="topological_order")
    assert not _by_family(pt.derive_partition_obligations(
        named, invariant=_inv("topological_order(pairs) returns a list",
                              "pkg.mod:topological_order")),
        "graph_order")
    plain_pairs = _contract(
        {"pairs": "list of ordered pairs of str endpoints"},
        signature="f(pairs)")
    assert not _by_family(pt.derive_partition_obligations(
        plain_pairs, invariant=_inv("f(pairs) returns a list")),
        "graph_order")
    string_returns_tuples = _contract(
        {"text": "input string; must be a str"},
        signature="f(text)", returns="list of (character, count) tuples")
    assert not _by_family(pt.derive_partition_obligations(
        string_returns_tuples,
        invariant=_inv(
            "f(text) returns a list of (character, count) tuples "
            "in first-seen order")),
        "graph_order")
    scalar = _contract({"x": "int"}, signature="f(x)")
    assert not _by_family(pt.derive_partition_obligations(
        scalar,
        invariant=_inv(
            "f(x) orders pairs (a, b) so a precedes b before dependents")),
        "graph_order")


def test_numeric_threshold_categories_accept_range_values_not_exact_neighbor():
    contract = _contract({"x": "int (not bool) >= 1"},
                         signature="f(x)", raises=["ValueError: invalid x"])
    inv = _inv("f(x) requires int x >= 1 otherwise raises ValueError")
    obs = [
        {"symbol": "pkg.mod:f", "param_values": {"x": 0}, "negative": True,
         "linked_assertions": [1], "entry": contract["exports"][0]},
        {"symbol": "pkg.mod:f", "param_values": {"x": 1}, "negative": False,
         "linked_assertions": [1], "entry": contract["exports"][0]},
        {"symbol": "pkg.mod:f", "param_values": {"x": 42}, "negative": False,
         "linked_assertions": [1], "entry": contract["exports"][0]},
    ]
    obligations = _by_family(
        pt.derive_partition_obligations(contract, invariant=inv),
        "numeric_threshold")
    assert obligations
    for ob in obligations:
        assert pt.check_partition_family(ob, obs) is None
    assert pt.partition_coverage_problems(
        _tests("from pkg.mod import f\n"
               "def test_ok():\n"
               "    assert f(1) == 1\n"), contract, invariant=inv)["ok"] is False


def test_numeric_threshold_bounds_and_transition():
    contract = _contract({"x": "int (not bool) >= 1"})
    inv = _inv("f(x) requires int x >= 1 otherwise raises ValueError")
    numeric = _by_family(
        pt.derive_partition_obligations(contract, invariant=inv),
        "numeric_threshold")
    assert len(numeric) == 1
    assert numeric[0]["severity"] == "blocking"
    cats = numeric[0]["spec"]["bounds"][0]["categories"]
    assert [(c["name"], c["value"]) for c in cats] == [
        ("below", 0), ("at", 1), ("above", 2)]

    good = _tests(
        "import pytest\nfrom pkg.mod import f\n"
        "def test_bounds():\n"
        "    with pytest.raises(ValueError):\n"
        "        f(0)\n"
        "    assert f(1) == 1\n"
        "    assert f(2) == 2\n", "test_bounds")
    res = pt.partition_coverage_problems(good, contract, invariant=inv)
    assert res["ok"] is True and res["stats"]["satisfied"] == 1, res

    missing_above = _tests(
        "import pytest\nfrom pkg.mod import f\n"
        "def test_bounds():\n"
        "    with pytest.raises(ValueError):\n"
        "        f(0)\n"
        "    assert f(1) == 1\n", "test_bounds")
    res_above = pt.partition_coverage_problems(
        missing_above, contract, invariant=inv)
    assert res_above["ok"] is False
    assert any("above value 2" in x["message"]
               for x in res_above["blocking"])

    below_positive = _tests(
        "from pkg.mod import f\n"
        "def test_bounds():\n"
        "    assert f(0) == 0\n"
        "    assert f(1) == 1\n"
        "    assert f(2) == 2\n", "test_bounds")
    res_pos = pt.partition_coverage_problems(
        below_positive, contract, invariant=inv)
    assert res_pos["ok"] is False
    assert any("negative-context below value 0" in x["message"]
               for x in res_pos["blocking"])

    upper = _contract({"x": "int (not bool) <= 5"})
    upper_inv = _inv("f(x) requires int x <= 5 otherwise raises ValueError")
    upper_good = _tests(
        "import pytest\nfrom pkg.mod import f\n"
        "def test_bounds():\n"
        "    assert f(4) == 4\n"
        "    assert f(5) == 5\n"
        "    with pytest.raises(ValueError):\n"
        "        f(6)\n", "test_bounds")
    upper_res = pt.partition_coverage_problems(
        upper_good, upper, invariant=upper_inv)
    assert upper_res["ok"] is True, upper_res

    ambiguous = _contract({"x": "int value"})
    assert not _by_family(pt.derive_partition_obligations(
        ambiguous, invariant=_inv("f(x) returns a value")),
        "numeric_threshold")
    named = _contract({"x": "int value"}, signature="bounded_f(x)",
                      symbol="bounded_f")
    assert not _by_family(pt.derive_partition_obligations(
        named, invariant=_inv("bounded_f(x) returns an int",
                              "pkg.mod:bounded_f")),
        "numeric_threshold")
    # Non-numeric descriptors must not inherit numeric bounds from prose.
    for desc in ("str value", "list of ints", "label text"):
        non_numeric = _contract({"x": desc}, signature="f(x)")
        assert not _by_family(pt.derive_partition_obligations(
            non_numeric,
            invariant=_inv(
                "f(x) requires int x >= 1 otherwise raises ValueError")),
            "numeric_threshold"), desc

    # Multi-export invariant clauses must not leak predicates between exports.
    multi_contract = {"exports": [
        {"module": "pkg.mod", "symbol": "f", "kind": "function",
         "signature": "f(x)", "parameters": {"x": "int"},
         "returns": "int", "raises": ["ValueError: invalid x"],
         "behavior": [], "contract_refs": []},
        {"module": "pkg.mod", "symbol": "g", "kind": "function",
         "signature": "g(y)", "parameters": {"y": "int"},
         "returns": "int", "raises": [], "behavior": [],
         "contract_refs": []},
    ]}
    multi_inv = {
        "id": "I1", "target": "pkg.mod:f", "covers": ["f", "g"],
        "statement": ("f(x) requires int x >= 1 otherwise raises ValueError; "
                      "g(y) returns y"),
    }
    multi_obs = pt.derive_partition_obligations(
        multi_contract, invariant=multi_inv)
    assert any(ob["symbol"] == "pkg.mod:f"
               for ob in _by_family(multi_obs, "numeric_threshold"))
    assert not any(ob["symbol"] == "pkg.mod:g"
                   for ob in _by_family(multi_obs, "numeric_threshold"))

    trans_contract = _contract(
        {"x": "int count"}, raises=[], signature="f(x)")
    trans_inv = _inv(
        "f(x) increments count; when count reaches 3 it resets to 0")
    trans_obs = pt.derive_partition_obligations(
        trans_contract, invariant=trans_inv)
    trans = _by_family(trans_obs, "threshold_transition")
    assert len(trans) == 1
    assert trans[0]["severity"] == "warning"
    assert trans[0]["hard_blocking"] is False
    assert trans[0]["spec"]["bound"] == 3
    trans_good = _tests(
        "from pkg.mod import f\n"
        "def test_transition():\n"
        "    assert f(2) == 3\n"
        "    assert f(3) == 0\n"
        "    assert f(4) == 1\n", "test_transition")
    res_trans = pt.partition_coverage_problems(
        trans_good, trans_contract, invariant=trans_inv)
    assert res_trans["ok"] is True and res_trans["warnings"] == [], res_trans
    trans_missing = _tests(
        "from pkg.mod import f\n"
        "def test_transition():\n"
        "    assert f(2) == 3\n"
        "    assert f(3) == 0\n", "test_transition")
    res_trans_missing = pt.partition_coverage_problems(
        trans_missing, trans_contract, invariant=trans_inv)
    assert res_trans_missing["ok"] is True
    assert any("above value 4" in x["message"]
               for x in res_trans_missing["warnings"])
    trans_ambig = _contract({"x": "int count"}, raises=[])
    assert not _by_family(pt.derive_partition_obligations(
        trans_ambig, invariant=_inv("f(x) handles capacity state")),
        "threshold_transition")
    trans_named = _contract({"x": "int count"}, raises=[],
                            signature="reset_at_capacity(x)",
                            symbol="reset_at_capacity")
    assert not _by_family(pt.derive_partition_obligations(
        trans_named, invariant=_inv(
            "reset_at_capacity(x) returns a count",
            "pkg.mod:reset_at_capacity")),
        "threshold_transition")
    trans_non_numeric = _contract({"x": "str state"}, raises=[])
    assert not _by_family(pt.derive_partition_obligations(
        trans_non_numeric,
        invariant=_inv("f(x) increments count; when count reaches 3 it "
                       "resets to 0")),
        "threshold_transition")


def test_unrelated_simple_tests_produce_no_partition_obligations():
    for contract in (
        _contract({"x": "int"}, raises=[]),
        _contract({"x": "str"}, raises=[]),
    ):
        assert pt.derive_partition_obligations(
            contract, invariant=_inv("f(x) returns x")) == []
        res = pt.partition_coverage_problems(
            _tests("from pkg.mod import f\n"
                   "def test_ok():\n"
                   "    assert f(1) == 1\n", "test_ok"),
            contract, invariant=_inv("f(x) returns x"))
        assert res["ok"] is True
        assert res["obligations"] == []
        assert res["blocking"] == [] and res["warnings"] == []
        assert res["stats"]["obligations"] == 0


def test_adjacent_pairs_handles_mixed_and_multichar_values():
    for values in (
        [12, "a"],
        [12, "a", "ab", 3.5, None, True, "7"],
        [None, {"a": 1}, b"x", [1]],
    ):
        adj, sep = pc._adjacent_pairs(values)
        assert isinstance(adj, bool) and isinstance(sep, bool)
    assert pc._adjacent_pairs(["ab", "cd"]) == (True, True)


def test_caps_determinism_features_and_card():
    names = [f"p{i}" for i in range(30)]
    params = {name: "int (not bool) >= 1" for name in names}
    contract = _contract(params, signature=f"f({', '.join(names)})")
    first = pt.derive_partition_obligations(contract)
    second = pt.derive_partition_obligations(contract)
    assert len(first) == pt.MAX_OBLIGATIONS
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True)
    ids = [ob["id"] for ob in first]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids)
    capped = pt.derive_partition_obligations(contract, max_items=3)
    assert [ob["id"] for ob in capped] == ids[:3]

    disabled = pt.partition_coverage_problems(
        [], contract, features={"partition_coverage": False})
    assert disabled["ok"] is True and disabled["obligations"] == []
    assert disabled["stats"]["disabled"] is True
    limited = pt.partition_coverage_problems(
        [], contract, features={"partition_max_obligations": 2})
    assert len(limited["obligations"]) == 2

    card = pt.render_partition_card(first)
    assert "PARTITION COVERAGE OBLIGATIONS" in card
    for oid in ids:
        assert oid in card
    tiny = pt.render_partition_card(first, max_chars=120)
    assert len(tiny) <= 120
    assert tiny == pt.render_partition_card(first, max_chars=120)

    many_rows = ", ".join(str(i) for i in range(150))
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        f"@pytest.mark.parametrize('p0', [{many_rows}])\n"
        "def test_many(p0):\n"
        "    assert f(p0) == p0\n")
    bounded = pt.partition_coverage_problems(
        _tests(code, "test_many"), contract)
    assert bounded["stats"]["rows_truncated"] is True
    assert bounded["stats"]["observations"] <= 400
    assert bounded["stats"]["tests_parsed"] == 1
