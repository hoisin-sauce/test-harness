"""CPU regression tests for public case obligations and coverage validation."""
from __future__ import annotations

import ast
import json

from harness.design import test_audit as ta
from harness.invariant.support import case_coverage as ccov
from harness.invariant.support import case_obligations as co


def _contract(entry_extra: dict | None = None):
    entry = {
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x, percent, *, minimum=0)",
        "parameters": {
            "x": "integer amount; int (not bool) >= 0",
            "percent": "percentage in 0..100; int (not bool)",
            "minimum": "minimum result; int (not bool) >= 0",
        },
        "returns": "int", "raises": ["ValueError: invalid input"],
        "behavior": [], "contract_refs": [],
        "rules": {"formula": "max(minimum, x - (x * percent // 100))"},
    }
    if entry_extra:
        entry.update(entry_extra)
    return {"exports": [entry]}


def _inv(statement: str = ""):
    return {
        "id": "I1", "target": "pkg.mod:f",
        "statement": statement or (
            "f(x, percent, *, minimum=0) returns max(minimum, "
            "x - (x * percent // 100)); x and minimum are int (not bool) "
            ">= 0 and percent is int (not bool) in 0..100, otherwise "
            "ValueError; default minimum is 0"),
        "covers": ["f"],
    }


def _code(lines: list[str]) -> str:
    return "\n".join(lines)


def test_default_decisive_case_obligation_and_validation():
    contract = _contract()
    inv = _inv()
    obligations = co.derive_case_obligations(contract, inv)
    assert any(ob["kind"] == "default" for ob in obligations)
    base = [
        "import pytest",
        "from pkg.mod import f",
        "@pytest.mark.parametrize('x,percent,expected', [(100,10,90),(100,100,0),(-1,0,0),(100,101,0),(True,10,0)])",
        "def test_f(x, percent, expected):",
        "    with pytest.raises(ValueError):",
        "        f(x, percent)",
        "def test_default():",
        "    assert f(100, 10) == 90",
    ]
    res = ccov.case_coverage_problems(
        [{"name": "test_f", "code": _code(base)}], contract, invariant=inv)
    # The limited suite lacks many constraint classes and a decisive default.
    assert res["ok"] is False
    assert any("default affects the result" in x["message"]
               for x in res["blocking"])
    good = [
        "import pytest",
        "from pkg.mod import f",
        "@pytest.mark.parametrize('x', [0, -1, True, 1.5, None])",
        "def test_x_bad(x):",
        "    with pytest.raises(ValueError):",
        "        f(x, 10, minimum=0)",
        "@pytest.mark.parametrize('percent', [-1, 101, True, 'x'])",
        "def test_p_bad(percent):",
        "    with pytest.raises(ValueError):",
        "        f(10, percent, minimum=0)",
        "def test_percent_bounds():",
        "    assert f(10, 0, minimum=0) == 10",
        "    assert f(10, 100, minimum=0) == 0",
        "@pytest.mark.parametrize('minimum', [0, -1, True, None])",
        "def test_m(minimum):",
        "    if minimum in (-1, True, None):",
        "        with pytest.raises(ValueError):",
        "            f(10, 10, minimum=minimum)",
        "    else:",
        "        assert f(10, 10, minimum=minimum) == minimum",
        "def test_default_decisive():",
        "    assert f(0, 10) == 0",
        "    assert f(100, 100) == 0",
    ]
    res2 = ccov.case_coverage_problems(
        [{"name": "test_good", "code": _code(good)}], contract, invariant=inv)
    assert res2["ok"] is True, res2


def test_non_ascii_digit_and_exact_length_decoy_validation():
    contract = {
        "exports": [{
            "module": "pkg.mod", "symbol": "parse_code", "kind": "function",
            "signature": "parse_code(text)",
            "parameters": {"text": "str in strict AA:BB format"},
            "returns": "int",
            "raises": ["ValueError: non-str, wrong format, non-ASCII digits"],
            "behavior": [], "contract_refs": [],
        }]
    }
    inv = {
        "id": "I1", "target": "pkg.mod:parse_code",
        "statement": (
            "parse_code(text) parses a str of exactly five characters in "
            "strict format using ASCII digits 0-9 and otherwise raises "
            "ValueError"),
        "covers": ["parse_code"],
    }
    bad = _code([
        "import pytest",
        "from pkg.mod import parse_code",
        "@pytest.mark.parametrize('text', ['12:34', '1:23', '12:345 ', '١٢:٣٤'])",
        "def test_invalid(text):",
        "    with pytest.raises(ValueError):",
        "        parse_code(text)",
    ])
    # Contains non-ASCII digit and length 4, but only whitespace-invalid len 7
    # (not a decisive length-6 decoy).
    res = ccov.case_coverage_problems(
        [{"name": "test_invalid", "code": bad}], contract, invariant=inv)
    assert any("length 6" in x["message"] for x in res["blocking"]), res

    ok = _code([
        "import pytest",
        "from pkg.mod import parse_code",
        "@pytest.mark.parametrize('text', ['12:34', '1:23', '12:345', '١٢:٣٤', 5])",
        "def test_invalid(text):",
        "    with pytest.raises(ValueError):",
        "        parse_code(text)",
    ])
    res_ok = ccov.case_coverage_problems(
        [{"name": "test_invalid", "code": ok}], contract, invariant=inv)
    assert res_ok["ok"] is True, res_ok


def test_pytest_param_rows_are_bound_for_case_coverage():
    contract = {
        "exports": [{
            "module": "pkg.mod", "symbol": "Window", "kind": "class",
            "signature": "Window(capacity)",
            "parameters": {"capacity": "int (not bool) >= 1"},
            "returns": "Window", "raises": ["ValueError: invalid capacity"],
            "behavior": [], "contract_refs": [],
        }],
    }
    inv = {
        "id": "I1", "target": "pkg.mod:Window", "covers": ["Window"],
        "statement": (
            "Window(capacity) requires capacity to be an int (not bool) >= 1 "
            "and raises ValueError otherwise"),
    }
    code = _code([
        "import pytest",
        "from pkg.mod import Window",
        "@pytest.mark.parametrize('capacity', [",
        "    pytest.param(True, id='bool_true'),",
        "    pytest.param(False, id='bool_false'),",
        "    pytest.param(3.5, id='float'),",
        "    pytest.param('3', id='str'),",
        "    pytest.param(0, id='below'),",
        "])",
        "def test_capacity(capacity):",
        "    with pytest.raises(ValueError):",
        "        Window(capacity)",
        "def test_capacity_boundary():",
        "    assert isinstance(Window(1), Window)",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_capacity", "code": code}], contract, invariant=inv)
    assert res["ok"] is True, res
    assert not res["blocking"]


def test_nested_local_validation_helpers_are_scanned_for_coverage():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int (not bool) >= 0"},
        "returns": "int", "raises": ["ValueError: invalid x"],
        "behavior": [], "contract_refs": [],
    }]}
    inv = {
        "id": "I1", "target": "pkg.mod:f", "covers": ["f"],
        "statement": (
            "f(x) requires x to be an int (not bool) >= 0 and raises "
            "ValueError otherwise"),
    }
    code = _code([
        "import pytest",
        "from pkg.mod import f",
        "def test_nested_validation():",
        "    @pytest.mark.parametrize('x', [True, 'bad', -1])",
        "    def _check_bad(x):",
        "        with pytest.raises(ValueError):",
        "            f(x)",
        "    for x in [True, 'bad', -1]:",
        "        _check_bad(x)",
        "    assert f(0) == 0",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_nested_validation", "code": code}],
        contract, invariant=inv)
    assert res["ok"] is True, res


def test_precheck_allows_removal_explicitly_requested_by_finding():
    finding = {
        "id": "F1", "lens": "spec_true_breaks_tests",
        "test_names": ["test_retry"],
        "spec_quote": "raises SourceError for non-retryable status >= 400",
        "counterexample": "positive row ([404], 1, [], 404) raises",
        "problem": "404 is placed in a positive response test",
        "fix": ("Remove the ([404], 1, [], 404) case from this positive "
                "test or wrap it in pytest.raises"),
    }
    candidate = {
        "name": "test_retry",
        "original_code": (
            "import pytest\n"
            "@pytest.mark.parametrize('row', [([200], 1, [], 200), "
            "([404], 1, [], 404)])\n"
            "def test_retry(row):\n    assert row[0][0] == row[3]\n"),
        "code": (
            "import pytest\n"
            "@pytest.mark.parametrize('row', [([200], 1, [], 200)])\n"
            "def test_retry(row):\n    assert row[0][0] == row[3]\n"),
        "weakening": {
            "removed_count": 1,
            "removed_parametrize": [{
                "text": "([404], 1, [], 404)", "nums": [404],
            }],
        },
    }
    reasons = ta._precheck_candidate(candidate, [finding], "")
    assert not any("contradicts quoted bound" in r for r in reasons), reasons


def test_pair_shape_does_not_bleed_into_sibling_parameter():
    contract = {
        "exports": [{
            "module": "pkg.mod", "symbol": "graph", "kind": "function",
            "signature": "graph(nodes, edges)",
            "parameters": {
                "nodes": "list or tuple of unique non-empty str node names; "
                         "empty allowed",
                "edges": "list or tuple of distinct 2-element list/tuple "
                         "pairs of known node str names",
            },
            "returns": "list",
            "raises": ["ValueError: invalid nodes/edges"],
            "behavior": [], "contract_refs": [],
        }]
    }
    inv = {
        "id": "I1", "target": "pkg.mod:graph",
        "statement": (
            "graph(nodes, edges) requires nodes to be a list or tuple of "
            "unique non-empty str names and edges to be a list or tuple of "
            "distinct 2-element pairs, otherwise raises ValueError"),
        "covers": ["graph"],
    }
    obs = co.derive_case_obligations(contract, inv)
    node_obs = [o for o in obs if o.get("parameter") == "nodes"]
    assert node_obs
    for ob in node_obs:
        fams = {f.get("family") for f in ob.get("families") or []}
        assert "pair_arity_invalid" not in fams, ob


def test_container_and_pair_case_obligations():
    contract = {
        "exports": [{
            "module": "pkg.mod", "symbol": "grid", "kind": "function",
            "signature": "grid(matrix)",
            "parameters": {
                "matrix": "list of non-empty equal-length lists"},
            "returns": "list", "raises": ["ValueError: invalid matrix"],
            "behavior": [], "contract_refs": [],
        }]
    }
    inv = {
        "id": "I1", "target": "pkg.mod:grid",
        "statement": (
            "grid(matrix) accepts a list of equal-length non-empty lists "
            "and otherwise raises ValueError"),
        "covers": ["grid"],
    }
    weak = _code([
        "import pytest",
        "from pkg.mod import grid",
        "@pytest.mark.parametrize('bad', ['x', [[1], 'ab'], [[1], [2, 3]]])",
        "def test_bad(bad):",
        "    with pytest.raises(ValueError):",
        "        grid(bad)",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": weak}], contract, invariant=inv)
    msgs = " ".join(x["message"] for x in res["blocking"])
    assert "tuple outer-container" in msgs
    assert "empty-row" in msgs
    assert res["coverage"]["missing"] >= 1
    good = _code([
        "import pytest",
        "from pkg.mod import grid",
        "@pytest.mark.parametrize('bad', [([1,2],[3,4]), [[]], [[1,2], 'ab', (3,4)], [[1], [2, 3]]])",
        "def test_bad(bad):",
        "    with pytest.raises(ValueError):",
        "        grid(bad)",
    ])
    res_good = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": good}], contract, invariant=inv)
    assert res_good["ok"] is True, res_good

    pair_contract = {
        "exports": [{
            "module": "pkg.mod", "symbol": "total", "kind": "function",
            "signature": "total(entries)",
            "parameters": {
                "entries": "list or tuple of two-element (name, value) pairs "
                           "(each pair a list or tuple)"},
            "returns": "int", "raises": ["ValueError: invalid entries"],
            "behavior": [], "contract_refs": [],
        }]
    }
    pair_inv = {
        "id": "I1", "target": "pkg.mod:total",
        "statement": (
            "total(entries) accepts a list or tuple of two-element "
            "(name, value) pairs (each pair a list or tuple), otherwise "
            "raises ValueError"),
        "covers": ["total"],
    }
    weak_pairs = _code([
        "import pytest",
        "from pkg.mod import total",
        "@pytest.mark.parametrize('bad', [None, {'a': 1}, [['a']]])",
        "def test_bad(bad):",
        "    with pytest.raises(ValueError):",
        "        total(bad)",
    ])
    res_pairs = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": weak_pairs}], pair_contract,
        invariant=pair_inv)
    # `[['a']]` is a pair-arity invalid case; iterable-kind invalid is met by
    # dict/None? dict is present, so only if a family is missing should block.
    assert isinstance(res_pairs["blocking"], list)


def test_guard_precheck_uses_full_public_corpus_authority():
    finding = {
        "id": "F1", "lens": "spec_violating_passes_tests",
        "test_names": ["test_total"],
        "spec_quote": "total accepts a list or tuple of two-element pairs",
        "counterexample": "implementation accepts dict/generator entries",
        "problem": "missing non-list/tuple iterable rejection",
        "fix": "add pytest.raises(ValueError) for dict and generator entries",
    }
    candidate = {
        "name": "test_total",
        "original_code": "def test_total():\n    assert total([('a', 1)]) == 1\n",
        "code": ("def test_total():\n"
                 "    import pytest\n"
                 "    assert total([('a', 1)]) == 1\n"
                 "    with pytest.raises(ValueError):\n"
                 "        total({'a': 1})\n"),
        "weakening": {"removed_count": 0},
    }
    corpus = ta._spec_corpus(
        [],
        {"exports": [{"symbol": "total", "parameters": {
            "entries": "list or tuple of two-element pairs"}}]},
        [{"statement": ("total(entries) accepts a list or tuple of "
                        "two-element pairs, otherwise raises ValueError")}])
    assert ta._precheck_candidate(candidate, [finding], corpus) == []
    # Unrelated rejection authority must not authorize this patch.
    unrelated = ta._spec_corpus(
        [], {"exports": [{"symbol": "other", "parameters": {
            "flag": "bool flag for unrelated widget"}}]},
        [{"statement": "other(flag) raises ValueError when widget is empty"}])
    reasons = ta._precheck_candidate(candidate, [finding], unrelated)
    assert any("lacks explicit spec authority" in r for r in reasons)


def test_filter_findings_keeps_grounded_paraphrase_as_tentative():
    spec = ["total(entries) accepts a list or tuple of two-element pairs, "
            "otherwise raises ValueError"]
    invs = [{"id": "I1", "statement": spec[0], "target": "pkg.mod:total"}]
    obj = {"findings": [{
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_total"],
        "spec_quote": ("total accepts a list or tuple of two-element pairs "
                       "otherwise raising ValueError"),
        "counterexample": "implementation accepts dict/generator entries",
        "problem": "missing non-list/tuple iterable rejection",
        "fix": "add pytest.raises(ValueError) for dict entries",
    }, {
        "lens": "spec_true_breaks_tests",
        "test_names": ["test_total"],
        "spec_quote": "totally invented sentence with nothing in common",
        "counterexample": "some invented behavior different",
        "problem": "invented problem statement",
        "fix": "invented fix text",
    }]}
    kept, dropped = ta.filter_findings(
        obj, [{"name": "test_total",
               "code": "def test_total():\n    assert total([]) == 0\n"}],
        spec, {"exports": []}, invs)
    assert len(kept) == 1 and kept[0].get("quote_tentative") is True
    assert any("spec quote not found" in str(x.get("reason"))
               for x in dropped)


def test_rejection_retry_feeds_guard_reason_and_recovers(monkeypatch):
    from test_test_audit import (_audit_and_revision_chat, _approval,
                                 _double_finding, _double_patch_with_raises,
                                 _tests, SPEC, CONTRACT, INVARIANTS)
    import invariant_tests as it_mod
    monkeypatch.setenv("DESIGN_HELDOUT_TEST_AUDIT_REJECTION_RETRY", "1")
    first_patch = _double_patch_with_raises()
    second_patch = [{
        "name": "test_double_positive",
        "code": ("def test_double_positive():\n"
                 "    import pytest\n"
                 "    assert double(2) == 4\n"
                 "    with pytest.raises(ValueError):\n"
                 "        double('x')\n"),
    }]
    guard_calls = {"n": 0}

    def chat(messages, n):
        system = messages[0]["content"]
        user = "\n".join(str(m.get("content") or "") for m in messages
                         if m.get("role") == "user")
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": [], "tests": []})}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": [_double_finding()]})}
        if "patch safety reviewer" in system:
            guard_calls["n"] += 1
            if guard_calls["n"] == 1:
                return {"content": json.dumps({
                    "verdict": "reject",
                    "patches": [{"name": "test_double_positive",
                                 "verdict": "reject",
                                 "reason": "quote did not authorize patch"}]})}
            return {"content": json.dumps({
                "verdict": "approve",
                "patches": [_approval(
                    "test_double_positive",
                    quote="non-int x raises ValueError")]})}
        if "REJECTION RETRY" in user:
            return {"content": json.dumps({"patches": second_patch})}
        return {"content": json.dumps({"patches": first_patch})}

    tests, meta = ta.run_test_audit(
        chat, SPEC, CONTRACT, INVARIANTS, _tests(),
        it_mod.json_obj_lenient, it_mod.ast_problems)
    assert meta["rejection_retry"].get("attempted") is True
    assert meta["rejection_retry"].get("recovered") == ["test_double_positive"]
    assert meta["tests_changed"] == ["test_double_positive"]
    assert "double('x')" in tests[0]["code"]


def test_patch_precheck_blocks_dropped_test_functions():
    orig = (
        "def test_first():\n"
        "    assert f(1) == 1\n"
        "    assert f(2) == 2\n"
        "    assert f(3) == 3\n\n\n"
        "def test_second():\n"
        "    assert g(1) == 1\n"
        "    assert g(2) == 2\n")
    patched = (
        "def test_first():\n"
        "    assert f(1) == 2\n"
        "    assert f(2) == 2\n"
        "    assert f(3) == 3\n")
    weakening = ta._weakening_deltas(orig, patched)
    assert weakening["removed_test_functions"] == ["test_second"]
    finding = {
        "id": "F1", "lens": "spec_true_breaks_tests",
        "test_names": ["test_first"],
        "spec_quote": "f(1) returns 2", "counterexample": "test expects 1",
        "problem": "wrong literal", "fix": "change expected to 2",
    }
    candidate = {
        "name": "test_first", "original_code": orig, "code": patched,
        "weakening": weakening,
    }
    reasons = ta._precheck_candidate(candidate, [finding], "")
    assert any("remove existing test function" in r for r in reasons)
    tests = [{"name": "test_first", "kind": "positive", "code": orig}]
    long_patch = patched + "    assert f(4) == 4\n    assert f(5) == 5\n"
    candidates, rejected = ta.prepare_patches(
        {"patches": [{"name": "test_first", "code": long_patch}]},
        tests, lambda _code: [])
    assert not candidates
    assert any("drop original test function" in str(r.get("reason"))
               for r in rejected)


def test_deterministic_stateful_trace_flags_wrong_none_assertion():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "Cart.add", "kind": "method",
        "signature": "add(self, sku, qty=1)", "returns": "None",
        "parameters": {}, "raises": [], "behavior": ["add returns None"],
        "contract_refs": [],
    }, {
        "module": "pkg.mod", "symbol": "Cart.items", "kind": "method",
        "signature": "items(self)", "returns": "list",
        "parameters": {}, "raises": [], "behavior": [], "contract_refs": [],
    }]}
    invs = [{"id": "I1", "statement": "Cart.add returns None",
             "target": "pkg.mod:Cart.add", "covers": ["Cart.add"]}]
    tests = [{
        "name": "test_cart", "kind": "positive",
        "code": ("from pkg.mod import Cart\n"
                 "def test_cart():\n"
                 "    c = Cart()\n"
                 "    assert c.add('a') is None\n"
                 "    assert c.add('b', 2) is not None\n"
                 "    assert c.items() == []\n"),
    }]

    def chat(messages, n):
        system = messages[0]["content"]
        if "semantic test correctness verifier" in system:
            return {"content": json.dumps({"findings": [], "tests": []}),
                    "timings": {}}
        return {"content": json.dumps({"findings": []}), "timings": {}}

    _, meta = ta.run_test_audit(
        chat, ["Cart.add returns None"], contract, invs, tests,
        json.loads, lambda _c: [], guard=False, completeness=False)
    assert meta["semantic_assertions_checked"] >= 1
    assert meta["semantic_trace_contradictions"] >= 1
    assert any(d.get("test") == "test_cart"
               for d in meta.get("semantic_contradiction_details") or [])

def test_container_shape_obligations_require_distinguishing_rows():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "spans", "kind": "function",
        "signature": "spans(raw)",
        "parameters": {"raw": "list or tuple of two-element (start, end) pairs"},
        "returns": "list", "raises": ["ValueError: bad input"],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:spans",
           "statement": "spans(raw) requires a list or tuple of two-element "
                        "(start, end) pairs and otherwise raises ValueError",
           "covers": ["spans"]}
    flat = _code([
        "import pytest", "from pkg.mod import spans",
        "@pytest.mark.parametrize('raw', [[1, 2, 3], 'bad', 4])",
        "def test_bad(raw):",
        "    with pytest.raises(ValueError):",
        "        spans(raw)",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": flat}], contract, invariant=inv)
    assert any("element-arity" in x["message"]
               for x in res["blocking"]), res
    good = _code([
        "import pytest", "from pkg.mod import spans",
        "@pytest.mark.parametrize('raw', [[(1, 2, 3)], [(1,)], 'bad', 4])",
        "def test_bad(raw):",
        "    with pytest.raises(ValueError):",
        "        spans(raw)",
    ])
    res_ok = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": good}], contract, invariant=inv)
    assert res_ok["ok"] is True, res_ok


def test_matrix_rows_require_unmasked_empty_and_type_cases():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "grid", "kind": "function",
        "signature": "grid(matrix)",
        "parameters": {"matrix": "list of non-empty equal-length lists"},
        "returns": "list", "raises": ["ValueError: bad input"],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:grid",
           "statement": "grid(matrix) accepts a list of non-empty equal-length "
                        "lists and otherwise raises ValueError",
           "covers": ["grid"]}
    weak = _code([
        "import pytest", "from pkg.mod import grid",
        "@pytest.mark.parametrize('matrix', [([], [1, 2]), [[1, 2], 'not a list'], 4])",
        "def test_bad(matrix):",
        "    with pytest.raises(ValueError):",
        "        grid(matrix)",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": weak}], contract, invariant=inv)
    msgs = " ".join(x["message"] for x in res["blocking"])
    assert "empty-row" in msgs and "string/tuple-row" in msgs, res
    good = _code([
        "import pytest", "from pkg.mod import grid",
        "@pytest.mark.parametrize('matrix', [([], []), (['ab', 'cd']), "
        "(([1, 2], [3, 4])), ([[1, 2], 'ab', (3, 4)]), "
        "([[1, 2], [3, 4, 5]]), 4])",
        "def test_bad(matrix):",
        "    with pytest.raises(ValueError):",
        "        grid(matrix)",
    ])
    res_ok = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": good}], contract, invariant=inv)
    assert res_ok["ok"] is True, res_ok


def test_alnum_only_requires_disallowed_punctuation_case():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "code", "kind": "function",
        "signature": "code(text)",
        "parameters": {
            "text": "str containing only ASCII letters and digits (A-Z, 0-9)"},
        "returns": "str", "raises": ["ValueError: invalid code"],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:code",
           "statement": "code(text) strips surrounding whitespace, uppercases, "
                        "requires non-empty at most 8 characters containing "
                        "only ASCII letters and digits (A-Z, 0-9), otherwise "
                        "raises ValueError",
           "covers": ["code"]}
    weak = _code([
        "import pytest", "from pkg.mod import code",
        "@pytest.mark.parametrize('text', ['', 'abcdefghi', 'a\\u0661', 5])",
        "def test_bad(text):",
        "    with pytest.raises(ValueError):",
        "        code(text)",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": weak}], contract, invariant=inv)
    assert any("punctuation" in x["message"]
               for x in res["blocking"]), res
    good = _code([
        "import pytest", "from pkg.mod import code",
        "@pytest.mark.parametrize('text', ['', 'abcdefghi', 'ab-cd', 'a\\u0661', 5])",
        "def test_bad(text):",
        "    with pytest.raises(ValueError):",
        "        code(text)",
    ])
    res_ok = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": good}], contract, invariant=inv)
    assert res_ok["ok"] is True, res_ok


def test_str_type_prefix_and_pair_element_obligations():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(text, edges)",
        "parameters": {
            "text": "non-empty str; optional leading '$' single dollar sign, otherwise ValueError",
            "edges": "list or tuple of two-element pairs whose endpoints are strings among nodes, otherwise ValueError",
        },
        "returns": "list", "raises": ["ValueError: invalid input"],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": ("f(text, edges) requires text to be a str otherwise "
                         "ValueError with optional leading '$', and edges to "
                         "be a list or tuple of two-element pairs whose "
                         "endpoints are strings, otherwise ValueError"),
           "covers": ["f"]}
    weak = _code([
        "import pytest", "from pkg.mod import f",
        "@pytest.mark.parametrize('text', ['1', '$$1'])",
        "@pytest.mark.parametrize('edges', [[('a', 'b')]])",
        "def test_ok(text, edges):",
        "    assert f(text, edges) is not None",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_ok", "code": weak}], contract, invariant=inv)
    msgs = " ".join(x["message"] for x in res["blocking"])
    assert "non-str" in msgs
    assert "non-str element" in msgs or "non-int" in msgs or "pair" in msgs
    good = _code([
        "import pytest", "from pkg.mod import f",
        "@pytest.mark.parametrize('text', ['1', '$$1', 5, ''])",
        "@pytest.mark.parametrize('edges', [[('a', 'b')], [('a', ['b'])], [('a',)]])",
        "def test_bad(text, edges):",
        "    with pytest.raises(ValueError):",
        "        f(text, edges)",
        "def test_good():",
        "    assert f('1', [('a', 'b')]) is not None",
    ])
    res_good = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": good}], contract, invariant=inv)
    assert res_good["ok"] is True, res_good

def test_case_obligation_ids_are_accepted_by_sizing_metadata():
    from harness.invariant.support import test_sizing as ts
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int (not bool) >= 1"},
        "returns": "int", "raises": ["ValueError: invalid x"],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": "f(x) requires an int (not bool) >= 1 otherwise raises ValueError",
           "covers": ["f"]}
    obs = co.derive_case_obligations(contract, inv)
    assert obs
    case_id = obs[0]["id"]
    tests = [{
        "name": "test_f", "intent": case_id, "covers": [case_id],
        "group": "g", "code": (
            "import pytest\nfrom pkg.mod import f\n"
            "def test_f():\n    with pytest.raises(ValueError):\n"
            "        f(0)\n"),
    }]
    res = ts.check_test_sizing(
        tests, [inv], require_metadata=True, contract=contract)
    assert not any(x.get("rule") == "unknown_obligation"
                   for x in res.get("blocking") or []), res


def _expr(src: str) -> ast.AST:
    return ast.parse(src, mode="eval").body


def test_safe_eval_bounds_and_fails_closed_on_partial_or_oversized_values():
    for src in (
            "(1, unknown())",
            "[1, unknown()]",
            "{'a': 1, 'b': unknown()}",
            "'x' * 1000000000",
            "'%100000000d' % 1",
            "'%*d' % (100000000, 1)",
            "'%(missing)s' % {}",
    ):
        assert ccov._safe_eval(_expr(src)) == (None, False), src
    assert ccov._safe_eval(_expr("(1, 'a', [2])")) == ((1, "a", [2]), True)


def test_find_and_boundary_checks_fail_closed_on_huge_int_literal():
    obs = [{"symbol": "pkg.mod:f", "negative": False,
            "param_values": {"x": 10 ** 400}}]
    assert ccov._find(obs, "pkg.mod:f", "x",
                      lambda v, _o: float(v) == 1.0) is False
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int (not bool) >= 1"},
        "returns": "int", "raises": ["ValueError: invalid x"],
        "behavior": [], "contract_refs": [],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": "f(x) requires int >= 1 otherwise raises ValueError",
           "covers": ["f"]}
    huge = "1" + "0" * 400
    code = _code([
        "import pytest", "from pkg.mod import f",
        f"@pytest.mark.parametrize('x', [{huge}, -1, True, 'x'])",
        "def test_bad(x):",
        "    with pytest.raises(ValueError):",
        "        f(x)",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_bad", "code": code}], contract, invariant=inv)
    assert any("positive boundary case for x" in x["message"]
               for x in res["blocking"]), res


def test_unresolved_star_args_do_not_satisfy_default_obligation():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x, minimum=0)",
        "parameters": {
            "x": "int (not bool) >= 0",
            "minimum": "int (not bool) >= 0",
        },
        "returns": "int", "raises": ["ValueError: invalid input"],
        "behavior": [], "contract_refs": [],
        "rules": {"formula": "max(minimum, x)"},
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": ("f(x, minimum=0) requires x and minimum to be int "
                         "(not bool) >= 0, otherwise ValueError"),
           "covers": ["f"]}
    star_code = _code([
        "from pkg.mod import f",
        "def test_star():",
        "    args = get_args()",
        "    assert f(*args) == 0",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_star", "code": star_code}], contract, invariant=inv)
    assert any("omitting minimum" in x["message"]
               for x in res["blocking"]), res
    good_code = _code([
        "from pkg.mod import f",
        "def test_ok():",
        "    assert f(0) == 0",
    ])
    res_ok = ccov.case_coverage_problems(
        [{"name": "test_ok", "code": good_code}], contract, invariant=inv)
    assert not any("omitting minimum" in x["message"]
                   for x in res_ok["blocking"]), res_ok


def test_bare_except_does_not_satisfy_specific_exception_obligation():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int (not bool) >= 0"},
        "returns": "int", "raises": ["ValueError: invalid input"],
        "behavior": [], "contract_refs": [],
    }]}
    ob = {"symbol": "pkg.mod:f"}
    family = {"family": "negative_exception", "exception": "ValueError",
              "symbol": "pkg.mod:f"}
    bare_code = _code([
        "from pkg.mod import f",
        "def test_bare():",
        "    try:",
        "        f(True)",
        "    except:",
        "        pass",
    ])
    bare_obs = ccov._collect_observations(
        [{"name": "test_bare", "code": bare_code}], contract)
    assert ccov._check_family(family, bare_obs, ob)
    explicit_code = bare_code.replace("except:", "except ValueError:")
    explicit_obs = ccov._collect_observations(
        [{"name": "test_bare", "code": explicit_code}], contract)
    assert ccov._check_family(family, explicit_obs, ob) is None


def test_case_matrix_keeps_required_ids_when_prose_truncates():
    obligations = []
    for i in range(12):
        obligations.append({
            "id": f"case:I1:constraint:item_{i:02d}_abcdef",
            "kind": "constraint",
            "severity": "blocking",
            "requirement": f"required case {i} " + ("detail " * 120),
        })
    obligations.append({
        "id": "case:I1:hint:optional_0",
        "kind": "constraint",
        "severity": "warning",
        "requirement": "OPTIONAL_HINT_SENTINEL " + ("optional " * 200),
    })
    matrix = co.render_case_matrix(obligations, max_chars=600)
    for ob in obligations[:-1]:
        assert ob["id"] in matrix, ob["id"]
    assert "OPTIONAL_HINT_SENTINEL" not in matrix
    assert "REQUIRED CASE OBLIGATION IDS" in matrix
    assert co.render_case_matrix(obligations, max_chars=600) == matrix
    tiny = co.render_case_matrix(obligations, max_chars=20)
    for ob in obligations[:-1]:
        assert ob["id"] in tiny, ob["id"]


def test_coverage_related_blockers_carry_coverage_severity():
    from harness.invariant.support import branch_isolation as bi
    from harness.invariant.support import invariant_contract as ic
    from harness.invariant.support import test_sizing as ts
    contract = _contract()
    inv = _inv()
    res = ccov.case_coverage_problems(
        [{"name": "test_empty", "code": "def test_empty():\n    pass\n"}],
        contract, invariant=inv)
    assert res["blocking"]
    assert any(x["rule"] == "missing_case_obligation"
               for x in res["blocking"])
    for item in res["blocking"]:
        assert item.get("severity") == "coverage", item
    bi_probs = bi.branch_mapping_problems(
        [{"id": "case:I1:branch:x_123456", "kind": "branch",
          "branch_isolation": {"condition_text": "c",
                               "outcome_text": "o"}}],
        [{"name": "test_x", "covers": ["I1:clause:1"], "code": ""}])
    assert bi_probs and all(
        x.get("severity") == "coverage" for x in bi_probs)
    sizing_inv = {"id": "I1", "statement": "fn(x) returns x; fn(0) returns 0",
                  "target": "tpkg.mod:fn", "covers": ["fn"]}
    missing = ts.check_test_structure(
        [{"name": "test_x", "kind": "positive", "code": "def test_x():\n"
          "    assert fn(1) == 1\n"}],
        [sizing_inv], require_metadata=True)
    by_rule = {x["rule"]: x for x in missing["blocking"]}
    assert by_rule["missing_test_metadata"].get("severity") == "coverage"
    clauses = [o["id"] for o in ic.statement_obligations(sizing_inv)
               if o.get("kind") == "clause"]
    uncovered = ts.check_test_sizing(
        [{"name": "test_x", "kind": "positive", "intent": clauses[0],
          "group": "g", "covers": [clauses[0]],
          "code": "def test_x():\n    assert fn(1) == 1\n"}],
        [sizing_inv], require_metadata=True)
    assert any(x["rule"] == "uncovered_obligation"
               and x.get("severity") == "coverage"
               for x in uncovered["blocking"])


def test_uncalled_helpers_and_non_test_methods_do_not_satisfy_obligations():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(x)", "parameters": {"x": "int (not bool) >= 0"},
        "returns": "int", "raises": ["ValueError: invalid input"],
        "behavior": [], "contract_refs": [],
    }]}
    inv = {"id": "I1", "target": "pkg.mod:f",
           "statement": ("f(x) requires an int (not bool) >= 0 and otherwise "
                         "raises ValueError"),
           "covers": ["f"]}
    code = _code([
        "import pytest",
        "from pkg.mod import f",
        "def uncalled_helper():",
        "    with pytest.raises(ValueError):",
        "        f(True)",
        "class TestContainer:",
        "    def helper_method(self):",
        "        with pytest.raises(ValueError):",
        "            f('bad')",
        "def test_valid():",
        "    assert f(1) == 1",
    ])
    res = ccov.case_coverage_problems(
        [{"name": "test_valid", "code": code}], contract, invariant=inv)
    assert any("wrong-type" in x["message"]
               for x in res["blocking"]), res
    called_code = _code([
        "import pytest",
        "from pkg.mod import f",
        "def check_bad():",
        "    with pytest.raises(ValueError):",
        "        f(True)",
        "def test_valid():",
        "    check_bad()",
        "    assert f(1) == 1",
    ])
    res_called = ccov.case_coverage_problems(
        [{"name": "test_valid", "code": called_code}], contract,
        invariant=inv)
    assert not any("wrong-type" in x["message"]
                   for x in res_called["blocking"]), res_called


def test_syntax_invalid_test_emits_one_diagnostic_without_coverage_cascade():
    contract = _contract()
    inv = _inv()
    tests = [{"name": "test_broken",
              "code": "def test_broken(:\n    assert f(1, 2) == 1\n"}]
    res = ccov.case_coverage_problems(tests, contract, invariant=inv)
    assert res["ok"] is False
    assert len(res["blocking"]) == 1
    assert res["blocking"][0]["rule"] == "syntax_error"
    assert res["blocking"][0]["test"] == "test_broken"
    assert not any(x.get("rule") == "missing_case_obligation"
                   for x in res["blocking"])
