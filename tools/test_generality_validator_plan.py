"""Neutral synthetic tests for generality-cleanup validator additions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(ROOT), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.design import test_audit as ta  # noqa: E402
from harness.invariant.support import case_coverage as ccov  # noqa: E402
from harness.invariant.support import case_obligations as cobs  # noqa: E402
from harness.invariant.support import constraint_model as cm  # noqa: E402
from harness.invariant.support import deterministic_semantics as ds  # noqa: E402
from harness.invariant.support import public_validator as pv  # noqa: E402
from harness.invariant.support import pytest_static as ps  # noqa: E402
from harness.invariant.support import public_contract_checks as pcc  # noqa: E402
from harness.invariant.support import static_recovery as sr  # noqa: E402
from harness.invariant.support import test_quality as tq  # noqa: E402


def _contract(param="x", desc="int (not bool) >= 1"):
    return {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": f"f({param})", "parameters": {param: desc},
        "returns": "int", "raises": ["ValueError: invalid input"],
        "behavior": [], "contract_refs": [],
    }]}


def test_helper_interpreter_errors_comprehensions_and_callback_sequence():
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "def helper(values):\n"
        "    return [10 // v for v in values]\n"
        "@pytest.mark.parametrize('values, expected', [([1, 2], [10, 5]), "
        "([1, 0], [10, 5])])\n"
        "def test_case(values, expected):\n"
        "    assert helper(values) == expected\n")
    res = ds.deterministic_semantic_problems(
        [{"name": "test_case", "code": code}], _contract())
    assert any(x["rule"] == "test_internal_expression_error"
               for x in res["blocking"]), res

    mismatch = (
        "def helper(x):\n"
        "    total = 0\n"
        "    for i in range(x):\n"
        "        total += i\n"
        "    return total\n"
        "def test_case():\n"
        "    assert helper(4) == 7\n")
    res2 = ds.deterministic_semantic_problems(
        [{"name": "test_case", "code": mismatch}], {})
    assert any(x["rule"] == "expected_vs_helper_mismatch"
               for x in res2["blocking"]), res2

    callback = (
        "def test_case():\n"
        "    class Sequence:\n"
        "        def __init__(self):\n"
        "            self.values = [2, 3]\n"
        "            self.i = 0\n"
        "        def next_value(self):\n"
        "            value = self.values[self.i]\n"
        "            self.i += 1\n"
        "            return value\n"
        "    seq = Sequence()\n"
        "    assert seq.next_value() + seq.next_value() == 5\n")
    res3 = ds.deterministic_semantic_problems(
        [{"name": "test_case", "code": callback}], {})
    assert not any(x["rule"] == "test_internal_expression_error"
                   for x in res3["blocking"]), res3


def test_negative_raises_context_flags_valid_input_only():
    contract = _contract()
    valid = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('x', [1, 4])\n"
        "def test_case(x):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(x)\n")
    res = ds.deterministic_semantic_problems(
        [{"name": "test_case", "code": valid}], contract)
    assert any(x["rule"] == "raises_context_valid_input_mismatch"
               for x in res["blocking"]), res
    invalid = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('x', [0, -2, True])\n"
        "def test_case(x):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(x)\n")
    res2 = ds.deterministic_semantic_problems(
        [{"name": "test_case", "code": invalid}], contract)
    assert res2["ok"] is True, res2


def test_parametrize_rows_constants_generator_and_conflicting_expected():
    code = (
        "import pytest\nfrom pkg.mod import f\n"
        "CASES = [(x, x * 2) for x in [1, 2]]\n"
        "@pytest.mark.parametrize('x, expected', CASES)\n"
        "def test_a(x, expected):\n"
        "    assert f(x) == expected\n")
    res = ps.pytest_static_problems([{"name": "test_a", "code": code}])
    assert res["ok"] is True, res
    conflict = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('x, expected', [(2, 4)])\n"
        "def test_a(x, expected):\n"
        "    assert f(x) == expected\n"
        "@pytest.mark.parametrize('x, expected', [(2, 5)])\n"
        "def test_b(x, expected):\n"
        "    assert f(x) == expected\n")
    q = tq.test_quality_problems(
        [{"name": "test_a", "code": conflict.split("@pytest.mark.parametrize"
          "('x, expected', [(2, 5)])")[0]},
         {"name": "test_b", "code": (
             "import pytest\nfrom pkg.mod import f\n"
             "@pytest.mark.parametrize('x, expected', [(2, 5)])\n"
             "def test_b(x, expected):\n"
             "    assert f(x) == expected\n")}])
    assert any(x["rule"] == "contradictory_expected_values"
               for x in q["blocking"]), q
    gen_bad = (
        "import pytest\n"
        "@pytest.mark.parametrize('a, b', ((x, x * 2, x + 1) for x in range(2)))\n"
        "def test_g(a, b):\n    assert a != b\n")
    assert any(x["rule"] == "parametrize_row_shape"
               for x in ps.pytest_static_problems(
                   [{"name": "test_g", "code": gen_bad}])["blocking"])


def test_documented_constant_return_trace_and_public_semantics_metadata():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "Thing.status", "kind": "method",
        "signature": "status(self)", "returns": "'ready'",
        "parameters": {}, "raises": [], "behavior": ["returns 'ready'"],
    }]}
    invs = [{"id": "I1", "statement": "Thing.status returns 'ready'"}]
    tests = [{"name": "test_s", "code": (
        "from pkg.mod import Thing\n"
        "def test_s():\n    t = Thing()\n"
        "    assert t.status() == 'ready'\n"
        "    assert t.status() is None\n")}]

    def chat(messages, n):
        if "semantic test correctness verifier" in messages[0]["content"]:
            return {"content": json.dumps({"findings": [], "tests": []})}
        return {"content": json.dumps({"findings": []})}

    _, meta = ta.run_test_audit(
        chat, ["Thing.status returns 'ready'"], contract, invs, tests,
        json.loads, lambda _c: [], guard=False, completeness=False)
    assert meta["semantic_trace_contradictions"] >= 1, meta
    out = pv.validate_public_tests(
        tests, contract=contract, invariants=[], features={})
    assert "public_semantics" in out
    assert out["public_semantics"]["pkg.mod:Thing.status"]["formula"] == ""


def test_guard_precheck_rejects_new_public_blocker_and_bad_arithmetic():
    contract = _contract()
    finding = {
        "id": "F1", "lens": "spec_violating_passes_tests",
        "test_names": ["test_case"],
        "spec_quote": "f(x) rejects invalid x",
        "counterexample": "missing negative test",
        "problem": "missing negative assertion",
        "fix": "add invalid call",
    }
    candidate = {
        "name": "test_case",
        "original_code": (
            "import pytest\nfrom pkg.mod import f\n"
            "def test_case():\n    assert f(2) == 2\n"),
        "code": (
            "import pytest\nfrom pkg.mod import f\n"
            "def test_case():\n    assert f(2) == 2\n"
            "    assert f(0) == 0\n"),
    }
    reasons = ta._precheck_candidate(
        candidate, [finding], "", contract=contract, invariants=[])
    assert any("public validation blocker" in r for r in reasons), reasons
    good = {
        "claim": "2 + 2 -> 5", "steps": ["recompute the literal rule"],
        "computed": "5", "matches_patch": True,
    }
    assert ta._derivations_valid([good], 1) is False
    ok = {
        "claim": "2 + 2 -> 4", "steps": ["recompute the literal rule"],
        "computed": "4", "matches_patch": True,
    }
    assert ta._derivations_valid([ok], 1) is True


def test_public_contract_empty_and_type_only_raises_conflicts():
    empty_contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(items)", "parameters": {
            "items": "list of two-element pairs of ints"},
        "returns": "new list", "raises": [
            "ValueError: items is not a list or an item is not a pair"],
        "behavior": ["merges pairs", "an empty input returns an empty list"],
    }]}
    bad_empty = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('items', [[], [(1, 2, 3)]])\n"
        "def test_case(items):\n"
        "    with pytest.raises(ValueError):\n"
        "        f(items)\n")
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": bad_empty}], empty_contract)
    assert any(x["rule"] == "contract_empty_raises_conflict"
               for x in res["blocking"]), res
    # The public validator wires the new contract checks into blocking output.
    pv_res = pv.validate_public_tests(
        [{"name": "test_case", "code": bad_empty}], contract=empty_contract,
        invariants=[], features={})
    assert any(x["rule"] == "contract_empty_raises_conflict"
               for x in pv_res["blocking"]), pv_res

    rejected_empty_contract = {
        "exports": [dict(empty_contract["exports"][0], parameters={
            "items": "non-empty list of pairs; empty is rejected"},
            raises=["ValueError: empty or invalid items"])]}
    res_ok = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": bad_empty}], rejected_empty_contract)
    assert not any(x["rule"] == "contract_empty_raises_conflict"
                   for x in res_ok["blocking"]), res_ok

    str_contract = {"exports": [{
        "module": "pkg.words", "symbol": "g", "kind": "function",
        "signature": "g(text)", "parameters": {"text": "input text; must be a str"},
        "returns": "list of tokens", "raises": ["ValueError: when text is not a str"],
        "behavior": [
            "raises ValueError when text is not a str or string",
            "treats non-ASCII characters as separators",
            "returns tokens in input order"],
    }]}
    bad_unicode = (
        "import pytest\nfrom pkg.words import g\n"
        "@pytest.mark.parametrize('text', ['\\u0661abc'])\n"
        "def test_case(text):\n"
        "    with pytest.raises(ValueError):\n"
        "        g(text)\n")
    res2 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": bad_unicode}], str_contract)
    assert any(x["rule"] == "contract_type_only_raises_conflict"
               for x in res2["blocking"]), res2
    good_non_str = (
        "import pytest\nfrom pkg.words import g\n"
        "def test_case():\n"
        "    with pytest.raises(ValueError):\n"
        "        g(123)\n")
    res3 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": good_non_str}], str_contract)
    assert res3["blocking"] == [], res3


def test_charset_digit_rule_requires_local_rejection_context():
    distant = ("input text; must be a str; splits text into runs of ASCII "
               "letters A-Z and digits 0-9, lowercasing every token; treats "
               "other characters as separators; raises ValueError when text "
               "is not a str")
    flags = cm.charset_flags(distant)
    assert flags["ascii_digits_rule"] is False, flags
    local = ("non-empty str using ASCII digits 0-9 only; "
             "otherwise ValueError")
    flags2 = cm.charset_flags(local)
    assert flags2["ascii_digits_rule"] is True, flags2
    prose = ("the integer part is a nonzero ASCII digit followed by zero "
             "or more ASCII digits with no leading zeros")
    flags3 = cm.charset_flags(prose)
    assert flags3["leading_zero_disallowed"] is True, flags3
    assert flags3["leading_zero_scope"] == "", flags3
    mixed = ("non-str text raises ValueError, and an empty string returns []")
    flags4 = cm.charset_flags(mixed)
    assert flags4["empty_rejected"] is False, flags4
    assert flags4["nonempty_required"] is False, flags4
    rejected = cm.charset_flags("rejects an empty or blank result, "
                                "otherwise ValueError")
    assert rejected["empty_rejected"] is True, rejected


def test_pure_false_assertion_and_conflicting_result_expectations():
    contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(value)", "parameters": {"value": "input value"},
        "returns": "int", "raises": [],
        "behavior": ["returns an int", "does not mutate the input value"],
    }]}
    false_assert = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('values', [(1, 2)])\n"
        "def test_case(values):\n"
        "    original = list(values)\n"
        "    result = f(values)\n"
        "    assert values == original\n")
    res = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": false_assert}], contract)
    assert any(x["rule"] == "false_pure_assertion"
               for x in res["blocking"]), res

    conflict = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('text, expected', [('a', 99)])\n"
        "def test_case(text, expected):\n"
        "    h = 7\n"
        "    for byte in text.encode('utf-8'):\n"
        "        h = (h ^ byte) * 3\n"
        "    result = f(text)\n"
        "    assert result == h\n"
        "    assert result == expected\n")
    res2 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": conflict}], contract)
    assert any(x["rule"] == "contradictory_result_assertions"
               for x in res2["blocking"]), res2
    consistent = conflict.replace("99", "306")
    res3 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": consistent}], contract)
    assert not any(x["rule"] == "contradictory_result_assertions"
                   for x in res3["blocking"]), res3

    helper_mismatch = (
        "import pytest\nfrom pkg.mod import f\n"
        "def ref(nodes):\n"
        "    remaining = list(nodes)\n"
        "    out = []\n"
        "    while remaining:\n"
        "        pick = sorted(x for x in remaining if x > 0)[0]\n"
        "        out.append(pick)\n"
        "        remaining.remove(pick)\n"
        "    return out\n"
        "@pytest.mark.parametrize('nodes, expected', "
        "[([2, 1], [2, 1])])\n"
        "def test_case(nodes, expected):\n"
        "    result = f(nodes)\n"
        "    assert result == expected\n"
        "    assert result == ref(nodes)\n")
    res4 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": helper_mismatch}], contract)
    assert any(x["rule"] == "contradictory_result_assertions"
               for x in res4["blocking"]), res4

    stateful = (
        "from pkg.mod import f\n"
        "class Counter:\n"
        "    def __init__(self):\n"
        "        self.value = 0\n"
        "def test_case():\n"
        "    counter = Counter()\n"
        "    f(counter)\n"
        "    assert counter.value == 1\n")
    res5 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": stateful}], contract)
    assert not any(x["rule"] == "false_pure_assertion"
                   for x in res5["blocking"]), res5

    conditional_false = (
        "import pytest\nfrom pkg.mod import f\n"
        "@pytest.mark.parametrize('rows, bad', [([(1, 2)], False)])\n"
        "def test_case(rows, bad):\n"
        "    if bad:\n"
        "        with pytest.raises(ValueError):\n"
        "            f(rows)\n"
        "    else:\n"
        "        original = [list(p) for p in rows]\n"
        "        result = f(rows)\n"
        "        assert rows == original\n")
    res6 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": conditional_false}], contract)
    assert any(x["rule"] == "false_pure_assertion"
               for x in res6["blocking"]), res6

    missing_annotation = (
        "from pkg.mod import f\n"
        "def test_case(value: Any) -> None:\n"
        "    assert f(value) == 1\n")
    res7 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": missing_annotation}], contract)
    assert any(x["rule"] == "undefined_annotation_name"
               for x in res7["blocking"]), res7
    typed_annotation = (
        "from typing import Any\nfrom pkg.mod import f\n"
        "def test_case(value: Any) -> None:\n"
        "    assert f(value) == 1\n")
    res8 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": typed_annotation}], contract)
    assert not any(x["rule"] == "undefined_annotation_name"
                   for x in res8["blocking"]), res8

    sorted_key_helper = (
        "import pytest\nfrom pkg.mod import f\n"
        "def ref(rows):\n"
        "    ordered = sorted(rows, key=lambda row: row[0])\n"
        "    return [row[1] for row in ordered]\n"
        "@pytest.mark.parametrize('rows, expected', "
        "[([(2, 'b'), (1, 'a')], ['b', 'a'])])\n"
        "def test_case(rows, expected):\n"
        "    result = f(rows)\n"
        "    assert result == expected\n"
        "    assert result == ref(rows)\n")
    res9 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": sorted_key_helper}], contract)
    assert any(x["rule"] == "contradictory_result_assertions"
               for x in res9["blocking"]), res9

    conditional_result = (
        "import re\nimport pytest\nfrom pkg.mod import f\n"
        "def ref(text, limit):\n"
        "    base = re.sub(r'[^a-z]+', '-', text.lower()).strip('-')\n"
        "    return base[:limit].rstrip('-') if limit is not None else base\n"
        "@pytest.mark.parametrize('text, limit, expected', "
        "[('Hello World', 6, 'hello-')])\n"
        "def test_case(text, limit, expected):\n"
        "    result = f(text, max_len=limit) if limit is not None else f(text)\n"
        "    derived = ref(text, limit)\n"
        "    assert result == derived\n"
        "    assert result == expected\n")
    res10 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": conditional_result}], contract)
    assert any(x["rule"] == "contradictory_result_assertions"
               for x in res10["blocking"]), res10

    match_code = (
        "import pytest\nfrom pkg.mod import f\n"
        "def test_case():\n"
        "    with pytest.raises(ValueError, match='bad input'):\n"
        "        f(0)\n")
    res11 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": match_code}], contract)
    assert any(x["rule"] == "unverified_exception_message_match"
               for x in res11["blocking"]), res11
    table_code = (
        "import pytest\nfrom pkg.mod import f\n"
        "def test_case():\n"
        "    rows = [([1, 2], 'ok'), ([3, 4], 'ok', 'extra')]\n"
        "    for values, label in rows:\n"
        "        assert f(values) is not None\n")
    res12 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": table_code}], contract)
    assert any(x["rule"] == "loop_row_unpack_mismatch"
               for x in res12["blocking"]), res12

    from harness.invariant.support import test_preprocess as tp
    loop_code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    for i in range(3):\n"
        "        f(1)\n"
        "    total = 0\n"
        "    for j in range(3):\n"
        "        total += j\n"
        "    assert total == 3\n")
    prep = tp.rename_unused_loop_variables(
        [{"name": "test_case", "code": loop_code}])
    fixed = prep["tests"][0]["code"]
    assert "for _ in range(3):" in fixed
    assert "for j in range(3):" in fixed, fixed

    snapshot_code = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    snap = f(1)\n"
        "    assert snap == ['a', 'b']\n"
        "    snap.append('MUTATED')\n"
        "    assert snap == ['a', 'b']\n")
    res13 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": snapshot_code}], contract)
    assert any(x["rule"] == "mutated_opaque_assertion"
               for x in res13["blocking"]), res13

    helper_assert = (
        "from pkg.mod import f\n"
        "def helper(value):\n"
        "    return value\n"
        "def test_case():\n"
        "    assert helper(1) is False\n")
    res14 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": helper_assert}], contract)
    assert not any(x["rule"] == "false_pure_assertion"
                   for x in res14["blocking"]), res14

    pair_contract = {"exports": [{
        "module": "pkg.mod", "symbol": "f", "kind": "function",
        "signature": "f(entries)",
        "parameters": {"entries": "list or tuple of (account, amount) "
                                  "pairs (each pair a list or tuple); "
                                  "amount is an int (not bool)"},
        "returns": "dict", "raises": ["ValueError: invalid entries"],
        "behavior": ["returns a dict"],
    }]}
    bad_local_shape = (
        "from pkg.mod import f\n"
        "def test_case():\n"
        "    entries = (([\"a\", 1], [\"b\", 2]),)\n"
        "    result = f(entries)\n"
        "    assert result == {\"a\": 1}\n")
    res15 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": bad_local_shape}], pair_contract)
    assert any(x["rule"] == "contract_argument_type_mismatch"
               for x in res15["blocking"]), res15
    good_local_shape = bad_local_shape.replace(
        "(([\"a\", 1], [\"b\", 2]),)",
        "(([\"a\", 1], [\"b\", 2]),)").replace(
        "entries = (([\"a\", 1], [\"b\", 2]),)",
        "entries = ([\"a\", 1], [\"b\", 2])")
    res16 = pcc.public_contract_conflict_problems(
        [{"name": "test_case", "code": good_local_shape}], pair_contract)
    assert not any(x["rule"] == "contract_argument_type_mismatch"
                   for x in res16["blocking"]), res16


def test_static_recovery_additive_new_test_patch_and_truncated_reply_summary():
    existing = [{
        "name": "test_existing", "kind": "property",
        "code": ("from pkg.mod import f\n"
                 "def test_existing():\n    assert f(1) == 1\n"),
        "intent": "I1:clause:1", "group": "f", "covers": ["I1:clause:1"],
    }]
    new_code = ("import pytest\nfrom pkg.mod import g\n"
                "def test_added():\n"
                "    with pytest.raises(ValueError):\n"
                "        g(-1)\n")
    payload = json.dumps({"patches": [{
        "name": "test_added", "code": new_code,
        "intent": "I1:clause:2", "group": "g",
        "covers": ["I1:clause:2"]}]})
    merged, strategy = sr._apply_patch_response(payload, existing)
    assert strategy == "patch" and merged is not None
    assert len(merged) == 2
    assert any(t["name"] == "test_added" and t["code"] == new_code
               for t in merged), merged
    messages = sr.build_recovery_messages(
        [{"role": "user", "content": "public prompt"}],
        '{"tests": [{"name": "test_truncated", "code": "partial',
        [{"test": "", "rule": "missing_case_obligation",
          "message": "add coverage for g"}],
        previous_tests=existing)
    assistant = [m for m in messages if m["role"] == "assistant"][-1]
    assert "test_existing" in assistant["content"]
    assert "partial" not in assistant["content"]
    assert "new test name appends a new test" in messages[-1]["content"]
