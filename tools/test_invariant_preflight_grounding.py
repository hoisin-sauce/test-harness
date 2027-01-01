"""Synthetic generic tests for typed public predicates and raise grounding."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import public_predicates as pp  # noqa: E402
from harness.invariant.support import validation_grounding as vg  # noqa: E402


def _contract(desc: str, raises: list | None = None, *, signature="op(v)",
              parameters: dict | None = None, symbol="op",
              module="pkg.api") -> dict:
    return {"exports": [{
        "module": module, "symbol": symbol, "kind": "function",
        "signature": signature,
        "parameters": parameters if parameters is not None else {"v": desc},
        "returns": "int",
        "raises": raises if raises is not None else ["ValueError: invalid input"],
        "behavior": [], "contract_refs": [],
    }]}


def _tests(code: str, name: str = "test_case") -> list[dict]:
    return [{"name": name, "code": code}]


def _raises_code(values: str, *, symbol: str = "op", module: str = "pkg.api",
                 parametrize: bool = True) -> str:
    body = f"import pytest\nfrom {module} import {symbol}\n"
    if parametrize:
        body += f"@pytest.mark.parametrize('v', {values})\n"
        body += "def test_case(v):\n"
        body += f"    with pytest.raises(ValueError):\n        {symbol}(v)\n"
    else:
        body += "def test_case():\n"
        body += f"    with pytest.raises(ValueError):\n        {symbol}({values})\n"
    return body


def _parametrize_rows(desc: str, values: str, raises: list | None = None
                      ) -> dict:
    return vg.validation_grounding_problems(
        _tests(_raises_code(values)), _contract(desc, raises))


def test_public_predicate_model_is_closed_and_tristate():
    assert "type" in pp.PREDICATE_KINDS
    assert "fixed_format" in pp.PREDICATE_KINDS
    try:
        pp.make_predicate("not_a_kind")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown predicate kind must be rejected")
    checks = [
        (pp.make_predicate("type", types=("int",), allow_none=False), 3, True),
        (pp.make_predicate("type", types=("int",), allow_none=False), True,
         False),
        (pp.make_predicate("type", types=("str",), allow_none=True), None,
         True),
        (pp.make_predicate("not_bool"), False, False),
        (pp.make_predicate("container_outer", types=("list",)), (1,),
         False),
        (pp.make_predicate("container_outer", types=("list", "tuple")),
         (1,), True),
        (pp.make_predicate("container_element", types=("int",),
                           scope="element"), [1, "a"], False),
        (pp.make_predicate("container_element", types=("int",),
                           scope="pair_endpoint"), [(1, "a")], False),
        (pp.make_predicate("container_arity", arity=2, scope="pair"),
         [(1, 2), (3,)], False),
        (pp.make_predicate("non_empty"), "", False),
        (pp.make_predicate("non_empty"), [], False),
        (pp.make_predicate("non_empty"), [1], True),
        (pp.make_predicate("length_min", value=2), "ab", True),
        (pp.make_predicate("length_max", value=2), "abc", False),
        (pp.make_predicate("length_exact", value=2), "ab", True),
        (pp.make_predicate("charset", charset="ascii_digits"), "12", True),
        (pp.make_predicate("charset", charset="ascii_digits"), "1a", False),
        (pp.make_predicate("charset", charset="ascii_digits"), 12, None),
        (pp.make_predicate("no_whitespace"), "a b", False),
        (pp.make_predicate("no_leading_zero"), "01", False),
        (pp.make_predicate("no_leading_zero"), "0", True),
        (pp.make_predicate("numeric_min", bound=1.0, inclusive=True), 0,
         False),
        (pp.make_predicate("numeric_max", bound=3.0, inclusive=False), 3,
         False),
        (pp.make_predicate("numeric_integral"), 2.0, True),
        (pp.make_predicate("numeric_integral"), 2.5, False),
        (pp.make_predicate("fixed_format", pattern="[0-9]{2}:[0-9]{2}"),
         "12:34", True),
        (pp.make_predicate("fixed_format", pattern="[0-9]{2}:[0-9]{2}"),
         "12:3", False),
        (pp.make_predicate("fixed_format", pattern="[0-9]{2}:[0-9]{2}"),
         12, None),
    ]
    for predicate, value, expected in checks:
        assert pp.evaluate_predicate(predicate, value) is expected, (
            predicate, value)
    detail = pp.evaluate_value(
        [pp.make_predicate("type", types=("int",), allow_none=False),
         pp.make_predicate("numeric_min", bound=1.0, inclusive=True)], 0)
    assert detail["ok"] is False
    assert pp.evaluate_predicates(
        [pp.make_predicate("charset", charset="ascii_digits"),
         pp.make_predicate("no_whitespace")], "12") is True
    assert pp.evaluate_predicates(
        [pp.make_predicate("fixed_format", pattern="[0-9]{2}")], "12") is True


def test_descriptor_extraction_generic_families():
    numeric = pp.extract_param_domain("v", "int (not bool) >= 1")
    kinds = {p.kind for p in numeric.predicates}
    assert {"type", "not_bool", "numeric_min"} <= kinds
    assert numeric.unmodeled == ()
    assert pp.evaluate_predicates(numeric.predicates, 2) is True
    assert pp.evaluate_predicates(numeric.predicates, 0) is False
    assert pp.evaluate_predicates(numeric.predicates, True) is False

    digits = pp.extract_param_domain("v", "non-empty string of ASCII digits 0-9")
    assert digits.unmodeled == ()
    assert pp.evaluate_predicates(digits.predicates, "123") is True
    assert pp.evaluate_predicates(digits.predicates, "") is False
    assert pp.evaluate_predicates(digits.predicates, "12a") is False

    container = pp.extract_param_domain("v", "list of ints")
    assert container.unmodeled == ()
    assert pp.evaluate_predicates(container.predicates, [1, 2]) is True
    assert pp.evaluate_predicates(container.predicates, [1, "a"]) is False
    assert pp.evaluate_predicates(container.predicates, (1, 2)) is False

    pair = pp.extract_param_domain(
        "v", "list or tuple of (a, b) pairs with int endpoints")
    pkinds = {p.kind for p in pair.predicates}
    assert {"container_outer", "container_arity", "container_element"} <= pkinds
    assert pair.unmodeled == ()
    assert pp.evaluate_predicates(pair.predicates, [(1, 2)]) is True
    assert pp.evaluate_predicates(pair.predicates, [(1, 2, 3)]) is False
    assert pp.evaluate_predicates(pair.predicates, [(1, "a")]) is False


def test_natural_language_format_paraphrases_are_generic():
    cases = [
        ("str with four colon-separated numeric fields",
         "12:34:56:78", ["12:34:56", "12-34-56-78"]),
        ("str with four numeric fields separated by colons",
         "12:34:56:78", ["12:34:56", "12:34:56:78:90"]),
        ("str with three numeric parts joined by slashes",
         "7/11/13", ["7/11", "7-11-13"]),
        ("str with five underscore-separated alphanumeric tokens",
         "a1_b2_c3_d4_e5", ["a1_b2_c3", "a1-b2-c3-d4-e5"]),
        ("str with two hyphen-separated letter groups",
         "abc-def", ["abc", "abc-def-ghi"]),
        ("str with exactly 4 ASCII digits", "2048", ["204", "20a4"]),
        ("str with between 2 and 5 ASCII letters", "abc",
         ["a", "abcdef"]),
        ("str with optional leading '#' followed by one or more digits",
         "#451", ["##451", "45a"]),
        ("str containing one or more digits with optional trailing '%'",
         "451%", ["45a", "%%"]),
        ("str with optional leading '#', exactly two digits, optional "
         "trailing '%'", "#45%", ["#4%", "#456%"]),
    ]
    for desc, valid, invalids in cases:
        pd = pp.extract_param_domain("v", desc)
        fixed = [p for p in pd.predicates if p.kind == "fixed_format"]
        assert len(fixed) == 1, (desc, pd)
        assert pd.unmodeled == (), (desc, pd.unmodeled)
        assert pp.evaluate_predicate(fixed[0], valid) is True, desc
        for invalid in invalids:
            assert pp.evaluate_predicate(fixed[0], invalid) is False, (
                desc, invalid)
    optional_suffix = pp.extract_param_domain(
        "v", "str containing one or more digits with optional trailing '%'")
    suffix_fixed = [p for p in optional_suffix.predicates
                    if p.kind == "fixed_format"]
    assert len(suffix_fixed) == 1
    assert pp.evaluate_predicate(suffix_fixed[0], "45") is True
    assert pp.evaluate_predicate(suffix_fixed[0], "451%") is True
    assert pp.evaluate_predicate(suffix_fixed[0], "45a") is False
    # Equivalent paraphrase wording yields the same modeled pattern.
    first = pp.extract_param_domain(
        "v", "str with four colon-separated numeric fields")
    second = pp.extract_param_domain(
        "v", "str with four numeric fields separated by colons")
    pattern_a = next(p.get("pattern") for p in first.predicates
                     if p.kind == "fixed_format")
    pattern_b = next(p.get("pattern") for p in second.predicates
                     if p.kind == "fixed_format")
    assert pattern_a == pattern_b


def test_explicit_structured_and_regex_formats_parse():
    templated = pp.extract_param_domain(
        "tag", "str in format `[A-Z]{2}:[0-9]{2}`")
    fixed = [p for p in templated.predicates if p.kind == "fixed_format"]
    assert len(fixed) == 1 and templated.unmodeled == ()
    assert pp.evaluate_predicate(fixed[0], "AB:12") is True
    assert pp.evaluate_predicate(fixed[0], "ab:12") is False
    assert pp.evaluate_predicate(fixed[0], "AB:1") is False

    structured = pp.extract_param_domain(
        "tag", {"type": "str", "format": "^[A-Z]{2}-[0-9]{3}$"})
    fixed = [p for p in structured.predicates if p.kind == "fixed_format"]
    assert len(fixed) == 1 and structured.unmodeled == ()
    assert pp.evaluate_predicate(fixed[0], "XY-987") is True
    assert pp.evaluate_predicate(fixed[0], "XY-98") is False

    invalid_spec = pp.extract_param_domain(
        "tag", "str", format_spec={"format": "["})
    assert not any(p.kind == "fixed_format" for p in invalid_spec.predicates)
    assert invalid_spec.unmodeled

    entry = _contract(
        "tag", ["ValueError: invalid input"],
        signature="op(tag)", parameters={"tag": "str"})["exports"][0]
    entry["parameter_formats"] = {"tag": "[a-z]{3}[0-9]{2}"}
    domain = vg.extract_validation_domain(entry)
    tag_domain = domain.param("tag")
    assert tag_domain is not None
    fixed = [p for p in tag_domain.predicates if p.kind == "fixed_format"]
    assert len(fixed) == 1 and not tag_domain.unmodeled
    assert domain.unparsed == ()
    assert pp.evaluate_predicate(fixed[0], "abc12") is True
    assert pp.evaluate_predicate(fixed[0], "abc1") is False

    code = (
        "import pytest\nfrom pkg.api import op\n"
        "@pytest.mark.parametrize('tag', ['abc12'])\n"
        "def test_case(tag):\n"
        "    with pytest.raises(ValueError):\n"
        "        op(tag)\n")
    res = vg.validation_grounding_problems(
        _tests(code), {"exports": [entry]})
    assert res["ok"] is False
    assert res["blocking"][0]["rule"] == "ungrounded_exception_row"


def test_ambiguous_or_unrelated_prose_is_advisory_not_blocking():
    ambiguous = [
        "format with digits",
        "str with format with digits",
        "str value formatted clearly",
        "str with three parts joined by periods",
        "str with canonical integer string with optional prefix",
        "str with four colon-separated numeric fields with checksum suffix",
    ]
    for desc in ambiguous:
        pd = pp.extract_param_domain("v", desc)
        assert not any(p.kind == "fixed_format" for p in pd.predicates), desc
        assert pd.unmodeled, desc
    assert vg.parse_grammar_from_text("format with digits") is None
    assert vg.parse_grammar_from_text("str with format with digits") is None
    assert vg.parse_grammar_from_text(
        "str with four colon-separated numeric fields with checksum suffix"
    ) is None

    for desc, value in (("str with format with digits", "abc123"),
                        ("str of at least 2 characters in custom layout",
                         "abc")):
        res = _parametrize_rows(desc, f"[{value!r}]")
        assert res["ok"] is True, (desc, res)
        assert res["blocking"] == [], (desc, res)
        assert [w["rule"] for w in res["warnings"]] == [
            "ambiguous_validation_contract"], (desc, res)


def test_explicit_length_charset_and_bound_violations_are_grounded():
    cases = [
        ("non-empty string of ASCII digits 0-9",
         "['', '12a', '1 2']"),
        ("int (not bool) >= 1", "[0, -1, True, '1']"),
        ("list of ints", "[[1, 'a'], 'abc', (1, 2)]"),
        ("non-empty list of ints", "[[]]"),
    ]
    for desc, values in cases:
        res = _parametrize_rows(desc, values)
        assert res["ok"] is True, (desc, res)
        assert res["blocking"] == [], (desc, res)
        assert res["warnings"] == [], (desc, res)
        assert res["stats"]["grounded"] == len(eval(values)), (desc, res)


def test_valid_rows_in_raises_context_block_when_domain_fully_modeled():
    cases = [
        ("int (not bool) >= 1", "[5]"),
        ("list of ints", "[[1, 2]]"),
        ("list or tuple of (a, b) pairs with int endpoints", "[[(1, 2)]]"),
        ("str of ASCII digits 0-9 with length at most 4", "['123']"),
    ]
    for desc, values in cases:
        res = _parametrize_rows(desc, values)
        assert res["ok"] is False, (desc, res)
        assert len(res["blocking"]) == 1, (desc, res)
        issue = res["blocking"][0]
        assert issue["rule"] == "ungrounded_exception_row", (desc, issue)
        assert issue["row"] and issue["call"] and issue["clauses"], issue
        assert "predicate_evidence" in issue and issue["row_index"] == 0
        assert res["warnings"] == [], (desc, res)


def test_invented_upper_bound_on_unbounded_digits_is_caught():
    desc = "non-empty string of ASCII digits 0-9"
    res = _parametrize_rows(
        desc, "['98765432109876543210']",
        ["ValueError: non-str, empty, or non-ASCII digits"])
    assert res["ok"] is False
    assert [b["rule"] for b in res["blocking"]] == [
        "invented_invalid_input_bound"]
    issue = res["blocking"][0]
    assert issue["row"] == {"v": "98765432109876543210"}
    assert "clauses" in issue and issue["row_index"] == 0


def test_unbounded_grammar_valid_row_is_caught_but_unparsed_grammar_warns():
    desc = "str with four colon-separated numeric fields"
    valid_code = "31415926535897932384:7:11:13"
    res = _parametrize_rows(desc, f"[{valid_code!r}]")
    assert res["ok"] is False, res
    assert res["blocking"][0]["rule"] == "invented_invalid_input_bound"
    malformed = _parametrize_rows(desc, "['7:11:13:17:19']")
    assert malformed["ok"] is True and malformed["blocking"] == [], malformed
    assert malformed["stats"]["grounded"] == 1
    # Unparseable layout prose stays advisory (never blocks).
    unknown = _parametrize_rows(
        "str of exact length 5 with custom separator layout", "['ab-cd']")
    assert unknown["ok"] is True
    assert unknown["blocking"] == []
    assert [w["rule"] for w in unknown["warnings"]] == [
        "ambiguous_validation_contract"]


def test_explicit_rejection_predicates_ground_and_valid_rows_block():
    desc = "label string; must be a str"
    refusal_variants = [
        ["ValueError: non-str, empty/blank, longer than 6 characters, "
         "or non-ASCII alphanumeric"],
        ["ValueError: not a str, blank or empty, maximum of 6 chars, "
         "or non-ASCII alnum"],
    ]
    for raises in refusal_variants:
        bad = _parametrize_rows(desc, "['', 'a'*7, 'a-b', ' a']", raises)
        assert bad["ok"] is True and bad["warnings"] == [], (raises, bad)
        assert bad["stats"]["grounded"] == 4, (raises, bad)
        good = vg.validation_grounding_problems(
            _tests(_raises_code("'abc123'", parametrize=False)),
            _contract(desc, raises))
        assert good["ok"] is False, (raises, good)
        assert good["blocking"][0]["rule"] == "ungrounded_exception_row"
        assert good["blocking"][0]["expected_exceptions"] == ["ValueError"]


def test_unmodeled_prose_and_unparsed_rejection_only_warn():
    code = _raises_code("'abc'", parametrize=False)
    res = vg.validation_grounding_problems(_tests(code), _contract("str"))
    assert res["ok"] is True and res["blocking"] == []
    assert [w["rule"] for w in res["warnings"]] == [
        "ambiguous_validation_contract"]
    assert res["warnings"][0]["reasons"]
    other = vg.validation_grounding_problems(
        _tests(_raises_code("5", parametrize=False)),
        _contract("int (not bool) >= 1", [
            "ValueError: raises when the value has repeated neighbours"]))
    assert other["ok"] is True and other["blocking"] == []
    assert [w["rule"] for w in other["warnings"]] == [
        "ambiguous_validation_contract"]
    semantic = pp.extract_param_domain(
        "v", "list of ints sorted ascending")
    assert semantic.unmodeled


def test_dynamic_rows_are_skipped_without_findings():
    code = (
        "import pytest\nfrom pkg.api import op\n"
        "def test_case():\n"
        "    with pytest.raises(ValueError):\n"
        "        op(compute())\n"
        "    value = compute()\n"
        "    with pytest.raises(ValueError):\n"
        "        op(value)\n")
    res = vg.validation_grounding_problems(
        _tests(code), _contract("int (not bool) >= 1"))
    assert res["ok"] is True
    assert res["blocking"] == [] and res["warnings"] == []
    assert res["stats"]["dynamic_skipped"] == 2
    assert res["evidence"] == []


def test_loop_rows_and_container_call_binding_are_enumerated():
    grounded_code = (
        "import pytest\nfrom pkg.api import op\n"
        "def test_case():\n"
        "    for bad in [0, -1, True]:\n"
        "        with pytest.raises(ValueError):\n"
        "            op(bad)\n")
    grounded = vg.validation_grounding_problems(
        _tests(grounded_code), _contract("int (not bool) >= 1"))
    assert grounded["ok"] is True
    assert grounded["stats"]["grounded"] == 3
    blocking_code = grounded_code.replace("[0, -1, True]", "[1, 3]")
    blocking = vg.validation_grounding_problems(
        _tests(blocking_code), _contract("int (not bool) >= 1"))
    assert blocking["ok"] is False
    assert len(blocking["blocking"]) == 2
    assert [b["row"] for b in blocking["blocking"]] == [
        {"v": 1}, {"v": 3}]


def test_invariant_grounding_and_unparsed_invariant_clauses():
    inv_grammar = [{
        "id": "I1", "target": "pkg.api:op", "covers": ["op"],
        "statement": ("op requires code in the form `[a-z]{3}:[0-9]{2}`; "
                      "otherwise raises ValueError")}]
    entry = _contract("str", [], signature="op(code)",
                      parameters={"code": "str"})["exports"][0]
    good_code = (
        "import pytest\nfrom pkg.api import op\n"
        "def test_case():\n"
        "    with pytest.raises(ValueError):\n"
        "        op('abc:12')\n")
    res = vg.validation_grounding_problems(
        _tests(good_code), {"exports": [entry]}, invariants=inv_grammar)
    assert res["ok"] is False
    assert res["blocking"][0]["rule"] == "ungrounded_exception_row"
    bad = vg.validation_grounding_problems(
        _tests(good_code.replace("'abc:12'", "'abc:1'")),
        {"exports": [entry]}, invariants=inv_grammar)
    assert bad["ok"] is True and bad["stats"]["grounded"] == 1
    inv_unparsed = [{
        "id": "I2", "target": "pkg.api:op",
        "statement": "op rejects values with repeated neighbours with ValueError"}]
    warned = vg.validation_grounding_problems(
        _tests(good_code.replace("'abc:12'", "'abc'")),
        {"exports": [_contract("str", [])["exports"][0]]},
        invariants=inv_unparsed)
    assert warned["ok"] is True and warned["blocking"] == []
    assert [w["rule"] for w in warned["warnings"]] == [
        "ambiguous_validation_contract"]


def test_dedup_sorting_caps_and_feature_disable():
    code = _raises_code("[1, 2]")
    contract = _contract("int (not bool) >= 1")
    first = vg.validation_grounding_problems(_tests(code), contract)
    second = vg.validation_grounding_problems(_tests(code), contract)
    assert first == second
    assert len(first["blocking"]) == 2
    capped = vg.validation_grounding_problems(
        _tests(code), contract,
        features={"validation_grounding_max_findings": 1})
    assert len(capped["blocking"]) == 1
    assert capped["stats"]["findings_truncated"] == 1
    duplicate = vg.validation_grounding_problems(
        _tests(code, "test_case") * 2, contract)
    assert len(duplicate["blocking"]) == 2
    disabled = vg.validation_grounding_problems(
        _tests(code), contract, features={"validation_grounding": False})
    assert disabled["ok"] is True and disabled["blocking"] == []
    assert disabled["evidence"] == []


def test_evidence_rendering_and_clause_names_are_stable():
    ctx = {"_has_grammar": False,
           "x": {"container": False, "pair": False, "rows": False}}
    clause = vg.parse_rejection_clause(
        "ValueError: non-str or longer than 3 characters", ["x"], ctx)
    assert clause.exception_names == ("ValueError",)
    assert clause.unparsed is False
    assert {p.kind for p in clause.predicates} >= {
        "type", "length_max"}
    domain = vg.extract_validation_domain(
        _contract("non-empty string of ASCII digits 0-9")["exports"][0])
    rendered = pp.render_domain_evidence(domain, {"v": ("12", True)})
    assert "row(v=12)" in rendered
    assert "ascii_digits" in rendered
    assert "clause" in pp.render_clause_evidence(domain)
    assert pp.stable_diagnostic_key("r", "t", "f(1)", {"x": 1}) == (
        "r|t|f(1)|{'x': 1}")
