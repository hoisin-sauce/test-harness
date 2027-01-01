"""CPU tests for bounded call observations and masked-negative isolation."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "buildchain")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.invariant.support import negative_isolation as ni  # noqa: E402
from harness.invariant.support import public_predicates as pp  # noqa: E402
from harness.invariant.support import test_observations as to  # noqa: E402


def _contract(parameters: dict, raises=None, *, symbol="call",
              module="pkg.mod", signature=None, examples=None) -> dict:
    entry = {
        "module": module, "symbol": symbol, "kind": "function",
        "signature": signature or f"{symbol}({', '.join(parameters)})",
        "parameters": parameters,
        "raises": raises if raises is not None else ["ValueError if invalid"],
        "behavior": [],
    }
    if examples is not None:
        entry["examples"] = examples
    return {"exports": [entry]}


def _suite(pos_code: str = "", neg_code: str = "", *,
           test_name="test_positive", neg_name="test_negative",
           metadata=None) -> list[dict]:
    tests = []
    if pos_code:
        entry = {
            "name": test_name,
            "code": "import pytest\nfrom pkg.mod import call\n" + pos_code,
        }
        if metadata:
            entry.update(metadata)
        tests.append(entry)
    if neg_code:
        tests.append({
            "name": neg_name,
            "code": "import pytest\nfrom pkg.mod import call\n" + neg_code,
        })
    return tests


def _domain(contract: dict):
    domains = pp.extract_validation_domains(contract)
    assert domains
    return next(iter(domains.values()))


def _eval(contract: dict, params: dict) -> dict:
    return ni.evaluate_domain_values(_domain(contract), params)


def _parse_source(value: str):
    if value == "set()":
        return set()
    return ast.literal_eval(value)


def _assert_witness_isolates(contract: dict, mutation: dict) -> None:
    assert mutation.get("validated") is True
    assert mutation.get("preserves_other_predicates") is True
    params = {k: _parse_source(v)
              for k, v in mutation["parameters_source"].items()}
    evaluation = _eval(contract, params)
    assert evaluation["complete"] is True
    assert evaluation["undecided_ids"] == []
    assert set(evaluation["violated_ids"]) == set(
        mutation["violated_predicate_ids"])
    assert len(evaluation["violated_ids"]) == 1


def _predicate(contract: dict, needle: str) -> dict:
    domain = _domain(contract)
    entries = ni._predicate_entries(domain)
    for entry in entries:
        if needle in entry["render"]:
            return entry
    raise AssertionError(f"missing predicate {needle!r}")


def _status(result: dict, predicate_needle: str, parameter: str | None = None
            ) -> str:
    for item in result["predicates"]:
        if predicate_needle in item["predicate"] and (
                parameter is None or item["parameter"] == parameter):
            return str(item["status"])
    raise AssertionError(f"missing status for {predicate_needle!r}")


def test_observations_resolve_parametrize_loops_metadata_and_assertions():
    contract = _contract(
        {"x": "an integer", "scale": "an integer"}, raises=[],
        signature="call(x, scale=2)")
    code = (
        "import pytest\n"
        "from pkg.mod import call\n"
        "@pytest.mark.parametrize('x, expected', [(2, 4), (5, 10)])\n"
        "def test_rows(x, expected):\n"
        "    result = call(x, scale=2)\n"
        "    assert result == expected\n"
        "def test_loop():\n"
        "    for value in [1, 2]:\n"
        "        assert call(value) == value * 2\n"
    )
    tests = [{"name": "test_case", "code": code,
              "covers": ["c1", "c2"], "intent": "intent one"}]
    report = to.report_call_observations(tests, contract)
    observations = report["observations"]
    assert len(observations) == 4
    rows = [o for o in observations if o["function"] == "test_rows"]
    assert sorted(o["params"]["x"] for o in rows) == [2, 5]
    assert all(o["params"]["scale"] == 2 for o in rows)
    assert all(o["omitted"] == [] for o in rows)
    assert all(o["defaulted"] == [] for o in rows)
    assert all(o["assertion_lines"] == [6] for o in rows)
    assert all(o["covers"] == ["c1", "c2"] for o in rows)
    assert all(o["intent"] == "intent one" for o in rows)
    assert all(o["symbol"] == "pkg.mod:call" for o in rows)
    assert all("result = call" in o["code_context"] for o in rows)
    loops = [o for o in observations if o["function"] == "test_loop"]
    assert sorted(o["params"]["x"] for o in loops) == [1, 2]
    assert all(o["omitted"] == ["scale"] for o in loops)
    assert all(o["defaulted"] == ["scale"] for o in loops)
    assert all(o["assertion_lines"] == [9] for o in loops)
    assert all(o["negative"] is False for o in observations)
    assert report["stats"]["observations"] == 4


def test_observations_dynamic_negative_try_except_helper_and_caps():
    contract = _contract(
        {"x": "an integer", "scale": "an integer"}, raises=["ValueError"],
        signature="call(x, scale=2)")
    code = (
        "import pytest\n"
        "from pkg.mod import call\n"
        "def _check(v):\n"
        "    assert call(v) == 6\n"
        "def test_helper():\n"
        "    _check(3)\n"
        "def test_dynamic(provided):\n"
        "    with pytest.raises(ValueError):\n"
        "        call(provided)\n"
        "def test_try():\n"
        "    try:\n"
        "        call(0)\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    tests = [{"name": "test_case", "code": code}]
    observations = to.collect_call_observations(tests, contract)
    assert len(observations) == 3
    helper = [o for o in observations if o.function == "_check"][0]
    assert helper.params == {"x": 3, "scale": 2}
    assert helper.assertion_lines == (4,)
    assert helper.negative is False
    dynamic = [o for o in observations if o.function == "test_dynamic"][0]
    assert dynamic.negative is True
    assert dynamic.raises is True
    assert dynamic.concrete is False
    assert "x" in dynamic.unresolved
    assert dynamic.exceptions == ("ValueError",)
    assert 8 in dynamic.assertion_lines
    try_obs = [o for o in observations if o.function == "test_try"][0]
    assert try_obs.negative is True
    assert try_obs.params == {"x": 0, "scale": 2}
    assert try_obs.exceptions == ("ValueError",)
    capped = to.report_call_observations(
        tests, contract, features={
            "test_observations_max_rows_per_call": 1,
            "test_observations_max_calls_per_test": 2,
            "test_observations_max_observations": 1,
        })
    assert len(capped["observations"]) == 1
    assert capped["stats"]["observations_truncated"] >= 1


def test_outer_container_mask_raw_string_and_dict_vs_isolating_collections():
    contract = _contract({"items": "a list of pairs (a, b) of strings"})
    positive = (
        "def test_positive():\n"
        "    assert call([('a', 'b')])\n"
    )
    features = {"negative_isolation_missing": False}
    raw_string = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call('ab')\n"
    )
    result = ni.negative_isolation_problems(
        _suite(positive, raw_string), contract, features=features)
    assert result["ok"] is True
    assert _status(result, "container_outer") == "isolated"
    raw_dict = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call({})\n"
    )
    result_dict = ni.negative_isolation_problems(
        _suite(positive, raw_dict), contract, features=features)
    assert result_dict["ok"] is True
    assert _status(result_dict, "container_outer") == "isolated"
    tuple_rows = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call((('a', 'b'),))\n"
    )
    result_tuple = ni.negative_isolation_problems(
        _suite(positive, tuple_rows), contract, features=features)
    assert result_tuple["ok"] is True
    assert _status(result_tuple, "container_outer") == "isolated"
    list_or_tuple = _contract(
        {"items": "a list or tuple of pairs (a, b) of strings"})
    set_pairs = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call(set([('a', 'b')]))\n"
    )
    result_set = ni.negative_isolation_problems(
        _suite(positive, set_pairs), list_or_tuple, features=features)
    assert result_set["ok"] is True
    assert _status(result_set, "container_outer") == "isolated"


def test_row_type_equal_width_string_bytes_and_tuple_masks():
    contract = _contract({"rows": "a list of tuples"})
    positive = (
        "def test_positive():\n"
        "    assert call([(1, 2)])\n"
    )
    negative = (
        "def test_string_row():\n"
        "    with pytest.raises(ValueError):\n"
        "        call(['12'])\n"
        "def test_bytes_row():\n"
        "    with pytest.raises(ValueError):\n"
        "        call([b'12'])\n"
    )
    result = ni.negative_isolation_problems(
        _suite(positive, negative), contract,
        features={"negative_isolation_missing": False})
    assert result["ok"] is False
    masked = [x for x in result["blocking"]
              if x["rule"] == "masked_negative"
              and "types=(tuple)" in x["target_predicate"]]
    assert masked
    assert any("scope=row" in item for item in
               masked[0]["concurrent_predicates"])
    assert masked[0]["tests"] == ["test_negative"]
    _assert_witness_isolates(contract, masked[0]["suggested_mutation"])
    row_contract = _contract({"rows": "a list of lists of ints"})
    domain = _domain(row_contract)
    target = [entry for entry in ni._predicate_entries(domain)
              if "container_element" in entry["render"]
              and "types=(list)" in entry["render"]
              and "scope=row" in entry["render"]]
    assert target
    target_id = target[0]["id"]
    for mask_value in (["12"], [b"12"], [(1, 2)]):
        evaluation = ni.evaluate_domain_values(domain, {"rows": mask_value})
        assert target_id in evaluation["violated_ids"]
        assert len(evaluation["violated_ids"]) >= 2
    list_rows_negative = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call(['12'])\n"
        "    with pytest.raises(ValueError):\n"
        "        call([b'12'])\n"
        "    with pytest.raises(ValueError):\n"
        "        call([(1, 2)])\n"
    )
    subsumed = ni.negative_isolation_problems(
        _suite("def test_positive():\n    assert call([[1, 2]])\n",
               list_rows_negative),
        row_contract, features={"negative_isolation_missing": False})
    assert subsumed["ok"] is True
    assert any(x["rule"] == "masked_negative_unwitnessed"
               for x in subsumed["warnings"])


def test_fixed_format_separator_isolation_and_missing_synthesis():
    contract = _contract(
        {"code": "a string of 3 dot-separated numeric components"})
    positive = (
        "def test_positive():\n"
        "    assert call('12.34.56')\n"
    )
    negative = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call('12.34-56')\n"
    )
    isolated = ni.negative_isolation_problems(
        _suite(positive, negative), contract,
        features={"negative_isolation_missing": False})
    assert isolated["ok"] is True
    assert _status(isolated, "fixed_format") == "isolated"
    missing = ni.negative_isolation_problems(_suite(positive), contract)
    assert missing["ok"] is False
    issue = [x for x in missing["blocking"]
             if x["rule"] == "missing_predicate_negative"
             and "fixed_format" in x["target_predicate"]]
    assert issue
    mutation = issue[0]["suggested_mutation"]
    assert mutation["template"] == "fixed_format"
    _assert_witness_isolates(contract, mutation)
    assert mutation["value"] != "12.34.56"
    explicit_spec = _contract(
        {"code": "a string of 3 dot-separated numeric components"})
    probe_only = [{
        "name": "test_probe",
        "code": ("from pkg.mod import call\n"
                 "def test_probe():\n"
                 "    assert call(compute()) == 1\n"),
    }]
    spec_result = ni.negative_isolation_problems(probe_only, explicit_spec)
    spec_issue = [x for x in spec_result["blocking"]
                  if x["rule"] == "missing_predicate_negative"
                  and "fixed_format" in x["target_predicate"]]
    assert spec_issue
    spec_mutation = spec_issue[0]["suggested_mutation"]
    assert isinstance(spec_mutation["value"], str)
    _assert_witness_isolates(explicit_spec, spec_mutation)


def test_multi_parameter_invalid_invalid_is_not_isolating():
    contract = _contract({
        "a": "a string of ASCII digits", "b": "a string of ASCII digits"})
    positive = (
        "def test_positive():\n"
        "    assert call('123', '456')\n"
    )
    negative = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call('abc', 'def')\n"
    )
    result = ni.negative_isolation_problems(
        _suite(positive, negative), contract,
        features={"negative_isolation_missing": False})
    assert result["ok"] is False
    masked = [x for x in result["blocking"]
              if x["rule"] == "masked_negative"]
    assert len(masked) == 2
    assert {x["parameter"] for x in masked} == {"a", "b"}
    for issue in masked:
        other = "b" if issue["parameter"] == "a" else "a"
        assert any(other in label for label in issue["concurrent_predicates"])
        _assert_witness_isolates(contract, issue["suggested_mutation"])
    assert _status(result, "charset", "a") == "masked"
    assert _status(result, "charset", "b") == "masked"


def test_endpoint_type_including_unhashable_container_and_synthesis():
    contract = _contract({"items": "a list of pairs (a, b) of strings"})
    positive = (
        "def test_positive():\n"
        "    assert call([('a', 'b')])\n"
    )
    negative = (
        "def test_negative():\n"
        "    with pytest.raises(ValueError):\n"
        "        call([([], 'b')])\n"
    )
    isolated = ni.negative_isolation_problems(
        _suite(positive, negative), contract,
        features={"negative_isolation_missing": False})
    assert isolated["ok"] is True
    assert _status(isolated, "pair_endpoint") == "isolated"
    missing = ni.negative_isolation_problems(_suite(positive), contract)
    issue = [x for x in missing["blocking"]
             if x["rule"] == "missing_predicate_negative"
             and "pair_endpoint" in x["target_predicate"]]
    assert issue
    mutation = issue[0]["suggested_mutation"]
    _assert_witness_isolates(contract, mutation)
    value = _parse_source(mutation["parameters_source"]["items"])
    assert any(isinstance(endpoint, (list, dict))
               for row in value for endpoint in row)


def test_subsumed_unresolved_and_non_authoritative_are_advisory():
    integer_contract = _contract({"x": "an integer"})
    subsumed = ni.negative_isolation_problems(
        _suite("def test_positive():\n    assert call(3)\n",
               "def test_negative():\n"
               "    with pytest.raises(ValueError):\n"
               "        call(0.5)\n"),
        integer_contract)
    assert subsumed["ok"] is True
    assert any(x["rule"] == "masked_negative_unwitnessed"
               for x in subsumed["warnings"])
    assert all(x["rule"] != "masked_negative"
               for x in subsumed["blocking"])
    unresolved = ni.negative_isolation_problems(
        _suite("def test_positive():\n    assert call(3)\n",
               "def test_negative():\n"
               "    value = compute()\n"
               "    with pytest.raises(ValueError):\n"
               "        call(value)\n"),
        integer_contract)
    assert unresolved["ok"] is True
    assert any(x["rule"] == "unresolved_negative_observation"
               for x in unresolved["warnings"])
    assert _status(unresolved, "type") == "unknown"
    advisory_contract = _contract({"x": "a string of ASCII digits"},
                                  raises=[])
    advisory = ni.negative_isolation_problems(
        _suite("def test_positive():\n    assert call('123')\n",
               "def test_negative():\n"
               "    with pytest.raises(ValueError):\n"
               "        call('abc')\n"),
        advisory_contract)
    assert advisory["ok"] is True
    assert advisory["predicates"]
    assert all(item["authoritative"] is False
               for item in advisory["predicates"])
    assert all(item["status"] in ("advisory", "advisory_masked",
                                  "advisory_isolated")
               for item in advisory["predicates"])


def test_missing_negative_metadata_is_not_trusted_and_caps_deterministic():
    contract = _contract({"x": "a string of ASCII digits"})
    tests = _suite(
        "def test_positive():\n    assert call('123')\n",
        metadata={"covers": ["c1"], "intent": "intent one"})
    result = ni.negative_isolation_problems(tests, contract)
    assert result["ok"] is False
    issue = [x for x in result["blocking"]
             if x["rule"] == "missing_predicate_negative"
             and "charset" in x["target_predicate"]]
    assert issue
    assert issue[0]["test"] == "test_positive"
    _assert_witness_isolates(contract, issue[0]["suggested_mutation"])
    again = ni.negative_isolation_problems(tests, contract)
    assert result == again
    disabled = ni.negative_isolation_problems(
        tests, contract, features={"negative_isolation": False})
    assert disabled["ok"] is True
    assert disabled["blocking"] == []
    pair_contract = _contract({
        "a": "a string of ASCII digits", "b": "a string of ASCII digits"})
    masked = ni.negative_isolation_problems(
        _suite("def test_positive():\n    assert call('123', '456')\n",
               "def test_negative():\n"
               "    with pytest.raises(ValueError):\n"
               "        call('abc', 'def')\n"),
        pair_contract, features={"negative_isolation_missing": False,
                                 "negative_isolation_max_findings": 1})
    assert len(masked["blocking"]) == 1
    assert masked["stats"]["findings_truncated"] == 1
