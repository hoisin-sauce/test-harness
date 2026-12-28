"""Shared contract-predicate and production/benchmark parity controls."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
for p in (str(TOOLS), str(BUILDCHAIN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import design_contract as dc  # noqa: E402
import design_heldout_bench as dh  # noqa: E402
import design_heldout_cases as hc  # noqa: E402
import design_heldout_controls as ctl  # noqa: E402
from harness.design import contract_eval as ce  # noqa: E402


def test_shared_raises_parser_and_matcher_semantics():
    parsed = ce.parse_raises_entry("ValueError: when capacity is invalid")
    assert parsed["names"] == ["ValueError"]
    assert ce.parse_raises_entry("SourceError when retries run out")["names"] == [
        "SourceError"]
    parsed = ce.parse_raises_entry(
        "SourceError may be raised after retries are exhausted")
    assert parsed["names"] == ["SourceError"]
    assert parsed["out_of_contract"] is True  # modal note retained separately
    explicit = ce.parse_raises_entry(
        {"exception": "TypeError", "out_of_contract": True})
    assert explicit["explicit_out_of_contract"] is True
    assert ce.declared_raises_names([{"exception": "TypeError",
                                      "out_of_contract": True}]) == []

    assert ce.raises_match(["SourceError: exhausted"],
                           ["SourceError when retries run out"]) is True
    assert ce.raises_match(["SourceError: exhausted"], []) is False
    assert ce.raises_match(["SourceError: exhausted"],
                           ["SourceError: exhausted", "ValueError: bad"]) is False
    # A contract with no declared own raises tolerates built-ins only.
    assert ce.raises_match([], ["ValueError: invalid"]) is True
    assert ce.raises_match([], ["GhostError: invalid"]) is False


def test_shared_constant_signature_testability_and_surface_predicates():
    assert ce.constant_values_equal(
        {"429": None, "500": None, "502": None, "503": None, "504": None},
        [429, 500, 502, 503, 504], "set") is True
    assert ce.constant_values_equal([503, 429, 500, 502, 504],
                                    [429, 500, 502, 503, 504],
                                    "set") is True
    assert ce.constant_values_equal([0.2, 0.1], [0.1, 0.2], "tuple") is False
    assert ce.constant_values_equal([0.1, 0.2], [0.1, 0.2], "tuple") is True

    assert ce.signature_matches(
        "get_with_retries(client, url, *, sleep=lambda s: None, retries=2)",
        "get_with_retries(client, url, *, sleep=lambda s: None, retries=2)"
    ) is True
    assert ce.signature_matches(
        "get_with_retries(client, url, sleep=None, retries=2)",
        "get_with_retries(client, url, *, sleep=lambda s: None, retries=2)"
    ) is False
    assert ce.signature_matches("not-a-signature()", "f(x)") is False

    assert ce.testability_rule_ok(["pure in-memory"], []) is False
    assert ce.testability_rule_ok(
        ["inject fake clock callable; no real time"], ["pure"]) is False
    assert ce.testability_rule_ok(
        ["inject fake clock callable; no real time"],
        ["inject fake clock; no real time"]) is True
    assert ce.testability_rule_ok(["pure in-memory"], ["pure"]) is True

    actual = {"exports": [
        {"module": "pkg.mod", "symbol": "f", "kind": "function"},
    ]}
    expected = {"exports": [
        {"module": "pkg.mod", "symbol": "f", "kind": "function"},
    ]}
    assert ce.required_exports_match(actual, expected)["ok"] is True
    extra_builtin = copy.deepcopy(actual)
    extra_builtin["exports"].append({
        "module": "builtins", "symbol": "ValueError", "kind": "exception"})
    assert ce.required_exports_match(extra_builtin, expected)["ok"] is True
    assert ce.required_exports_match(
        extra_builtin, expected, "strict")["ok"] is False
    extra_public = copy.deepcopy(actual)
    extra_public["exports"].append({
        "module": "pkg.mod", "symbol": "extra", "kind": "function"})
    res = ce.required_exports_match(extra_public, expected)
    assert res["ok"] is False and res["extra"] == ["pkg.mod:extra"]
    missing = copy.deepcopy(expected)
    missing["exports"].append({
        "module": "pkg.mod", "symbol": "g", "kind": "function"})
    assert ce.required_exports_match(actual, missing)["ok"] is False


def test_shared_target_validation_and_obligation_facts():
    contract = dh.reference_contract(next(
        c for c in dh.discover_cases() if c["id"] == "H6_interval_merge"))
    assert ce.invariant_target_problem(
        "rangepkg.intervals:merge_intervals", contract) == ""
    assert "empty" in ce.invariant_target_problem("", contract)
    assert "module:symbol" in ce.invariant_target_problem("merge_intervals",
                                                         contract)
    assert "declared" in ce.invariant_target_problem(
        "rangepkg.intervals:ghost", contract)
    assert ce.invariant_target_problem("rangepkg/intervals.py") == ""

    ob = {
        "facts": [
            {"op": "export_present", "module": "rangepkg.intervals",
             "symbol": "merge_intervals"},
            {"op": "signature_matches", "module": "rangepkg.intervals",
             "symbol": "merge_intervals",
             "signature": "merge_intervals(spans)"},
            {"op": "raises_includes", "module": "rangepkg.intervals",
             "symbol": "merge_intervals", "exception": "ValueError"},
        ]
    }
    assert ce.grade_obligation_facts(ob, contract)["ok"] is True
    bad = copy.deepcopy(contract)
    bad["exports"][0]["raises"] = []
    assert ce.grade_obligation_facts(ob, bad)["ok"] is False


def test_contract_check_allows_abbreviations_and_declared_module_refs(
        tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "mod.py").write_text(
        "def fn(x):\n    return x\n", encoding="utf-8")
    task = {"spec": ["fn(x) returns x"], "required_files": ["pkg/mod.py"],
            "visible_test_paths": []}
    contract = {
        "exports": [{
            "module": "pkg.mod", "symbol": "fn", "kind": "function",
            "signature": "fn(x)", "parameters": {"x": "value"},
            "returns": "x", "raises": [], "behavior": ["returns x"],
            "testability": "pure in-memory function",
        }],
        "testability": ["pure in-memory function; no I/O"],
    }
    invariants = [{
        "id": "I1",
        "statement": "fn(x) returns x; e.g. pkg.mod is the containing module",
        "contract_refs": ["fn"],
        "target": "pkg.mod:fn",
    }]
    fails = [f for f in dc.contract_check(
        contract, invariants, task, ws) if f.get("ok") is False]
    assert not any(f.get("id") == "invariant_contract_unknown"
                   for f in fails), fails


def test_production_and_benchmark_agree_on_shared_contract_controls(tmp_path):
    for case in dh.discover_cases():
        ws = dh.materialise_planner(case, tmp_path / case["id"])
        task = hc.public_task(case)
        design_obj = dh.reference_design(case)
        reqs = design_obj["requirements"]
        tests = design_obj["tests"]
        contract = copy.deepcopy(design_obj["api_contract"])

        # Reference contract accepted by both the production check and grader.
        assert dh.grade_contract(case, contract)["ok"] is True
        prod_fails = [f for f in dc.contract_check(
            contract, design_obj["invariants"], task, ws,
            requirements=reqs, tests=tests) if f.get("ok") is False]
        assert prod_fails == [], (case["id"], prod_fails)

        # Alternative representational encodings accepted by both.
        alt_control = next(c for c in ctl.contract_positive_variants()
                           if c["case_id"] == case["id"]
                           and c["kind"] == "valid_contract"
                           and "alt_representation" in c["id"])
        alt = alt_control["contract"]
        assert dh.grade_contract(case, alt)["ok"] is True
        alt_fails = [f for f in dc.contract_check(
            alt, design_obj["invariants"], task, ws,
            requirements=reqs, tests=tests) if f.get("ok") is False]
        assert alt_fails == [], (case["id"], alt_fails)

        # Shared invalid controls rejected with consistent predicate outcomes.
        controls = []
        empty_test = copy.deepcopy(alt)
        empty_test["testability"] = []
        controls.append(("empty_testability", empty_test))
        extra = copy.deepcopy(alt)
        extra["exports"].append({
            "module": alt["exports"][0]["module"],
            "symbol": "undeclared_extra_helper", "kind": "function",
            "signature": "undeclared_extra_helper()", "parameters": {},
            "returns": "None", "raises": [], "behavior": ["extra"],
            "contract_refs": ["R1"], "testability": "pure in-memory"})
        controls.append(("extra_public_export", extra))
        bad_sig = copy.deepcopy(alt)
        sig = str(bad_sig["exports"][0].get("signature") or "fn()")
        pos = sig.rfind(")")
        bad_sig["exports"][0]["signature"] = (
            sig[:pos] + ", extra=1" + sig[pos:] if pos > 0
            else sig + "(extra=1)")
        controls.append(("wrong_signature", bad_sig))
        no_param = copy.deepcopy(alt)
        for exp in no_param["exports"]:
            params = exp.get("parameters") or {}
            if exp.get("signature") and params:
                params.pop(next(iter(params)))
                break
        controls.append(("missing_parameter_purpose", no_param))
        unknown_raise = copy.deepcopy(alt)
        unknown_raise["exports"][0]["raises"] = list(
            unknown_raise["exports"][0].get("raises") or []) + [
                "GhostError: undeclared"]
        controls.append(("unknown_raises", unknown_raise))
        empty_behavior = copy.deepcopy(alt)
        empty_behavior["exports"][0]["behavior"] = []
        controls.append(("empty_behavior", empty_behavior))

        for label, cand in controls:
            bench_fail = not dh.grade_contract(case, cand)["ok"]
            prod_fail = any(
                f.get("ok") is False for f in dc.contract_check(
                    cand, design_obj["invariants"], task, ws,
                    requirements=reqs, tests=tests))
            assert bench_fail is True, (case["id"], label, "bench accepted")
            assert prod_fail is True, (case["id"], label, "prod accepted")
