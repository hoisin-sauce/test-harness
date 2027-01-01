"""Synthetic CPU tests for sanitized baseline-failure triage routing."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.design import baseline_triage as bt  # noqa: E402


ASSERT_CODE = (
    "from mypkg.core import add\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
)
ASSERT_TAIL = (
    "tests/test_add.py:3: in test_add\n"
    "    assert add(2, 3) == 5\n"
    "mypkg/core.py:2: in add\n"
    "    return 999123  # IMPL_SECRET_SOURCE\n"
    "E   assert 999123 == 5\n"
)
HELPER_CODE = (
    "def _make():\n"
    "    return int('not-a-number')\n"
    "def test_helper():\n"
    "    _make()\n"
)
HELPER_TAIL = (
    "tests/test_helper.py:2: in _make\n"
    "    return int('not-a-number')\n"
    "tests/test_helper.py:4: in test_helper\n"
    "    _make()\n"
    "E   ValueError: invalid literal\n"
)


def _entry(name, tail="", *, rc=1, ok=False, guards=None, flaky=False,
           path=None):
    return {
        "name": name,
        "path": path or f"tests/test_{name}.py",
        "guards": list(guards or []),
        "flaky": flaky,
        "baseline": {"ok": ok, "rc": rc, "tail": tail},
    }


def _triage(entries, tests=None, **kwargs):
    inv = {"id": "I1", "statement": "add returns the sum",
           "target": "mypkg.core:add"}
    return bt.triage_baseline_failures(
        tests or [], entries, invariants=[inv], **kwargs)


def test_routes_structural_local_and_retry_later():
    syntax_code = "def test_bad(:\n    assert True\n"
    tests = [
        {"name": "test_syntax", "code": syntax_code},
        {"name": "test_helper", "code": HELPER_CODE},
        {"name": "test_param", "code": "def test_param(x):\n    assert x\n"},
        {"name": "test_guard", "code": "def test_guard():\n    assert True\n"},
        {"name": "test_timeout", "code": "def test_timeout():\n    pass\n"},
        {"name": "test_flaky", "code": "def test_flaky():\n    pass\n"},
    ]
    entries = [
        _entry("test_syntax", "SyntaxError: invalid syntax"),
        _entry("test_helper", HELPER_TAIL),
        _entry("test_param",
               "ERROR collecting tests/test_param.py\n"
               "E   TypeError: bad parametrize ids"),
        _entry("test_guard", guards=["guard rejected: line 1: bad"]),
        _entry("test_timeout", "timeout after 5s", rc=None),
        _entry("test_flaky", "", ok=True, rc=0, flaky=True),
    ]
    out = _triage(entries, tests)
    by_name = {item["test"]: item for item in out["entries"]}
    assert by_name["test_syntax"]["route"] == "structural_local"
    assert by_name["test_syntax"]["failure_kind"] == "syntax"
    assert by_name["test_syntax"]["local_line"] == 1
    assert by_name["test_syntax"]["local_excerpt"]
    assert by_name["test_helper"]["route"] == "structural_local"
    assert by_name["test_helper"]["error_class"] == "ValueError"
    assert by_name["test_helper"]["local_line"] == 2
    assert "int('not-a-number')" in by_name["test_helper"]["local_excerpt"]
    assert by_name["test_param"]["route"] == "structural_local"
    assert by_name["test_guard"]["route"] == "structural_local"
    assert by_name["test_guard"]["error_class"] == "GuardError"
    assert by_name["test_timeout"]["route"] == "retry_later"
    assert by_name["test_timeout"]["failure_kind"] == "timeout"
    assert by_name["test_flaky"]["route"] == "retry_later"
    assert by_name["test_flaky"]["failure_kind"] == "flaky"
    assert out["route_counts"]["structural_local"] == 4
    assert out["route_counts"]["retry_later"] == 2
    json.dumps(out, sort_keys=True)


def test_assertion_without_public_evidence_is_sanitized_no_actuals():
    tests = [{"name": "test_add", "code": ASSERT_CODE}]
    entries = [_entry("test_add", ASSERT_TAIL)]
    out = _triage(entries, tests)
    entry = out["entries"][0]
    assert entry["route"] == "no_public_evidence"
    assert entry["failure_kind"] == "assertion"
    assert entry["error_class"] == "AssertionError"
    assert entry["local_line"] == 3
    assert entry["public_quote"] == ""
    assert entry["repairable"] is False
    text = json.dumps(out, sort_keys=True)
    for forbidden in ("999123", "IMPL_SECRET_SOURCE", "return 999123",
                      "E   assert", "mypkg/core.py"):
        assert forbidden not in text, forbidden
    assert "assert add(2, 3) == 5" in entry["local_excerpt"]


def test_target_exception_frame_is_not_structural_local():
    code = (
        "from mypkg.core import parse\n"
        "def test_parse():\n"
        "    assert parse(1) == 2\n"
    )
    tail = (
        "tests/test_parse.py:3: in test_parse\n"
        "    assert parse(1) == 2\n"
        "mypkg/core.py:7: in parse\n"
        "    raise ValueError('TARGET_SECRET_VALUE')\n"
        "E   ValueError: TARGET_SECRET_VALUE\n"
    )
    out = _triage([_entry("test_parse", tail)],
                  [{"name": "test_parse", "code": code}])
    entry = out["entries"][0]
    assert entry["failure_kind"] == "exception"
    assert entry["route"] == "no_public_evidence"
    assert entry["error_class"] == "ValueError"
    text = json.dumps(out, sort_keys=True)
    assert "TARGET_SECRET_VALUE" not in text
    assert "mypkg/core.py" not in text


def test_public_lens_requires_explicit_grounded_public_evidence():
    tests = [{"name": "test_add", "code": ASSERT_CODE}]
    entries = [_entry("test_add", ASSERT_TAIL)]

    no_evidence = _triage(entries, tests)
    assert no_evidence["entries"][0]["route"] == "no_public_evidence"

    bad = _triage(entries, tests, audit_meta={"findings": [{
        "test_name": "test_add", "spec_quote": "add returns the sum",
        "grounded": False, "message": "contains 999123 actual",
    }]})
    assert bad["entries"][0]["route"] == "no_public_evidence"
    assert bad["entries"][0]["public_quote"] == ""

    wrong_test = _triage(entries, tests, audit_meta={"findings": [{
        "test_name": "test_other", "spec_quote": "unrelated quote",
        "grounded": True,
    }]})
    assert wrong_test["entries"][0]["route"] == "no_public_evidence"

    public = _triage(entries, tests, audit_meta={"findings": [{
        "test_name": "test_add", "spec_quote": "add returns the sum",
        "grounded": True, "lens": "public_contract",
        "message": "actual 999123 leaked here",
    }]})
    item = public["entries"][0]
    assert item["route"] == "public_lens"
    assert item["public_quote"] == "add returns the sum"
    assert item["public_evidence_kind"] == "public_contract"
    assert item["repairable"] is True
    text = json.dumps(public, sort_keys=True)
    assert "999123" not in text
    assert "leaked here" not in text

    spec_quote = _triage(entries, tests, spec={
        "quotes": {"test_add": "public spec: sum equals expected"}})
    assert spec_quote["entries"][0]["route"] == "public_lens"
    assert spec_quote["entries"][0]["public_quote"] == (
        "public spec: sum equals expected")

    preflight_quote = _triage(entries, tests, audit_meta={
        "preflight": {"blocking": [{
            "test": "test_add", "rule": "contradictory_result_assertions",
            "public_quote": "sum is defined as arithmetic addition",
        }]}})
    assert preflight_quote["entries"][0]["route"] == "public_lens"
    assert preflight_quote["entries"][0]["public_quote"] == (
        "sum is defined as arithmetic addition")


def test_repair_candidate_envelope_public_evidence_and_one_round():
    tests = [
        {"name": "test_syntax", "code": "def test_syntax(:\n    pass\n"},
        {"name": "test_add", "code": ASSERT_CODE},
    ]
    entries = [
        _entry("test_syntax", "SyntaxError: invalid syntax"),
        _entry("test_add", ASSERT_TAIL),
    ]
    triage = _triage(entries, tests, audit_meta={"findings": [{
        "test_name": "test_add", "spec_quote": "add returns the sum",
        "grounded": True, "lens": "public_contract",
    }]})
    prov = triage["provenance"]
    assert prov["max_repair_rounds"] == 1
    assert prov["max_reevaluations"] == 1
    assert prov["observed_actuals_used"] is False
    assert prov["implementation_source_used"] is False

    structural = bt.repair_candidate(
        triage, "test_syntax",
        patch={"kind": "syntax", "content": "SECRET_PATCH_CONTENT"})
    assert structural["allowed"] is True
    assert structural["patch_authorized"] is True
    assert structural["requires_public_evidence"] is False
    assert structural["one_round"]["max_repair_rounds"] == 1
    assert structural["one_round"]["rounds_remaining"] == 1
    assert structural["provenance"]["one_round"] is True
    assert "SECRET_PATCH_CONTENT" not in json.dumps(structural)

    exhausted = bt.repair_candidate(
        triage, "test_syntax", patch_kind="syntax", round_index=1)
    assert exhausted["allowed"] is False
    assert exhausted["patch_authorized"] is False
    assert exhausted["one_round"]["exhausted"] is True
    assert exhausted["one_round"]["rounds_remaining"] == 0

    # Changing an expectation on a structural route still needs public
    # evidence and is refused without it.
    no_quote = bt.repair_candidate(
        triage, "test_syntax", patch_kind="expected_value")
    assert no_quote["requires_public_evidence"] is True
    assert no_quote["missing_evidence"] is True
    assert no_quote["patch_authorized"] is False

    public = bt.repair_candidate(
        triage, "test_add", patch_kind="expected_value")
    assert public["route"] == "public_lens"
    assert public["patch_authorized"] is True
    assert public["public_quote"] == "add returns the sum"
    assert public["requires_public_evidence"] is True
    assert public["missing_evidence"] is False

    # A public-lens route without a quote fails closed.
    quote_missing = bt.repair_candidate(
        {"entries": [{"test": "test_x", "failure_kind": "assertion",
                      "route": "public_lens", "public_quote": ""}]},
        "test_x", patch_kind="expected_value")
    assert quote_missing["allowed"] is False
    assert quote_missing["patch_authorized"] is False
    assert quote_missing["missing_evidence"] is True

    # No-public-evidence route is report-only.
    no_public = bt.repair_candidate(
        _triage([_entry("test_add", ASSERT_TAIL)], [tests[1]]),
        "test_add", patch_kind="expected_value")
    assert no_public["route"] == "no_public_evidence"
    assert no_public["allowed"] is False
    assert no_public["patch_authorized"] is False

    # Fitting an expected value to observed output is always refused.
    observed = bt.repair_candidate(
        triage, "test_add", patch_kind="observed_result")
    assert observed["allowed"] is False
    assert observed["patch_authorized"] is False
    assert observed["provenance"]["forbidden_patch"] is True
    observed2 = bt.repair_candidate(
        triage, "test_add",
        patch={"kind": "expected_value", "source": "observed",
               "value": "999123"})
    assert observed2["patch_authorized"] is False
    assert "999123" not in json.dumps(observed2)

    # Only whitelisted sanitized envelope fields are returned.
    allowed_keys = {
        "test", "failure_kind", "route", "error_class", "local_line",
        "local_excerpt", "public_quote", "patch_kind", "allowed",
        "patch_authorized", "requires_public_evidence", "missing_evidence",
        "one_round", "provenance",
    }
    assert set(structural) <= allowed_keys
    assert set(public) <= allowed_keys


def test_run_case_records_baseline_triage_without_audit(tmp_path, monkeypatch):
    for _p in (str(ROOT / "tools"), str(ROOT / "buildchain")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import design_heldout_bench as dh
    monkeypatch.delenv("DESIGN_HELDOUT_TEST_AUDIT", raising=False)
    case = next(c for c in dh.discover_cases()
                if c["id"] == "H2_discount_cents")
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case), evaluation_mode="blind",
        run_root=tmp_path / "triage_pass")
    triage = report.get("baseline_triage") or {}
    assert triage.get("failing_tests") == 0
    assert triage.get("entries") == []
    assert (report.get("execution") or {}).get("baseline_triage") == triage
    audit = (report.get("generated_tests") or {}).get("test_audit") or {}
    assert not audit.get("called")


def test_run_case_failing_baseline_is_triaged_and_sanitized(tmp_path, monkeypatch):
    for _p in (str(ROOT / "tools"), str(ROOT / "buildchain")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import design_heldout_bench as dh
    import invariant_tests as it
    monkeypatch.delenv("DESIGN_HELDOUT_TEST_AUDIT", raising=False)
    case = next(c for c in dh.discover_cases()
                if c["id"] == "H2_discount_cents")

    def evaluate_fn(rec, impl_ws, work_root, **kwargs):
        res = dict(it.validate_one(rec, impl_ws, work_root, **kwargs))
        entries = [dict(t) for t in (res.get("tests") or [])]
        if entries:
            first = dict(entries[0])
            baseline = dict(first.get("baseline") or {})
            baseline.update({
                "ok": False, "rc": 1,
                "tail": ("tests/test_x.py:5: in test_x\n"
                         "    assert target(2) == 5\n"
                         "E   AssertionError: SECRET_ACTUAL=999"),
            })
            first["baseline"] = baseline
            first["baseline_failure_kind"] = "assertion"
            entries[0] = first
            res["tests"] = entries
        return res

    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case), evaluation_mode="blind",
        run_root=tmp_path / "triage_fail", evaluate_fn=evaluate_fn)
    triage = report.get("baseline_triage") or {}
    assert triage.get("failing_tests", 0) >= 1
    assert triage.get("entries")
    assert (report.get("execution") or {}).get("baseline_triage") == triage
    assert "SECRET_ACTUAL" not in json.dumps(triage)


def test_triage_deterministic_bounded_and_round_provenance():
    tests = [{"name": f"test_{i}", "code": "def test_x():\n    pass\n"}
             for i in range(70)]
    entries = [
        _entry(f"test_{i}",
               f"tests/test_{i}.py:2: in test_x\n"
               "E   TypeError: local error")
        for i in range(70)
    ]
    first = _triage(entries, tests)
    second = _triage(list(reversed(entries)), list(reversed(tests)))
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True)
    assert len(first["entries"]) == bt.MAX_CLASSIFIED
    assert first["failing_tests"] == 70
    assert first["truncated"] is True

    after_round = _triage(entries[:2], tests, audit_meta={
        "baseline_triage_round": 1})
    assert after_round["provenance"]["round_index"] == 1
    assert after_round["provenance"]["repair_allowed"] is False
    assert all(not e["repairable"] for e in after_round["entries"])
