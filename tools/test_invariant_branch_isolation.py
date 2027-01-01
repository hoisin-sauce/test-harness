"""CPU tests for generic public branch-isolation obligations and audit lens."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import invariant_tests as it  # noqa: E402
from harness.design import test_audit as ta  # noqa: E402
from harness.invariant import prompts as pr  # noqa: E402
from harness.invariant.support import branch_audit as ba  # noqa: E402
from harness.invariant.support import branch_isolation as bi  # noqa: E402
from harness.invariant.support import case_coverage as ccov  # noqa: E402
from harness.invariant.support import case_obligations as co  # noqa: E402
from harness.invariant.support import contract_card  # noqa: E402
from harness.invariant.support import invariant_contract as ic  # noqa: E402
from harness.invariant.support import test_sizing as ts  # noqa: E402


def _contract(behavior: list[str] | None = None,
              symbol: str = "classify") -> dict:
    return {
        "exports": [{
            "module": "tpkg.mod", "symbol": symbol, "kind": "function",
            "signature": f"{symbol}(key)",
            "parameters": {"key": "input value"},
            "returns": "bool",
            "raises": [],
            "behavior": list(behavior or []),
            "contract_refs": [],
        }],
        "testability": ["pure in-memory"],
    }


def _inv(statement: str, inv_id: str = "I1",
         symbol: str = "classify") -> dict:
    return {"id": inv_id, "statement": statement,
            "target": f"tpkg.mod:{symbol}", "covers": [symbol]}


def test_explicit_branch_extraction_is_neutral_and_verbatim():
    statement = (
        "lookup(key) returns True when key is the first member; "
        "raises ValueError and leaves state unchanged when key is absent; "
        "scale(x) returns 0 when x < 0")
    contract = _contract(
        ["returns False when key is the last member"], symbol="lookup")
    inv = {"id": "I1", "statement": statement,
           "target": "tpkg.mod:lookup", "covers": ["lookup"]}
    exps = bi.extract_branch_expectations(contract, inv)
    assert exps
    fields = {"id", "parent_id", "condition_text", "outcome_text",
              "background_preconditions", "state_observation",
              "variation_axis", "source_ref"}
    for exp in exps:
        assert fields <= set(exp.as_dict())
        assert isinstance(exp, bi.BranchExpectation)
        assert exp.condition_text and exp.outcome_text
        assert exp.condition_text in statement or any(
            b for b in contract["exports"][0]["behavior"]
            if exp.condition_text in b or exp.outcome_text in b)
        assert exp.source_ref
    by_condition = {e.condition_text: e for e in exps}
    first = next(e for c, e in by_condition.items()
                 if c == "key is the first member")
    assert first.variation_axis == "position"
    assert first.outcome_text == "lookup(key) returns True"
    assert "key is absent" in first.background_preconditions
    absent = next(e for c, e in by_condition.items()
                  if c == "key is absent")
    assert absent.outcome_text == (
        "raises ValueError and leaves state unchanged")
    assert absent.state_observation
    assert absent.variation_axis == "membership"
    scale = next(e for c, e in by_condition.items() if c == "x < 0")
    assert scale.variation_axis == "boundary"
    assert not scale.state_observation
    last = next(e for c, e in by_condition.items()
                if c == "key is the last member")
    assert last.variation_axis == "position"


def test_ambiguous_or_noisy_public_prose_fails_closed():
    for prose in (
            "lookup(key) may return something depending on the input",
            "lookup(key) handles edge cases in some manner",
            "returns True if a if b",
            "returns True if a else False",
            "otherwise maybe works",
            "if , then",
    ):
        assert bi.parse_condition_outcome(prose) is None, prose
        assert bi.extract_branch_expectations(None, _inv(prose)) == [], prose
    contract = _contract(["performs validation as appropriate"])
    assert bi.branch_obligations(
        bi.extract_branch_expectations(contract, None)) == []
    assert ba.derive_branch_table(
        ["ambiguous prose with no explicit branch"],
        contract, [_inv("ambiguous prose with no explicit branch")]) == []


def test_unless_is_unsupported_and_never_generates_a_false_branch():
    text = "classify(key) returns False unless key is valid"
    assert bi.parse_condition_outcome(text) is None
    assert bi.extract_branch_expectations(None, _inv(text)) == []
    mixed = ("classify(key) returns True when key is enabled; "
             "classify(key) returns False unless key is valid")
    exps = bi.extract_branch_expectations(None, _inv(mixed))
    assert [e.condition_text for e in exps] == ["key is enabled"]


def test_rendered_obligations_include_guidance_without_inventing_axes():
    contract = _contract([])
    inv = _inv("classify(key) returns 1 when key is enabled")
    exps = bi.extract_branch_expectations(contract, inv)
    assert exps and exps[0].variation_axis is None
    assert not exps[0].state_observation
    assert "state/unchanged-state observation" not in bi.isolation_text(
        exps[0])
    assert "representative position variations" not in bi.isolation_text(
        exps[0])

    obligations = co.derive_case_obligations(contract, inv)
    branch_obs = [ob for ob in obligations if ob.get("kind") == "branch"]
    assert branch_obs
    matrix = co.render_case_matrix(obligations)
    assert "branch isolation guidance" in matrix
    assert "key is enabled" in matrix
    assert "sole deciding condition" in matrix
    card = contract_card.render_contract_api_card(contract, inv)
    assert "branch isolation guidance" in card
    assert "key is enabled" in card

    stmt_obs = ic.statement_obligations(inv)
    stmt_branch = [ob for ob in stmt_obs if ob.get("kind") == "branch"]
    assert stmt_branch and stmt_branch[0]["required"] is True
    stmt_card = ic.statement_obligation_card(stmt_obs, blind=True)
    assert "BRANCH ISOLATION GUIDANCE" in stmt_card
    assert "key is enabled" in stmt_card
    assert "I1:branch:" in stmt_card


def test_case_coverage_checks_explicit_branch_mapping_only():
    contract = _contract(["returns True when key is the first member"])
    inv = _inv("classify(key) returns True when key is the first member")
    obligations = co.derive_case_obligations(contract, inv)
    branch_ids = [ob["id"] for ob in obligations
                  if ob.get("kind") == "branch"]
    assert branch_ids
    code = "def test_branch():\n    assert classify('a') is True\n"
    mapped = [{"name": "test_branch", "kind": "positive", "code": code,
               "covers": branch_ids, "intent": branch_ids[0]}]
    res = ccov.case_coverage_problems(mapped, contract, invariant=inv)
    assert not any(x.get("rule") == "missing_branch_obligation"
                   for x in res["blocking"])
    missing = [{"name": "test_branch", "kind": "positive", "code": code,
                "covers": ["I1:clause:1"], "intent": "I1:clause:1"}]
    res_missing = ccov.case_coverage_problems(
        missing, contract, invariant=inv)
    assert any(x.get("rule") == "missing_branch_obligation"
               for x in res_missing["blocking"])

    # Contract behavior and invariant text expressing the same branch with
    # different subject wording yield one obligation, and statement branch
    # IDs (I1:branch:N) map to the corresponding case branch obligation.
    dup_contract = _contract(["returns True when key is the first member"])
    dup_inv = _inv("classify(key) returns True when key is the first member")
    dup_obs = co.derive_case_obligations(dup_contract, dup_inv)
    dup_branch = [ob for ob in dup_obs if ob.get("kind") == "branch"]
    assert len(dup_branch) == 1, dup_branch
    stmt_branch_ids = [ob["id"] for ob in ic.statement_obligations(dup_inv)
                       if ob.get("kind") == "branch"]
    assert len(stmt_branch_ids) == 1
    stmt_id = stmt_branch_ids[0]
    direct_mapped = [{
        "name": "test_branch", "kind": "positive", "code": code,
        "covers": [stmt_id], "intent": stmt_id,
    }]
    assert bi.branch_mapping_problems(dup_obs, direct_mapped) == []
    res_stmt = ccov.case_coverage_problems(
        direct_mapped, dup_contract, invariant=dup_inv)
    assert not any(x.get("rule") == "missing_branch_obligation"
                   for x in res_stmt["blocking"]), res_stmt
    unrelated = [{
        "name": "test_branch", "kind": "positive", "code": code,
        "covers": ["I1:clause:1"], "intent": "I1:clause:1",
    }]
    dup_problems = bi.branch_mapping_problems(dup_obs, unrelated)
    assert len(dup_problems) == 1, dup_problems
    assert dup_problems[0]["rule"] == "missing_branch_obligation"

    ambiguous_inv = _inv(
        "classify(key) may behave depending on the input", inv_id="I2")
    res_amb = ccov.case_coverage_problems(
        [{"name": "test_a", "kind": "positive", "code": code,
          "covers": ["I2:clause:1"], "intent": "I2:clause:1"}],
        _contract([]), invariant=ambiguous_inv)
    assert not any(x.get("rule") == "missing_branch_obligation"
                   for x in res_amb["blocking"])

    sizing = ts.check_test_structure(
        mapped, [inv], require_metadata=True, contract=contract)
    assert not any(x.get("rule") == "unknown_obligation"
                   for x in sizing["blocking"])
    assert not any(x.get("rule") == "uncovered_obligation"
                   for x in sizing["blocking"])


def test_generation_prompts_fold_in_branch_isolation_guidance():
    combined_sys = (pr.GENERATOR_SYS + "\n"
                    + pr.BLIND_GENERATOR_SYS).lower()
    for phrase in ("sole deciding condition", "non-triggering",
                   "no masking", "unchanged state", "membership",
                   "identity", "ordering", "position", "parameterize",
                   "one row per distinct decision branch"):
        assert phrase in combined_sys, phrase
    blind_user = it.build_blind_generation_prompt(
        _inv("classify(key) returns True when key is the first member"), 2
    )[1]["content"].lower()
    for phrase in ("sole deciding condition", "no masking", "unchanged state",
                   "positions", "parameterize", "one row per distinct"):
        assert phrase in blind_user, phrase
    tmp_ws = ROOT
    inv = it.normalize_invariants(
        [_inv("classify(key) returns True when key is the first member")])[0]
    sourced = it.build_generation_prompt(
        inv, tmp_ws, 1, include_source=False, include_api_card=False)
    system = sourced[0]["content"].lower()
    assert "sole deciding condition" in system
    assert "non-triggering" in system
    assert "position" in system


def test_prompt_modules_registered_and_frozen_line_caps_hold():
    import test_oracle_free_hygiene as hygiene
    assert ("harness/invariant/support/branch_isolation.py"
            in hygiene.BLIND_PROMPT_MODULES)
    assert ("harness/invariant/support/branch_audit.py"
            in hygiene.BLIND_PROMPT_MODULES)
    counts = {
        "harness/invariant/prompts.py": 1027,
        "harness/design/test_audit.py": 2946,
        "harness/invariant/support/branch_isolation.py": 1000,
        "harness/invariant/support/branch_audit.py": 1000,
    }
    for rel, cap in counts.items():
        lines = len((ROOT / rel).read_text(encoding="utf-8").splitlines())
        assert lines <= cap, (rel, lines, cap)


def test_semantic_audit_prompt_folds_branch_isolation_lens():
    text = ta.SEMANTIC_CHECK_SYS.lower()
    for phrase in ("branch-isolation lens", "sole deciding condition",
                   "non-triggering", "no masking", "unchanged-state",
                   "membership", "ordering", "identity", "position",
                   "spec_violating_passes_tests", "spec_quote",
                   "test_names", "counterexample", "problem", "minimal fix",
                   "uncertain", "omit"):
        assert phrase in text, phrase
    inv = _inv("classify(key) returns True when key is the first member")
    msgs = ta._semantic_messages(
        ["classify(key) returns True when key is the first member"],
        _contract([]), [inv], [])
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert "PUBLIC BRANCH TABLE" in user
    assert "key is the first member" in user
    assert "classification" not in user
    amb_user = ta._semantic_messages(
        ["ambiguous prose about behavior"], _contract([]),
        [_inv("ambiguous prose about behavior")], [])[1]["content"]
    assert "none explicitly derivable" in amb_user


def _audit_fixture():
    spec = ["classify(key) returns True when key is the first member; "
            "raises ValueError and leaves state unchanged when key is absent."]
    contract = _contract([])
    inv = _inv(
        "classify(key) returns True when key is the first member; "
        "raises ValueError and leaves state unchanged when key is absent")
    tests = [
        {"name": "test_classify_first", "kind": "positive",
         "code": ("def test_classify_first():\n"
                  "    items = ['a', 'b']\n"
                  "    assert classify(items[0]) is True\n")},
        {"name": "test_classify_absent", "kind": "negative",
         "code": ("def test_classify_absent():\n"
                  "    import pytest\n"
                  "    state = []\n"
                  "    with pytest.raises(ValueError):\n"
                  "        classify(state)\n")},
    ]
    return spec, contract, inv, tests


def _branch_finding():
    return {
        "lens": "spec_violating_passes_tests",
        "test_names": ["test_classify_absent"],
        "spec_quote": ("raises ValueError and leaves state unchanged when "
                       "key is absent"),
        "counterexample": ("an implementation that raises TypeError for all "
                           "inputs still passes the current masked rejection "
                           "test"),
        "problem": ("rejection only occurs in a state already rejected by a "
                    "different precondition and the documented state is not "
                    "asserted"),
        "fix": ("add an isolated rejection row where the stated condition is "
                "the sole deciding condition and assert the documented "
                "unchanged state"),
    }


def _audit_chat(findings: list[dict], semantic_meta: dict | None = None):
    calls: list[dict] = []

    def chat(messages, n):
        system = messages[0]["content"]
        user = messages[1]["content"] if len(messages) > 1 else ""
        calls.append({"system": system, "user": user})
        if "semantic test correctness verifier" in system:
            payload: dict = {"findings": findings}
            if semantic_meta is not None:
                payload["branch_isolation"] = semantic_meta
            return {"content": json.dumps(payload), "timings": {}}
        if "adversarial test-suite auditor" in system:
            return {"content": json.dumps({"findings": []}), "timings": {}}
        if "patch safety reviewer" in system:
            return {"content": json.dumps({
                "verdict": "approve",
                "reason": "isolated branch and state assertion follow quote",
                "patches": [{
                    "name": "test_classify_absent",
                    "verdict": "approve",
                    "reason": "adds documented unchanged-state assertion",
                    "spec_quote": ("raises ValueError and leaves state "
                                   "unchanged when key is absent"),
                    "changes_behavior": False,
                    "removes_existing_check": False,
                    "expected_derivations": [{
                        "claim": "assert state == [] after rejection",
                        "steps": [
                            "Simulate classify(state) raising ValueError",
                            "Public text states state remains unchanged",
                        ],
                        "computed": "[]",
                        "matches_patch": True,
                    }],
                }],
            }), "timings": {}}
        return {"content": json.dumps({"patches": [{
            "name": "test_classify_absent",
            "code": ("def test_classify_absent():\n"
                     "    import pytest\n"
                     "    state = []\n"
                     "    with pytest.raises(ValueError):\n"
                     "        classify(state)\n"
                     "    assert state == []\n"),
        }]}), "timings": {}}

    return chat, calls


def test_scripted_semantic_audit_branch_isolation_finding_flows():
    spec, contract, inv, tests = _audit_fixture()
    chat, calls = _audit_chat(
        [_branch_finding()],
        semantic_meta={"explicit_branches": 2, "isolated": 1,
                       "masked": ["test_classify_absent"]})
    patched, meta = ta.run_test_audit(
        chat, spec, contract, [inv], tests,
        it.json_obj_lenient, it.ast_problems, guard=True)
    sem_calls = [c for c in calls
                 if "semantic test correctness verifier" in c["system"]]
    assert sem_calls
    assert "PUBLIC BRANCH TABLE" in sem_calls[0]["user"]
    assert "key is the first member" in sem_calls[0]["user"]
    assert meta["findings_total"] >= 1
    assert meta["findings"][0]["lens"] == "spec_violating_passes_tests"
    assert meta["findings"][0]["test_names"] == ["test_classify_absent"]
    assert meta["semantic_findings_kept"] == 1
    assert meta["revision_called"] is True
    assert meta["guard_called"] is True
    assert meta["guard_verdicts"]
    assert meta["patches_applied"]
    assert "assert state == []" in patched[1]["code"]
    summary = meta.get("branch_isolation") or {}
    assert summary and any(
        (entry.get("fields") or {}).get("explicit_branches") == 2
        for entry in summary.values())


def test_scripted_semantic_audit_positive_control_no_finding():
    spec, contract, inv, tests = _audit_fixture()
    chat, calls = _audit_chat([], semantic_meta={"explicit_branches": 2,
                                                 "isolated": 2})
    out, meta = ta.run_test_audit(
        chat, spec, contract, [inv], tests,
        it.json_obj_lenient, it.ast_problems, guard=True)
    assert [t["name"] for t in out] == [t["name"] for t in tests]
    assert meta["findings"] == []
    assert meta["revision_called"] is False
    assert meta["patches_applied"] == []
    assert meta.get("branch_isolation")
    # Optional metadata is ignored safely when absent.
    chat2, _calls2 = _audit_chat([])
    out2, meta2 = ta.run_test_audit(
        chat2, spec, contract, [inv], tests,
        it.json_obj_lenient, it.ast_problems, guard=True)
    assert [t["name"] for t in out2] == [t["name"] for t in tests]
    assert meta2["findings"] == []
    assert meta2.get("branch_isolation") == {}


def test_scripted_semantic_audit_ambiguous_text_omits_findings():
    spec = ["ambiguous prose with no explicit condition or outcome"]
    contract = _contract([])
    inv = _inv("ambiguous prose with no explicit condition or outcome")
    tests = [{"name": "test_something", "kind": "positive",
              "code": "def test_something():\n    assert True\n"}]
    chat, calls = _audit_chat([])
    out, meta = ta.run_test_audit(
        chat, spec, contract, [inv], tests,
        it.json_obj_lenient, it.ast_problems, guard=True)
    sem_calls = [c for c in calls
                 if "semantic test correctness verifier" in c["system"]]
    assert sem_calls
    assert "none explicitly derivable" in sem_calls[0]["user"]
    assert meta["findings"] == []
    assert out == tests
    assert meta.get("branch_isolation") == {}
    assert ba.derive_branch_table(spec, contract, [inv]) == []


def test_branch_metadata_normalization_is_compact_and_safe():
    assert ba.normalize_branch_metadata(None) == {}
    assert ba.normalize_branch_metadata(3) == {"value": 3}
    assert ba.normalize_branch_metadata("summary") == {"summary": "summary"}
    nested = ba.normalize_branch_metadata({
        "explicit_branches": 2, "items": list(range(20)),
        "nested": {"a": {"b": {"c": 1}}}, "long": "x" * 500})
    fields = nested["fields"]
    assert fields["explicit_branches"] == 2
    assert len(fields["items"]) <= 12
    assert len(fields["long"]) <= 240
    merged = ba.merge_branch_metadata({"1": {"value": 1}}, 2, {})
    assert merged == {"1": {"value": 1}}
    merged2 = ba.merge_branch_metadata({}, 1, {"branch_isolation": None})
    assert merged2 == {}


def test_branch_and_statement_cards_keep_required_ids_with_long_prose():
    clauses = "; ".join(
        f"classify(key) returns {i} when key is the position_{i} member"
        for i in range(8))
    inv = _inv(clauses)
    exps = bi.extract_branch_expectations(None, inv, max_items=12)
    assert len(exps) == 8
    rendered = bi.render_branch_isolation(exps, max_chars=900)
    for exp in exps:
        assert exp.id in rendered, exp.id
    assert "REQUIRED BRANCH OBLIGATION IDS" in rendered
    assert bi.render_branch_isolation(exps, max_chars=900) == rendered

    obs = [dict(o) for o in ic.statement_obligations(inv)]
    obs.append({
        "id": "I1:hint:long_optional", "kind": "hint", "required": False,
        "line": 0,
        "text": "OPTIONAL_SENTINEL " + ("optional prose " * 100),
    })
    card = ic.statement_obligation_card(obs, blind=True, max_chars=500)
    required_ids = [o["id"] for o in obs if o.get("required")]
    assert required_ids
    for oid in required_ids:
        assert oid in card, oid
    assert "OPTIONAL_SENTINEL" not in card
    assert "REQUIRED INVARIANT OBLIGATION IDS" in card


def test_branch_audit_table_prompt_and_api_compatibility():
    spec, contract, inv, _tests = _audit_fixture()
    rows = ba.derive_branch_table(spec, contract, [inv])
    assert len(rows) >= 2
    assert any(r["variation_axis"] == "position" for r in rows)
    assert any(r["state_observation"] for r in rows)
    text = ba.branch_table_prompt(spec, contract, [inv])
    assert "PUBLIC BRANCH TABLE" in text
    assert "key is the first member" in text
    assert "raises ValueError and leaves state unchanged" in text
    # Existing rendering/API surfaces stay compatible and deterministic.
    assert co.render_case_matrix([]) == ""
    obligations = co.derive_case_obligations(contract, inv)
    assert co.render_case_matrix(obligations) == co.render_case_matrix(
        obligations)
    card1 = contract_card.render_contract_api_card(contract, inv)
    card2 = contract_card.render_contract_api_card(contract, inv)
    assert card1 == card2 and "branch isolation guidance" in card1
    matrix = ic.statement_obligation_card(
        ic.statement_obligations(inv), blind=True)
    assert "BRANCH ISOLATION GUIDANCE" in matrix
    assert "I1:clause:1" in matrix
