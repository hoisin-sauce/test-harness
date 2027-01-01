"""Neutral CPU tests for obligation ID visibility, aliases and diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.invariant.support import branch_isolation as bi  # noqa: E402
from harness.invariant.support import case_coverage as ccov  # noqa: E402
from harness.invariant.support import case_obligations as co  # noqa: E402
from harness.invariant.support import invariant_contract as ic  # noqa: E402


def _contract(behavior: list[str] | None = None) -> dict:
    return {"exports": [{
        "module": "tpkg.mod", "symbol": "classify", "kind": "function",
        "signature": "classify(key)", "parameters": {"key": "input value"},
        "returns": "bool", "raises": [], "behavior": list(behavior or []),
        "contract_refs": [],
    }]}


def _inv(statement: str) -> dict:
    return {"id": "I1", "statement": statement,
            "target": "tpkg.mod:classify", "covers": ["classify"]}


def test_statement_and_case_branch_ids_alias_without_duplicate_blockers():
    statement = (
        "classify(key) returns True when key is the first member; "
        "classify(key) returns False when key is absent")
    contract = _contract(["returns False when key is absent"])
    inv = _inv(statement)
    stmt_branches = [o for o in ic.statement_obligations(inv)
                     if o.get("kind") == "branch"]
    case_branches = [o for o in co.derive_case_obligations(contract, inv)
                     if o.get("kind") == "branch"]
    assert len(stmt_branches) == 2 and len(case_branches) == 2
    assert [o["id"] for o in stmt_branches] == ["I1:branch:1", "I1:branch:2"]
    by_alias = {
        ob["aliases"][0]: ob["id"]
        for ob in case_branches if ob.get("aliases")
    }
    assert by_alias == {
        "I1:branch:1": case_branches[0]["id"],
        "I1:branch:2": case_branches[1]["id"],
    }
    assert len({ob["id"] for ob in case_branches}) == 2
    code = ("def test_branch():\n"
            "    assert classify('a') is True\n")
    single = [case_branches[0]]
    mapping = {}
    for oid in (stmt_branches[0]["id"], case_branches[0]["id"]):
        test = [{"name": "test_branch", "kind": "positive", "code": code,
                 "covers": [oid], "intent": oid}]
        mapping[oid] = bi.branch_mapping_problems(single, test)
        res = ccov.case_coverage_problems(test, contract, invariant=inv)
        assert not any(x.get("rule") == "missing_branch_obligation"
                       and x.get("obligation_id") == case_branches[0]["id"]
                       for x in res["blocking"])
    assert mapping[stmt_branches[0]["id"]] == []
    assert mapping[case_branches[0]["id"]] == []
    # The unmapped branch is reported once even when both ID spellings exist.
    unmapped = [{"name": "test_other", "kind": "positive", "code": code,
                 "covers": ["I1:clause:1"], "intent": "I1:clause:1"}]
    problems = bi.branch_mapping_problems(case_branches, unmapped)
    assert len(problems) == 2
    assert len({p["obligation_id"] for p in problems}) == len(problems)


def test_required_id_manifest_keeps_blocking_ids_when_optional_prose_truncates():
    obligations = [{
        "id": "case:I1:constraint:required_abcdef",
        "kind": "constraint", "severity": "blocking",
        "requirement": "short required case",
    }, {
        "id": "case:I1:branch:optional_123456",
        "kind": "branch", "severity": "warning",
        "requirement": "OPTIONAL_PROSE " + ("detail " * 200),
    }]
    matrix = co.render_case_matrix(obligations, max_chars=120)
    assert "case:I1:constraint:required_abcdef" in matrix
    assert "REQUIRED CASE OBLIGATION IDS" in matrix
    assert "OPTIONAL_PROSE" not in matrix
    inv = _inv("classify(key) returns True when key is enabled")
    obs = list(ic.statement_obligations(inv))
    obs.append({
        "id": "I1:hint:long_optional", "kind": "hint", "required": False,
        "line": 0, "text": "OPTIONAL_HINT " + ("detail " * 200),
    })
    card = ic.statement_obligation_card(obs, blind=True, max_chars=120)
    assert "I1:branch:1" in card
    assert "REQUIRED INVARIANT OBLIGATION IDS" in card
    assert "OPTIONAL_HINT" not in card


def test_missing_branch_metadata_names_safe_existing_candidate_tests():
    contract = _contract(["returns True when key is the first member"])
    inv = _inv("classify(key) returns True when key is the first member")
    obligations = [o for o in co.derive_case_obligations(contract, inv)
                   if o.get("kind") == "branch"]
    assert obligations
    candidate = [{
        "name": "test_key_is_first", "kind": "positive",
        "code": "def test_key_is_first():\n    assert classify('a') is True\n",
        "covers": ["I1:clause:1"], "intent": "I1:clause:1",
    }]
    problems = bi.branch_mapping_problems(obligations, candidate)
    assert len(problems) == 1
    message = problems[0]["message"]
    assert "test_key_is_first" in message
    assert "covers/intent" in message
    # Unrelated test names produce no speculative candidate hint.
    unrelated = [{
        "name": "test_something", "kind": "positive",
        "code": "def test_something():\n    assert classify('a') is True\n",
        "covers": ["I1:clause:9"], "intent": "I1:clause:9",
    }]
    problems2 = bi.branch_mapping_problems(obligations, unrelated)
    assert len(problems2) == 1
    assert "existing test(s)" not in problems2[0]["message"]
    assert "test_something" not in problems2[0]["message"]
