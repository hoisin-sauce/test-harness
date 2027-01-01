"""CPU regression tests for blind static-diagnostic recovery."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILDCHAIN = ROOT / "buildchain"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_heldout_bench as dh  # noqa: E402
import design_heldout_cases as hc  # noqa: E402
from harness.invariant.support import invariant_contract as ic  # noqa: E402
from harness.invariant.support import static_recovery as sr  # noqa: E402


def test_static_diagnostics_and_recovery_messages_are_public_only():
    issues = [
        {"test": "test_bad", "rule": "undeclared_import_module",
         "message": "imports module 'your_module' not present in public contract"},
        {"test": "test_bad", "rule": "undeclared_import_module",
         "message": "imports module 'your_module' not present in public contract"},
        {"test": "test_x", "rule": "parametrize_row_shape",
         "message": "row 1 declares 2 parameter(s) but supplies 3 value(s)"},
    ]
    block = sr.build_static_diagnostics(issues)
    assert block.startswith("STATIC CONTRACT/GATE DIAGNOSTICS")
    assert "no implementation was inspected or executed" in block
    assert "test_bad" in block and "undeclared_import_module" in block
    assert block.count("undeclared_import_module") == 1
    assert "PYTEST OUTPUT" not in block
    original = [{"role": "system", "content": "public blind system"},
                {"role": "user", "content": "public contract + invariant"}]
    msgs = sr.build_recovery_messages(original, '{"tests":[]}', issues)
    assert msgs[:2] == original
    assert msgs[2]["role"] == "assistant" and '{"tests":[]}' in msgs[2]["content"]
    assert msgs[3]["role"] == "user"
    assert "STATIC CONTRACT/GATE DIAGNOSTICS" in msgs[3]["content"]
    assert "only the public contract and invariant" in msgs[3]["content"]
    for forbidden in ("PYTEST OUTPUT", "gold_files", "gold_tests",
                      "visible_tests", "mutants"):
        assert forbidden not in msgs[3]["content"]


def test_should_retry_bounds_and_stops_on_repeated_diagnostics():
    diag = [{"test": "test_x", "rule": "bad", "message": "bad symbol"}]
    assert sr.should_retry([], diag, max_rounds=2, round_index=0) is True
    sig = sr._signature(diag)
    assert sr.should_retry([sig], diag, max_rounds=2, round_index=1) is False
    assert sr.should_retry([], diag, max_rounds=0, round_index=0) is False
    assert sr.should_retry([], [], max_rounds=2, round_index=0) is False


def _chat_sequence(responses: list[str], seen: list[list[dict]]):
    def chat(messages, n):
        seen.append([dict(m) for m in messages])
        idx = min(len(seen) - 1, len(responses) - 1)
        return {"content": responses[idx], "timings": {}}
    return chat


def test_generate_with_static_recovery_repairs_public_diagnostic(tmp_path):
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "code": "from your_module import fn\n\ndef test_bad():\n"
                "    assert fn(1) == 1\n"}], "mutations": []})
    good = json.dumps({"tests": [{
        "name": "test_good", "kind": "positive",
        "intent": "I1:clause:1", "covers": ["I1:clause:1"],
        "group": "g", "code": "from tpkg.mod import fn\n\ndef test_good():\n"
        "    assert fn(1) == 1\n"}], "mutations": []})
    seen: list[list[dict]] = []
    chat = _chat_sequence([bad, good], seen)
    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "tpkg.mod:fn", "covers": ["fn"]}
    base_msgs = [{"role": "system", "content": "public blind system"},
                 {"role": "user", "content": "public prompt"}]

    def validator(tests):
        if tests and tests[0].get("name") == "test_good":
            return {"ok": True, "blocking": []}
        return {"ok": False, "blocking": [{
            "test": "test_bad", "rule": "undeclared_import_module",
            "message": "imports module 'your_module' not present in public contract"}]}

    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base_msgs, validator,
        max_rounds=2)
    meta = rec["static_recovery"]
    assert len(seen) == 2
    assert meta["mode"] == "static"
    assert meta["extra_attempts"] == 1
    assert meta["recovered"] is True
    assert meta["exhausted"] is False
    assert meta["attempts"][0]["ok"] is False
    assert meta["attempts"][0]["diagnostics"][0]["rule"] == \
        "undeclared_import_module"
    assert meta["attempts"][1]["ok"] is True
    assert "test_bad" in meta["changed_tests"]
    assert "test_good" in meta["changed_tests"]
    assert len(seen[1]) == 4  # original system/user + assistant + recovery user
    assert "STATIC CONTRACT/GATE DIAGNOSTICS" in seen[1][-1]["content"]
    assert "PYTEST OUTPUT" not in "\n".join(m["content"] for m in seen[1])


def test_generate_with_static_recovery_exhausts_on_persistent_error(tmp_path):
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "code": "from your_module import fn\n\ndef test_bad():\n"
                "    assert fn(1) == 1\n"}], "mutations": []})
    seen: list[list[dict]] = []
    chat = _chat_sequence([bad], seen)
    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "tpkg.mod:fn", "covers": ["fn"]}
    base_msgs = [{"role": "system", "content": "public blind system"},
                 {"role": "user", "content": "public prompt"}]

    def validator(tests):
        return {"ok": False, "blocking": [{
            "test": "test_bad", "rule": "undeclared_import_module",
            "message": "imports module 'your_module' not present in public contract"}]}

    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base_msgs, validator,
        max_rounds=2)
    meta = rec["static_recovery"]
    assert len(seen) == 3  # iterative recovery + one fresh fallback attempt
    assert meta["exhausted"] is True
    assert meta["recovered"] is False
    assert meta["extra_attempts"] == 2
    assert meta["recovery_strategy"] == "fresh_fallback"
    assert any(a.get("phase") == "fresh" for a in meta["attempts"])


def test_fresh_fallback_recovers_after_repeated_diagnostic(tmp_path):
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "code": "def test_bad():\n    assert missing_symbol(1) == 1\n"}],
        "mutations": []})
    good = json.dumps({"tests": [{
        "name": "test_good", "kind": "positive",
        "code": "def test_good():\n    assert fn(1) == 1\n"}],
        "mutations": []})
    seen: list[list[dict]] = []
    chat = _chat_sequence([bad, bad, good], seen)
    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "tpkg.mod:fn", "covers": ["fn"]}
    base_msgs = [{"role": "system", "content": "public blind system"},
                 {"role": "user", "content": "public prompt"}]

    def validator(tests):
        name = (tests[0] or {}).get("name") if tests else ""
        if name == "test_good":
            return {"ok": True, "blocking": []}
        return {"ok": False, "blocking": [{
            "test": "test_bad", "rule": "undeclared_symbol",
            "message": "symbol 'missing_symbol' is not declared"}]}

    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base_msgs, validator,
        max_rounds=2, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 3
    assert meta["recovered"] is True
    assert meta["exhausted"] is False
    assert meta["recovery_strategy"] == "fresh_fallback"
    assert meta["attempts"][-1]["phase"] == "fresh"
    assert meta["attempts"][-1]["ok"] is True
    assert "test_bad" in meta["changed_tests"]
    assert "test_good" in meta["changed_tests"]


def test_patch_only_recovery_replaces_only_named_test(tmp_path):
    bad = json.dumps({"tests": [
        {"name": "test_bad", "kind": "positive",
         "code": "from tpkg.mod import missing_symbol\n"
                 "def test_bad():\n    assert missing_symbol(1) == 1\n"},
        {"name": "test_keep", "kind": "positive",
         "code": "def test_keep():\n    assert 1 == 1\n"},
    ], "mutations": []})
    patches = json.dumps({"patches": [{
        "name": "test_bad",
        "code": "from tpkg.mod import fn\n"
                "def test_bad():\n    assert fn(1) == 1\n",
    }]})
    seen: list[list[dict]] = []
    chat = _chat_sequence([bad, patches], seen)
    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "tpkg.mod:fn", "covers": ["fn"]}
    base_msgs = [{"role": "system", "content": "public blind system"},
                 {"role": "user", "content": "public prompt"}]

    def validator(tests):
        code = str((tests[0] or {}).get("code") or "")
        if "missing_symbol" in code:
            return {"ok": False, "blocking": [{
                "test": "test_bad", "rule": "undeclared_import_symbol",
                "message": "symbol 'missing_symbol' is not declared"}]}
        return {"ok": True, "blocking": []}

    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base_msgs, validator,
        max_rounds=1, fresh_fallback=False)
    meta = rec["static_recovery"]
    assert meta["recovered"] is True
    assert meta["recovery_strategy"] == "patch"
    assert meta["strategies"] == ["full", "patch"]
    tests = rec["generation"]["tests"]
    assert tests[0]["name"] == "test_bad"
    assert "from tpkg.mod import fn" in tests[0]["code"]
    assert tests[1]["name"] == "test_keep"
    assert "assert 1 == 1" in tests[1]["code"]
    assert "patch-only" in seen[1][-1]["content"]


def test_static_recovery_notifies_thinking_policy_phase(tmp_path):
    phases = []
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "code": "def test_bad():\n    assert missing_symbol(1) == 1\n"}],
        "mutations": []})
    good = json.dumps({"tests": [{
        "name": "test_good", "kind": "positive",
        "code": "def test_good():\n    assert fn(1) == 1\n"}],
        "mutations": []})
    seen = []
    chat = _chat_sequence([bad, good], seen)
    chat.set_recovery_phase = lambda phase: phases.append(phase)
    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "tpkg.mod:fn", "covers": ["fn"]}
    base_msgs = [{"role": "system", "content": "s"},
                 {"role": "user", "content": "u"}]

    def validator(tests):
        if tests and tests[0].get("name") == "test_good":
            return {"ok": True, "blocking": []}
        return {"ok": False, "blocking": [{
            "test": "test_bad", "rule": "undeclared_symbol",
            "message": "symbol 'missing_symbol' is not declared"}]}

    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base_msgs, validator,
        max_rounds=1, fresh_fallback=False)
    assert phases == ["initial", "recovery"]
    assert rec["static_recovery"]["recovered"] is True


def test_static_recovery_continues_length_and_reports_reasoning(tmp_path):
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "code": "def test_bad():\n    assert missing_symbol(1) == 1\n"}],
        "mutations": []})
    good = json.dumps({"tests": [{
        "name": "test_good", "kind": "positive",
        "code": "def test_good():\n    assert fn(1) == 1\n"}],
        "mutations": []})
    split = len(good) // 2
    seen: list[list[dict]] = []

    def chat(messages, n):
        seen.append([dict(m) for m in messages])
        if len(seen) == 1:
            return {"content": bad, "timings": {}, "reasoning": "r0",
                    "reasoning_budget_tokens": 500}
        if len(seen) == 2:
            return {"content": good[:split], "finish_reason": "length",
                    "timings": {}, "reasoning": "r1",
                    "reasoning_budget_tokens": 500}
        return {"content": good[split:], "finish_reason": "stop",
                "timings": {}, "reasoning": "r2",
                "reasoning_budget_tokens": 500}

    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "tpkg.mod:fn", "covers": ["fn"]}
    base_msgs = [{"role": "system", "content": "public blind system"},
                 {"role": "user", "content": "public prompt"}]

    def validator(tests):
        if tests and tests[0].get("name") == "test_good":
            return {"ok": True, "blocking": []}
        return {"ok": False, "blocking": [{
            "test": "test_bad", "rule": "undeclared_symbol",
            "message": "symbol 'missing_symbol' is not declared"}]}

    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base_msgs, validator,
        max_rounds=1, fresh_fallback=False, max_n_predict=4000)
    meta = rec["static_recovery"]
    assert len(seen) == 3
    assert meta["recovered"] is True
    assert meta["extra_attempts"] == 1
    assert meta["attempts"][1]["continuation_turns"] == 1
    assert meta["attempts"][1]["reasoning_chars"] == 4
    assert meta["attempts"][1]["reasoning_budget_tokens"] == 500
    assert rec["continuation_turns"] == 1
    assert rec["reasoning_chars"] == 4
    assert rec["reasoning_budget_tokens"] == 500
    assert "Continue from the exact point" in seen[2][-1]["content"]
    assert seen[2][-2]["role"] == "assistant"
    assert seen[2][-2]["content"] == good[:split]


def _coverage_blocking(obligation_id: str = "case:I1:constraint:demo_123456"):
    return [{
        "test": "test_existing",
        "rule": "missing_case_obligation",
        "message": f"{obligation_id}: add a distinguishing case",
        "obligation_id": obligation_id,
        "family": "invalid_type",
        "severity": "coverage",
    }]


def _existing_payload() -> str:
    return json.dumps({"tests": [{
        "name": "test_existing", "kind": "positive",
        "intent": "I1:clause:1", "covers": ["I1:clause:1"], "group": "g",
        "code": ("def test_existing():\n"
                 "    assert fn(1) == 1\n"),
    }], "mutations": []})


def _inv_simple() -> dict:
    return {"id": "I1", "statement": "fn returns 1",
            "target": "tpkg.mod:fn", "covers": ["fn"]}


def _base_messages(extra: str = "") -> list[dict]:
    return [
        {"role": "system", "content": "public blind system"},
        {"role": "user", "content": "FULL_ORIGINAL_PROMPT_SENTINEL " + extra},
    ]


def test_coverage_only_recovery_is_targeted_capped_and_skips_fresh(tmp_path):
    seen: list[list[dict]] = []
    chat = _chat_sequence([_existing_payload()], seen)
    base = _base_messages("public contract details " * 40)

    def validator(_tests):
        return {"ok": False, "blocking": _coverage_blocking()}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: base, validator,
        max_rounds=3, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 2
    assert meta["extra_attempts"] == 1
    assert meta["exhausted"] is True
    assert meta["coverage_only_blockers"] is True
    assert meta["coverage_recovery_attempts"] == 1
    assert all(a.get("phase") != "fresh" for a in meta["attempts"])
    recovery = "\n".join(m["content"] for m in seen[1])
    assert "FULL_ORIGINAL_PROMPT_SENTINEL" not in recovery
    assert "Coverage/metadata recovery only" in recovery
    assert "test_existing" in recovery
    assert "case:I1:constraint:demo_123456" in recovery
    assert "STATIC CONTRACT/GATE DIAGNOSTICS" in recovery


def test_coverage_only_recovery_rounds_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "DESIGN_HELDOUT_STATIC_RECOVERY_COVERAGE_ROUNDS", "2")
    seen: list[list[dict]] = []
    chat = _chat_sequence([_existing_payload()], seen)
    base = _base_messages()
    calls = {"n": 0}

    def validator(_tests):
        calls["n"] += 1
        return {"ok": False, "blocking": _coverage_blocking(
            f"case:I1:constraint:demo_{calls['n']:06d}")}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: base, validator,
        max_rounds=4, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 3
    assert meta["coverage_recovery_attempts"] == 2
    assert meta["coverage_round_limit"] == 2
    assert all(a.get("phase") != "fresh" for a in meta["attempts"])


def test_missing_metadata_rule_is_normalized_to_coverage_only(tmp_path):
    seen: list[list[dict]] = []
    chat = _chat_sequence([_existing_payload()], seen)
    base = _base_messages()

    def validator(_tests):
        return {"ok": False, "blocking": [{
            "test": "test_existing", "rule": "missing_test_metadata",
            "message": "blind generated tests require an intent id"}]}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: base, validator,
        max_rounds=2, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 2
    assert meta["coverage_only_blockers"] is True
    assert meta["coverage_recovery_attempts"] == 1
    assert all(a.get("phase") != "fresh" for a in meta["attempts"])
    recovery = "\n".join(m["content"] for m in seen[1])
    assert "Coverage/metadata recovery only" in recovery


def test_semantic_blocker_keeps_full_recovery_and_fresh_fallback(tmp_path):
    bad = _existing_payload()
    seen: list[list[dict]] = []
    chat = _chat_sequence([bad], seen)
    base = _base_messages()

    def validator(_tests):
        return {"ok": False, "blocking": [{
            "test": "test_existing", "rule": "undeclared_symbol",
            "message": "symbol 'missing' is not declared"}]}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: base, validator,
        max_rounds=1, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 3
    assert any(a.get("phase") == "fresh" for a in meta["attempts"])
    assert meta["coverage_recovery_attempts"] == 0
    recovery = "\n".join(m["content"] for m in seen[1])
    assert "FULL_ORIGINAL_PROMPT_SENTINEL" in recovery
    assert "Coverage/metadata recovery only" not in recovery


def test_recovery_context_compacts_long_parseable_reply():
    long_code = "def test_long():\n    assert fn(1) == 1\n" + (
        "    # comment padding filler\n" * 400)
    raw = json.dumps({
        "tests": [{
            "name": "test_long", "kind": "positive",
            "intent": "I1:clause:1", "covers": ["I1:clause:1"],
            "group": "g", "code": long_code,
        }],
        "mutations": [{"description": "x" * 2000}],
        "notes": "y" * 10000,
    })
    assert len(raw) > 6000
    msgs = sr.build_recovery_messages(
        _base_messages(), raw, _coverage_blocking(),
        previous_tests=[{"name": "test_long", "code": long_code}])
    assistant = [m for m in msgs if m["role"] == "assistant"][-1]["content"]
    assert len(assistant) <= 6000
    parsed = json.loads(assistant)
    assert isinstance(parsed, dict)
    tests = parsed.get("tests")
    assert tests and tests[0]["name"] == "test_long"
    assert "notes" not in assistant
    assert "mutations" not in assistant


def test_signature_normalizes_obligation_ids_and_line_numbers():
    first = [{
        "test": "test_a", "rule": "missing_case_obligation",
        "message": "case:I1:constraint:x_123456: first wording",
        "obligation_id": "case:I1:constraint:x_123456",
        "family": "invalid_type", "severity": "coverage",
    }]
    second = [{
        "test": "test_b", "rule": "missing_case_obligation",
        "message": "case:I1:constraint:x_123456: changed wording",
        "obligation_id": "case:I1:constraint:x_123456",
        "family": "invalid_type", "severity": "coverage",
    }]
    assert sr._signature(first) == sr._signature(second)
    assert sr.should_retry(
        [sr._signature(first)], second, max_rounds=2, round_index=1) is False
    moved_a = [{"test": "test_x", "rule": "undeclared_symbol",
                "message": "symbol 'x' is missing", "line": 12}]
    moved_b = [{"test": "test_x", "rule": "undeclared_symbol",
                "message": "symbol 'x' is missing", "line": 20}]
    assert sr._signature(moved_a) == sr._signature(moved_b)


def test_compact_diagnostics_marks_coverage_rules():
    for rule in ("missing_case_obligation", "uncovered_obligation",
                 "missing_branch_obligation", "missing_test_metadata"):
        items = sr.compact_diagnostics([{
            "test": "test_x", "rule": rule, "message": "coverage detail"}])
        assert items and items[0].get("severity") == "coverage"
    blocks = [{
        "test": "test_x", "rule": "missing_case_obligation",
        "message": "case:I1:x: add", "obligation_id": "case:I1:x",
        "family": "invalid_type", "severity": "coverage",
    }, {
        "test": "test_x", "rule": "undeclared_symbol",
        "message": "symbol 'missing' is not declared",
    }]
    assert sr.coverage_only_blockers(blocks) is False


def _h2_case() -> dict:
    return next(c for c in hc.discover_cases()
                if c["id"] == "H2_discount_cents")


def _h2_payloads(case: dict) -> tuple[str, str]:
    invs = dh.it.normalize_invariants(dh.reference_invariants(case))
    clauses = [o["id"] for inv in invs
               for o in ic.statement_obligations(inv)
               if o.get("kind") == "clause" and o.get("id")]
    bad = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "intent": "H2-I1:clause:1", "covers": clauses,
        "group": "bad",
        "code": ("from pricetag.pricing import missing_symbol\n\n"
                 "def test_bad():\n"
                 "    assert missing_symbol(100, 10) == 90\n"),
    }], "mutations": []})
    gold_tests = []
    for idx, raw in enumerate(case.get("gold_tests") or []):
        entry = dict(raw)
        entry["covers"] = clauses
        entry["intent"] = f"selftest:{idx + 1}"
        entry["group"] = f"selftest:{idx + 1}"
        gold_tests.append(entry)
    good = json.dumps({"tests": gold_tests, "mutations": []})
    return bad, good


def test_blind_run_case_static_recovery_recovers_without_heldout_feedback(
        tmp_path, monkeypatch):
    monkeypatch.setenv("DESIGN_HELDOUT_INVARIANT_RECOVERY", "static")
    case = _h2_case()
    bad, good = _h2_payloads(case)
    seen: list[list[dict]] = []
    chat = _chat_sequence([bad, good], seen)
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(
            case, include_visible_tests=False),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "recovered", fail_fast=False)
    assert report["pass"] is True, report
    assert report["invariant_recovery_mode"] == "static"
    assert report["generated_tests"]["mode"] == "blind_static_recovery"
    assert report["generation_feedback_used"] is False
    assert report["salvaged_tests"] == 0
    assert report["static_recovery_feedback_used"] is True
    assert report["static_recovery_exhausted"] is False
    entry = report["generated_tests"]["per_invariant"][0]
    meta = entry["static_recovery"]
    assert meta["recovered"] is True
    assert meta["extra_attempts"] == 1
    assert meta["attempts"][0]["ok"] is False
    assert meta["attempts"][1]["ok"] is True
    assert len(seen) == 2
    recovery_text = "\n".join(m["content"] for m in seen[1])
    assert "STATIC CONTRACT/GATE DIAGNOSTICS" in recovery_text
    assert "PYTEST OUTPUT" not in recovery_text
    assert case["gold_files"] and all(
        path not in recovery_text for path in case["gold_files"])


def test_blind_static_recovery_exhaustion_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("DESIGN_HELDOUT_INVARIANT_RECOVERY", "static")
    case = _h2_case()
    bad, _good = _h2_payloads(case)
    seen: list[list[dict]] = []
    chat = _chat_sequence([bad], seen)
    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(
            case, include_visible_tests=False),
        test_chat_fn=chat, evaluation_mode="blind",
        run_root=tmp_path / "exhausted", fail_fast=False)
    assert report["pass"] is False
    assert report["early_abort"] == "invariant_static_recovery_exhausted"
    assert report["invariant_recovery_mode"] == "static"
    assert report["generated_tests"]["mode"] == "blind_static_recovery"
    assert report["generation_feedback_used"] is False
    assert report["salvaged_tests"] == 0
    assert report["static_recovery_feedback_used"] is True
    assert report["static_recovery_exhausted"] is True
    assert report["execution"]["baseline_ok"] is False
    assert report["execution"]["verdict"] == \
        "invariant_static_recovery_exhausted"
    entry = report["generated_tests"]["per_invariant"][0]
    assert entry["static_recovery_exhausted"] is True
    assert entry["static_recovery"]["exhausted"] is True
    assert len(seen) == 3  # iterative recovery + fresh fallback, all invalid
    assert any(a.get("phase") == "fresh"
               for a in entry["static_recovery"]["attempts"])


def _named_payload(name: str) -> str:
    return json.dumps({"tests": [{
        "name": name, "kind": "positive",
        "code": f"def {name}():\n    assert 1 == 1\n"}], "mutations": []})


def _named_block(name: str, rule: str, message: str) -> dict:
    return {"test": name, "rule": rule, "message": message}


def test_progress_selection_prefers_resolved_families_over_raw_count(tmp_path):
    seen: list[list[dict]] = []
    chat = _chat_sequence(
        [_named_payload("test_a"), _named_payload("test_b")], seen)
    blocks = {
        "test_a": [_named_block("test_a", "rule_a", "first blocker"),
                   _named_block("test_a", "rule_b", "second blocker")],
        "test_b": [_named_block("test_b", "rule_c", "new c"),
                   _named_block("test_b", "rule_d", "new d"),
                   _named_block("test_b", "rule_e", "new e")],
    }

    def validator(tests):
        name = (tests[0] or {}).get("name") if tests else ""
        return {"ok": False, "blocking": blocks.get(name, [])}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: _base_messages(), validator,
        max_rounds=1, fresh_fallback=False)
    meta = rec["static_recovery"]
    assert len(seen) == 2
    assert meta["selected_round"] == 1
    assert [d["rule"] for d in meta["blocking"]] == [
        "rule_c", "rule_d", "rule_e"]
    assert meta["attempts"][1]["progress"]["resolved_initial"] == 2
    assert meta["attempts"][1]["blocker_families"]
    assert meta["reverted_to_earlier"] is False


def test_revert_to_earlier_suite_is_recorded_never_silent(tmp_path):
    seen: list[list[dict]] = []
    chat = _chat_sequence(
        [_named_payload("test_a"), _named_payload("test_b")], seen)

    def validator(tests):
        name = (tests[0] or {}).get("name") if tests else ""
        if name == "test_b":
            return {"ok": False, "blocking": [
                _named_block("test_a", "rule_a", "still unresolved"),
                _named_block("test_b", "rule_new", "new transient blocker")]}
        return {"ok": False, "blocking": [
            _named_block("test_a", "rule_a", "still unresolved")]}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: _base_messages(), validator,
        max_rounds=1, fresh_fallback=False)
    meta = rec["static_recovery"]
    assert meta["selected_round"] == 0
    assert meta["reverted_to_earlier"] is True
    assert meta["selection"]["reverted_to_earlier"] is True
    assert "earlier" in meta["selection_reason"]
    assert meta["attempts"][1]["progress"]["new_families"] >= 1
    assert [d["rule"] for d in meta["blocking"]] == ["rule_a"]


def test_fresh_fallback_uses_progress_best_current_diagnostics(tmp_path):
    seen: list[list[dict]] = []
    chat = _chat_sequence([
        _named_payload("test_a"), _named_payload("test_b"),
        _named_payload("test_good")], seen)

    def validator(tests):
        name = (tests[0] or {}).get("name") if tests else ""
        if name == "test_a":
            return {"ok": False, "blocking": [
                _named_block("test_a", "stale_rule", "STALE_BLOCKER_A")]}
        if name == "test_b":
            return {"ok": False, "blocking": [
                _named_block("test_b", "current_rule", "CURRENT_BLOCKER_B")]}
        return {"ok": True, "blocking": []}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: _base_messages(), validator,
        max_rounds=1, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 3
    assert meta["recovered"] is True
    fresh_prompt = seen[2][-1]["content"]
    assert "CURRENT_BLOCKER_B" in fresh_prompt
    assert "STALE_BLOCKER_A" not in fresh_prompt
    assert meta["attempts"][1]["progress"]["resolved_initial"] == 1


def test_recovery_context_bounded_across_rounds_and_preserves_target_code(
        tmp_path):
    long_code = (
        "import pytest\n"
        "def test_target():\n"
        "    data = " + repr(["x"] * 400) + "\n"
        "    assert len(data) == 400\n"
        "    # TARGET_TAIL_SENTINEL\n")
    payload = json.dumps({"tests": [{
        "name": "test_target", "kind": "positive", "code": long_code,
    }, {
        "name": "test_filler", "kind": "positive",
        "code": "def test_filler():\n    assert 1 == 1\n",
    }], "mutations": []})
    seen: list[list[dict]] = []
    chat = _chat_sequence([payload], seen)
    calls = {"n": 0}

    def validator(_tests):
        calls["n"] += 1
        return {"ok": False, "blocking": [{
            "test": "test_target", "rule": f"rule_{calls['n']}",
            "message": f"problem {calls['n']}"}]}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: _base_messages(), validator,
        max_rounds=2, fresh_fallback=False)
    meta = rec["static_recovery"]
    assert len(seen) == 3
    assert len(seen[1]) == 4 and len(seen[2]) == 4
    for index in (1, 2):
        prompt = "\n".join(m["content"] for m in seen[index])
        assert "TARGET_TAIL_SENTINEL" in prompt
        assert len(prompt) < 40000
    snapshots = meta["attempts"][0]["code_snapshots"]
    assert snapshots["test_target"] == long_code
    assert "test_filler" not in snapshots
    # Invalid/truncated raw JSON never leaks a mid-object slice.
    msgs = sr.build_recovery_messages(
        _base_messages(), '{"tests": [{"name": "test_target", "code": "broken',
        [{"test": "test_target", "rule": "undeclared_symbol",
          "message": "symbol 'x' is not declared"}],
        previous_tests=[{"name": "test_target", "code": long_code}],
        tests=[{"name": "test_target", "code": long_code}])
    assistant = [m for m in msgs if m["role"] == "assistant"][-1]["content"]
    parsed = json.loads(assistant)
    assert parsed["tests"][0]["code"] == long_code


def test_contradiction_diagnostic_has_lines_values_rows_and_reconciliation():
    code = (
        "import pytest\n"
        "def helper(values):\n"
        "    return [1, 2]\n"
        "@pytest.mark.parametrize('values, expected', [([2, 1], [2, 1])])\n"
        "def test_case(values, expected):\n"
        "    result = fn(values)\n"
        "    assert result == expected\n"
        "    assert result == helper(values)\n")
    issue = {
        "test": "test_case", "rule": "contradictory_result_assertions",
        "message": (
            "test appears internally inconsistent: result 'result' is "
            "asserted equal to conflicting concrete values ['[1, 2]', "
            "'[2, 1]'] for parametrized inputs {'values': [2, 1]}; local "
            "helper expression `helper(values)` disagrees with another "
            "expected value, so reconcile the expectations against the "
            "public contract/invariant instead of trusting the helper blindly"),
    }
    block = sr.build_static_diagnostics(
        [issue], tests=[{"name": "test_case", "code": code}])
    assert "conflicting assertions" in block
    assert "line 7" in block and "line 8" in block
    assert "result == expected" in block
    assert "result == helper(values)" in block
    assert "concrete values" in block
    assert "[1, 2]" in block and "[2, 1]" in block
    assert "row inputs" in block and "{'values': [2, 1]}" in block
    assert "reconciliation" in block
    assert "align or remove" in block
    assert "do not add a third assertion" in block


def test_syntax_invalid_attempt_cascades_are_suppressed_and_repaired_once(
        tmp_path):
    seen: list[list[dict]] = []
    syntax_code = "def test_syntax(:\n    assert 1 == 1\n"
    syntax_payload = json.dumps({"tests": [{
        "name": "test_syntax", "kind": "positive", "code": syntax_code,
    }], "mutations": []})
    good_payload = json.dumps({"tests": [{
        "name": "test_good", "kind": "positive",
        "code": "def test_good():\n    assert 1 == 1\n"}], "mutations": []})
    chat = _chat_sequence([
        _named_payload("test_bad"), _named_payload("test_bad"),
        syntax_payload, good_payload], seen)

    def validator(tests):
        name = (tests[0] or {}).get("name") if tests else ""
        code = (tests[0] or {}).get("code") if tests else ""
        if name == "test_syntax" or "(:" in str(code):
            return {"ok": False, "blocking": [
                {"test": name, "rule": "syntax_error",
                 "message": "test code is not parseable Python"},
                {"test": name, "rule": "syntax_error",
                 "message": "syntax error: invalid syntax"},
                {"test": name, "rule": "missing_case_obligation",
                 "message": "case:I1:x: add a distinguishing case",
                 "obligation_id": "case:I1:x", "severity": "coverage"},
                {"test": name, "rule": "contradictory_result_assertions",
                 "message": "assertion conflict"},
            ]}
        if name == "test_bad":
            return {"ok": False, "blocking": [{
                "test": "test_bad", "rule": "undeclared_symbol",
                "message": "symbol 'missing' is not declared"}]}
        return {"ok": True, "blocking": []}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: _base_messages(), validator,
        max_rounds=1, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 4
    phases = [a["phase"] for a in meta["attempts"]]
    assert "fresh" in phases and phases.count("syntax_repair") == 1
    repair_text = "\n".join(m["content"] for m in seen[3])
    assert ("syntax error" in repair_text.lower()
            or "parseable python" in repair_text.lower())
    assert "missing_case_obligation" not in repair_text
    assert "contradictory_result_assertions" not in repair_text
    assert meta["recovered"] is True


def test_syntax_repair_is_bounded_and_invalid_fresh_is_discarded(tmp_path):
    seen: list[list[dict]] = []
    syntax_payload = json.dumps({"tests": [{
        "name": "test_syntax", "kind": "positive",
        "code": "def test_syntax(:\n    assert 1 == 1\n",
    }], "mutations": []})
    chat = _chat_sequence([
        _named_payload("test_bad"), _named_payload("test_bad"),
        syntax_payload, syntax_payload], seen)

    def validator(tests):
        name = (tests[0] or {}).get("name") if tests else ""
        code = (tests[0] or {}).get("code") if tests else ""
        if name == "test_syntax" or "(:" in str(code):
            return {"ok": False, "blocking": [
                {"test": name, "rule": "syntax_error",
                 "message": "test code is not parseable Python"},
                {"test": name, "rule": "missing_case_obligation",
                 "message": "case:I1:x: add a distinguishing case",
                 "obligation_id": "case:I1:x", "severity": "coverage"}]}
        return {"ok": False, "blocking": [{
            "test": "test_bad", "rule": "undeclared_symbol",
            "message": "symbol 'missing' is not declared"}]}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: _base_messages(), validator,
        max_rounds=1, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 4
    assert [a["phase"] for a in meta["attempts"]].count(
        "syntax_repair") == 1
    assert not any(d["rule"] == "syntax_error" for d in meta["blocking"])
    assert not any(d["rule"] == "missing_case_obligation"
                   for a in meta["attempts"] if a["phase"] == "fresh"
                   for d in a["diagnostics"])
    assert meta["reverted_to_earlier"] is True


def test_signature_strips_line_numbers_and_keys_rule_family_or_test():
    first = [{"test": "test_x", "rule": "undeclared_symbol",
              "message": "symbol 'x' is missing at line 12", "line": 12}]
    second = [{"test": "test_x", "rule": "undeclared_symbol",
               "message": "symbol 'x' is missing at line 20", "line": 20}]
    third = [{"test": "test_x", "rule": "undeclared_symbol",
              "message": "symbol 'y' is missing", "line": 40}]
    assert sr._signature(first) == sr._signature(second)
    assert sr._signature(first) == sr._signature(third)
    assert sr.should_retry([sr._signature(first)], second,
                           max_rounds=2, round_index=1) is False
    other_family = [{"test": "test_x", "rule": "missing_import",
                     "message": "import 'x' is missing", "line": 12}]
    assert sr._signature(other_family) != sr._signature(first)
    ob_a = [{"test": "test_a", "rule": "missing_case_obligation",
             "message": "case:I1:x: first line 3 wording",
             "obligation_id": "case:I1:x", "family": "invalid_type"}]
    ob_b = [{"test": "test_b", "rule": "missing_case_obligation",
             "message": "case:I1:x: changed line 9 wording",
             "obligation_id": "case:I1:x", "family": "invalid_type"}]
    assert sr._signature(ob_a) == sr._signature(ob_b)


def test_static_diagnostics_include_generic_rule_hints():
    issues = [
        {"test": "test_a", "rule": "false_pure_assertion",
         "message": "top-level assertion is false for row"},
        {"test": "test_b", "rule": "masked_negative",
         "message": "negative call violates multiple predicates"},
        {"test": "test_c", "rule": "missing_case_obligation",
         "message": "add a leading-zero invalid case"},
        {"test": "test_d", "rule": "test_internal_expression_error",
         "message": "test-local expression raises TypeError"},
    ]
    block = sr.build_static_diagnostics(issues)
    low = block.lower()
    assert block.count("hint:") == 4
    for phrase in ("snapshot nested inputs", "isolating input value",
                   "missing boundary/class case", "builtin subclasses"):
        assert phrase in low, phrase
    for forbidden in ("gold", "mutant", "PYTEST OUTPUT"):
        assert forbidden.lower() not in low


def test_static_recovery_reasoning_activates_only_after_two_failures(
        tmp_path, monkeypatch):
    monkeypatch.setenv(
        "DESIGN_HELDOUT_STATIC_RECOVERY_REASONING_MIN_FAILURES", "2")
    monkeypatch.setenv(
        "DESIGN_HELDOUT_STATIC_RECOVERY_REASONING_BUDGET", "777")
    payload = json.dumps({"tests": [{
        "name": "test_bad", "kind": "positive",
        "code": "def test_bad():\n    assert fn(1) == 1\n"}],
        "mutations": []})

    class _Chat:
        def __init__(self):
            self.normal = []
            self.reasoning = []

        def __call__(self, messages, n):
            self.normal.append([dict(m) for m in messages])
            return {"content": payload, "timings": {}}

        def chat_with_reasoning(self, messages, n, budget_tokens=None,
                                budget_message=None):
            self.reasoning.append(
                ([dict(m) for m in messages], budget_tokens, budget_message))
            return {"content": payload, "reasoning": "explain mistake",
                    "reasoning_budget_tokens": budget_tokens, "timings": {}}

    chat = _Chat()
    inv = {"id": "I1", "statement": "fn returns 1",
           "target": "tpkg.mod:fn", "covers": ["fn"]}
    base_msgs = [{"role": "system", "content": "public blind system"},
                 {"role": "user", "content": "public prompt"}]
    counter = {"n": 0}

    def validator(tests):
        counter["n"] += 1
        return {"ok": False, "blocking": [{
            "test": "test_bad", "rule": "missing_case_obligation",
            "message": f"case:missing-{counter['n']}: add missing case",
            "obligation_id": f"case:missing-{counter['n']}",
            "severity": "coverage", "hard_blocking": True}]}

    rec = sr.generate_with_static_recovery(
        chat, inv, tmp_path, lambda *_a: base_msgs, validator,
        max_rounds=2, fresh_fallback=False)
    meta = rec["static_recovery"]
    assert len(meta["attempts"]) == 3
    assert len(chat.normal) == 2
    assert len(chat.reasoning) == 1
    messages, budget, _ = chat.reasoning[0]
    assert budget == 777
    assert "Deep-recovery reflection" in messages[-1]["content"]
    assert meta["attempts"][0]["reasoning_chars"] == 0
    assert meta["attempts"][1]["reasoning_chars"] == 0
    assert meta["attempts"][2]["reasoning_chars"] == len("explain mistake")
    assert meta["attempts"][2]["reasoning_budget_tokens"] == 777


def test_repair_budget_separates_overall_and_per_issue_classes():
    from harness.invariant.support import repair_budget as rb
    syntax = [{"test": "test_x", "rule": "syntax_error",
               "message": "not parseable"}]
    coverage = [{"test": "test_x", "rule": "missing_case_obligation",
                 "message": "case:missing: add case",
                 "obligation_id": "case:missing", "family": "outer",
                 "severity": "coverage", "hard_blocking": True}]
    semantic = [{"test": "test_x", "rule": "masked_negative",
                 "message": "negative violates two predicates"}]
    assert rb.classify_issue(syntax[0]) == "syntax"
    assert rb.classify_issue(coverage[0]) == "coverage"
    assert rb.classify_issue(semantic[0]) == "semantic"
    budget = rb.RepairBudget(
        overall_budget=3,
        issue_budgets={"syntax": 1, "coverage": 2, "semantic": 2, "other": 1},
        env={})
    assert budget.spend(coverage) is True
    assert budget.spend(coverage) is True
    assert budget.spend(coverage) is False
    assert budget.stop_reason == "issue_budget_exhausted"
    assert budget.spend(semantic) is True
    assert budget.spend(syntax) is False
    assert budget.stop_reason == "overall_budget_exhausted"
    snap = budget.snapshot()
    assert snap["overall_budget"] == 3
    assert snap["overall_used"] == 3
    cov_key = rb.render_key(rb.signature_key(coverage[0]))
    sem_key = rb.render_key(rb.signature_key(semantic[0]))
    assert snap["issue_usage"][cov_key] == {
        "class": "coverage", "used": 2, "limit": 2, "remaining": 0}
    assert snap["issue_usage"][sem_key] == {
        "class": "semantic", "used": 1, "limit": 2, "remaining": 1}


def test_repair_budget_env_override_and_rule_override(monkeypatch):
    from harness.invariant.support import repair_budget as rb
    monkeypatch.setenv(rb.OVERALL_BUDGET_ENV, "5")
    monkeypatch.setenv(rb.ISSUE_BUDGETS_ENV,
                       "semantic=3,masked_negative=4,coverage=1")
    budget = rb.RepairBudget()
    assert budget.overall_limit == 5
    assert budget.limits["semantic"] == 3
    assert budget.limits["masked_negative"] == 4
    assert budget.limits["coverage"] == 1
    explicit = rb.RepairBudget(
        overall_budget=2, issue_budgets={"semantic": 0}, env={})
    assert explicit.overall_limit == 2 and explicit.limits["semantic"] == 0


def test_post_fresh_new_issue_uses_remaining_issue_and_overall_budget(tmp_path):
    from harness.invariant.support import repair_budget as rb

    def payload(name: str, marker: str) -> str:
        return json.dumps({"tests": [{
            "name": name, "kind": "positive",
            "code": f"def {name}():\n    # {marker}\n    assert 1 == 1\n",
        }], "mutations": []})

    old_issue = {
        "test": "test_work", "rule": "missing_case_obligation",
        "message": "case:old: add outer-container case",
        "obligation_id": "case:old", "family": "outer_container_invalid",
        "severity": "coverage", "hard_blocking": True,
    }
    new_issue = {
        "test": "test_work", "rule": "masked_negative",
        "message": "negative violates two predicates",
    }
    seen: list[list[dict]] = []
    chat = _chat_sequence([
        payload("test_work", "OLD_ISSUE"),
        payload("test_work", "OLD_ISSUE"),
        payload("test_work", "NEW_ISSUE"),
        payload("test_work", "GOOD"),
    ], seen)

    def validator(tests):
        code = str((tests[0] or {}).get("code") or "") if tests else ""
        if "NEW_ISSUE" in code:
            return {"ok": False, "blocking": [dict(new_issue)]}
        if "OLD_ISSUE" in code:
            return {"ok": False, "blocking": [dict(old_issue)]}
        return {"ok": True, "blocking": []}

    rec = sr.generate_with_static_recovery(
        chat, _inv_simple(), tmp_path, lambda *_a: _base_messages(),
        validator, max_rounds=2, fresh_fallback=True)
    meta = rec["static_recovery"]
    assert len(seen) == 4
    assert meta["recovered"] is True
    assert meta["exhausted"] is False
    assert [a["phase"] for a in meta["attempts"]] == [
        "initial", "recovery", "fresh", "recovery"]
    budget = meta["repair_budget"]
    assert budget["overall_budget"] == 6
    assert budget["overall_used"] == 3
    old_key = rb.render_key(rb.signature_key(old_issue))
    new_key = rb.render_key(rb.signature_key(new_issue))
    assert budget["issue_usage"][old_key]["used"] == 2
    assert budget["issue_usage"][new_key]["used"] == 1
    assert budget["issue_usage"][new_key]["class"] == "semantic"


def test_checkpoint_replay_restores_full_generation_and_delegates_later_calls(
        tmp_path):
    import design_heldout_checkpoint as cp
    gen = {
        "tests": [{
            "name": "test_saved", "kind": "positive",
            "intent": "I1:clause:1", "covers": ["I1:clause:1"],
            "group": "g", "code": "def test_saved():\n    assert 1 == 1\n",
        }],
        "mutations": [{"description": "saved mutation",
                       "edits": [{"path": "pkg/mod.py", "find": "1",
                                  "replace": "2"}]}],
    }
    seed_dir = tmp_path / "seed_0"
    case_dir = seed_dir / "CASE_1"
    case_dir.mkdir(parents=True)
    (case_dir / "generated_tests.json").write_text(json.dumps({
        "generated": {"I1": {
            "raw": '{"tests": [truncated',
            "generation": gen,
            "predicted_n": 900,
            "reasoning_chars": 123,
        }},
    }), encoding="utf-8")
    resolved = cp.resolve_checkpoint_dir(seed_dir, "CASE_1")
    assert resolved == case_dir
    responses = cp.load_checkpoint_responses(resolved)
    assert list(responses) == ["I1"]
    replay = responses["I1"]
    assert replay["restored_checkpoint"] is True
    restored = json.loads(replay["content"])
    assert restored["tests"] == gen["tests"]
    assert restored["mutations"] == gen["mutations"]

    calls = []

    def live(messages, n):
        calls.append(("live", n))
        return {"content": "live-reply", "timings": {}}

    def live_reasoning(messages, n, budget_tokens=None, budget_message=None):
        calls.append(("reasoning", n, budget_tokens, budget_message))
        return {"content": "reasoning-reply", "timings": {}}

    live.chat_with_reasoning = live_reasoning
    wrapped = cp.wrap_chat_with_checkpoint(live, responses)
    first = wrapped([{"role": "user", "content": "prompt I1"}], 100)
    assert first["restored_checkpoint"] is True
    assert json.loads(first["content"])["tests"] == gen["tests"]
    assert calls == []
    second = wrapped([{"role": "user", "content": "prompt I1"}], 100)
    assert second["content"] == "live-reply"
    assert calls == [("live", 100)]
    third = wrapped.chat_with_reasoning(
        [{"role": "user", "content": "retry I1"}], 200,
        budget_tokens=777, budget_message="reflect")
    assert third["content"] == "reasoning-reply"
    assert calls[-1] == ("reasoning", 200, 777, "reflect")
    assert wrapped.checkpoint_replayed == {"I1"}
