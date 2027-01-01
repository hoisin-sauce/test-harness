"""CPU tests for the held-out design benchmark and end-to-end invariants.

These tests verify both the benchmark mechanics and the full invariant loop:
- held-out fixtures expose only public spec/visible probes to the planner;
- reference contract/invariant/test pairs pass the rubrics and design gates;
- created invariants are turned into executable tests, pass on the held-out
  implementation and catch held-out mutants (strict 1.0);
- weak invariants/tests, wrong contracts and a violating implementation fail;
- clarification/contract-spec recovery persists the standard answers file and
  injects answers into the resumed planning stage.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(BUILDCHAIN) not in sys.path:
    sys.path.insert(0, str(BUILDCHAIN))

import design  # noqa: E402
import design_heldout_bench as dh  # noqa: E402
import design_heldout_cases as hc  # noqa: E402
import invariant_tests as it  # noqa: E402


def _case(cid: str) -> dict:
    return next(c for c in dh.discover_cases() if c["id"] == cid)


def test_discover_heldout_cases_and_public_payload_isolation():
    cases = dh.discover_cases()
    assert [c["id"] for c in cases] == [
        "H1_recent_window", "H2_discount_cents", "H3_slugify",
        "H4_get_with_retries", "H5_window_limiter", "H6_interval_merge",
        "H7_brackets_balanced", "H8_run_length_encode",
        "H9_transpose_matrix", "H10_luhn_valid", "H11_split_evenly",
        "H12_edit_distance", "H13_parking_lot", "H14_ledger_totals",
        "H15_parse_version", "H16_to_base", "H17_shopping_cart",
        "H18_sched_time_slots", "H19_topological_order",
        "H20_parse_cents", "H21_logbook", "H22_tokenpkg",
        "H23_parse_date", "H24_fnv1a32", "H25_roman_numerals",
        "H26_hex_color", "H27_spiral_order", "H28_simplify_fraction"]
    for c in cases:
        assert c["spec"] and c["visible_tests"]
        assert c["gold_files"] and c["gold_contract"]["exports"]
        assert len(c["gold_mutations"]) >= 8
        assert c["gold_tests"]
        pub_task = hc.public_task(c)
        assert "gold_files" not in pub_task and "gold_tests" not in pub_task
        assert "gold_mutations" not in pub_task
        assert dh.audit_leakage(c, [])["ok"] is True


def test_materialise_planner_contains_only_visible_tests(tmp_path):
    case = _case("H1_recent_window")
    ws = dh.materialise_planner(case, tmp_path / "planner")
    files = sorted(p.relative_to(ws).as_posix() for p in ws.rglob("*")
                   if p.is_file())
    assert files == ["tests/test_visible_h1_recent_window.py"]
    assert "class RecentWindow" not in (ws / files[0]).read_text(encoding="utf-8")
    impl = dh.materialise_implementation(case, tmp_path / "impl")
    assert (impl / "queuepkg/window.py").read_text(encoding="utf-8") == \
        case["gold_files"]["queuepkg/window.py"]


def test_reference_design_passes_design_and_heldout_grades(tmp_path):
    for case in dh.discover_cases():
        ws = dh.materialise_planner(case, tmp_path / case["id"])
        design_obj = dh.reference_design(case)
        task = hc.public_task(case)
        assert design.design_check(design_obj, task, ws) == [
            {"id": "design_checks", "ok": True}], case["id"]
        cg = dh.grade_contract(case, design_obj["api_contract"])
        assert cg["ok"] and cg["score"] == 1.0, (case["id"], cg)
        ig = dh.grade_invariants(case, design_obj, design_obj["api_contract"])
        assert ig["ok"] and ig["clauses"]["ratio"] == 1.0, (case["id"], ig)


def test_contract_grade_rejects_missing_wrong_and_extra_exports():
    case = _case("H4_get_with_retries")
    good = dh.reference_contract(case)
    assert dh.grade_contract(case, good)["ok"] is True

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["signature"] = \
        "get_with_retries(client, url, retries=2, sleep=None)"
    fail = dh.grade_contract(case, bad)
    assert fail["ok"] is False
    assert any(not i["checks"]["signature"] for i in fail["items"])

    bad = json.loads(json.dumps(good))
    for e in bad["exports"]:
        if e["symbol"] == "BACKOFF":
            e["value"] = [0.1, 0.5]
    fail = dh.grade_contract(case, bad)
    assert fail["ok"] is False
    assert any(not i["checks"]["value"] for i in fail["items"])

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["raises"] = []
    assert dh.grade_contract(case, bad)["ok"] is False

    bad = json.loads(json.dumps(good))
    bad["testability"] = []
    fail = dh.grade_contract(case, bad)
    assert fail["ok"] is False and fail["testability_ok"] is False

    bad = json.loads(json.dumps(good))
    bad["exports"][0]["parameters"].pop("client")
    assert dh.grade_contract(case, bad)["ok"] is False

    h3 = _case("H3_slugify")
    bad = json.loads(json.dumps(dh.reference_contract(h3)))
    bad["exports"][0]["behavior"] = ["does something"]
    fail = dh.grade_contract(h3, bad)
    assert fail["ok"] is False and fail["clauses"]["ok"] is False

    bad = json.loads(json.dumps(good))
    bad["exports"].append({
        "module": "netpkg.client", "symbol": "extra_helper",
        "kind": "function", "signature": "extra_helper()",
        "parameters": {}, "returns": "None", "raises": [],
        "behavior": ["extra"], "contract_refs": ["R1"],
        "testability": "pure"})
    fail = dh.grade_contract(case, bad)
    assert fail["ok"] is False and fail["extra"]

    bad = json.loads(json.dumps(good))
    bad["exports"].pop(0)
    assert dh.grade_contract(case, bad)["ok"] is False


def test_invariant_grade_rejects_missing_clause_or_bad_contract_refs():
    case = _case("H2_discount_cents")
    good_design = dh.reference_design(case)
    assert dh.grade_invariants(case, good_design,
                               good_design["api_contract"])["ok"] is True

    weak = json.loads(json.dumps(good_design))
    weak["invariants"] = ["discount_cents returns an int"]
    fail = dh.grade_invariants(case, weak, weak["api_contract"])
    assert fail["ok"] is False and fail["clauses"]["ok"] is False

    bad = json.loads(json.dumps(good_design))
    bad["invariants"][0]["contract_refs"] = ["GhostApi"]
    fail = dh.grade_invariants(case, bad, bad["api_contract"])
    assert fail["ok"] is False and fail["missing_refs"]

    bad = json.loads(json.dumps(good_design))
    bad["invariants"] = []
    assert dh.grade_invariants(case, bad,
                               bad["api_contract"])["ok"] is False


def test_leakage_audit_and_invariant_prompt_do_not_expose_heldout_data(tmp_path):
    case = _case("H4_get_with_retries")
    contract = dh.reference_contract(case)
    inv = it.normalize_invariants(
        dh.reference_invariants(case))[0]
    ws = dh.materialise_implementation(case, tmp_path / "impl")
    msgs = dh.build_invariant_prompt_fn(contract)(inv, ws, 2)
    prompt_text = "\n".join(m["content"] for m in msgs)
    assert "API CONTRACT (binding" in prompt_text
    assert inv["statement"] in prompt_text
    assert dh.audit_leakage(case, [prompt_text])["ok"] is True
    assert "test_retry_behavior" not in prompt_text
    assert "retry 4xx as well" not in prompt_text
    assert case["gold_files"]["netpkg/client.py"] not in prompt_text
    # Positive control for the leakage detector itself.
    bad_prompt = prompt_text + "\n" + case["gold_tests"][0]["name"] + "\n" + \
        case["gold_mutations"][0]["description"]
    leak = dh.audit_leakage(case, [bad_prompt])
    assert leak["ok"] is False and leak["hits"]


def test_selftest_end_to_end_invariants_hold_and_catch_mutants(tmp_path):
    report = dh.run_selftest(run_root=tmp_path / "selftest")
    assert report["summary"]["cases"] == 28
    assert report["summary"]["passed"] == 28, report
    assert report["summary"]["failed"] == 0
    assert report["summary"]["planner_satisfied"] == 28
    assert report["summary"]["contract_ok"] == 28
    assert report["summary"]["invariants_ok"] == 28
    assert report["summary"]["execution_enforced"] == 28
    assert report["summary"]["execution_strict"] == 28
    assert report["summary"]["baseline_ok"] == 28
    assert report["summary"]["mean_mutation_score"] == 1.0
    assert report["summary"]["mutation_score_basis"] == \
        "baseline_passing_tests_only"
    assert report["summary"]["baseline_failing_tests"] == 0
    assert report["summary"]["baseline_passing_tests"] > 0
    assert report["summary"]["baseline_failure_kinds"] == {}
    assert report["summary"]["mean_mutation_score_baseline_clean_cases"] == 1.0
    assert report["summary"]["generated_cases"] == 28
    assert report["summary"]["conformance_failed_cases"] == 0
    for c in report["cases"]:
        assert c["pass"] is True, c
        assert c["execution"]["strict"] is True
        assert c["execution"]["baseline_ok"] is True
        assert c["execution"]["all_invariants_tested"] is True
        assert c["leakage"]["ok"] is True
        assert c["design_check_failures"] == []


def test_run_case_rejects_weak_tests_and_violating_implementation(tmp_path):
    case = _case("H2_discount_cents")
    # Reference planner, but only a vacuous/basic test derived from invariants.
    weak_test = {
        "name": "test_weak", "kind": "positive",
        "code": ("from pricetag.pricing import discount_cents\n\n"
                 "def test_weak():\n    assert discount_cents(1000, 25) == 750\n")}
    weak = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        generated_tests=[weak_test], run_root=tmp_path / "weak",
        min_mutation_score=0.5, min_valid_mutants=3)
    assert weak["pass"] is False
    assert weak["execution"]["baseline_ok"] is True
    assert weak["execution"]["ok"] is False
    assert weak["execution"]["strict"] is False

    # A mutant implementation that drops the minimum clamp must fail baseline
    # when tested by the gold-derived invariant tests.
    src = case["gold_files"]["pricetag/pricing.py"]
    mutant_src = src.replace("return max(minimum, discounted)",
                             "return discounted")
    assert mutant_src != src
    bad_impl = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case),
        implementation_files={"pricetag/__init__.py": "",
                              "pricetag/pricing.py": mutant_src},
        run_root=tmp_path / "bad_impl")
    assert bad_impl["pass"] is False
    assert bad_impl["execution"]["ok"] is False
    assert bad_impl["execution"]["baseline_ok"] is False


@pytest.mark.parametrize("stop_status", ["needs_clarification",
                                          "needs_contract_spec"])
def test_recovery_persists_standard_answers_and_injects_them(tmp_path, stop_status):
    case = _case("H2_discount_cents")
    prompts: list[str] = []
    calls = {"n": 0}
    base = dh.make_fake_planner(case, prompts)

    def recovering_planner(ws, task, clarifications=None):
        calls["n"] += 1
        if not clarifications:
            return {"status": stop_status,
                    "questions": [{
                        "id": "Q1",
                        "text": "Which default minimum should apply?",
                        "why": "the spec does not pin default minimum",
                        "options": ["0", "5"], "default": "0"}],
                    "contract_gaps": ([{"id": "contract_params", "item": "minimum",
                                        "evidence": "default minimum unspecified"}]
                                      if stop_status == "needs_contract_spec" else []),
                    "design": {}}
        return base(ws, task, clarifications)

    def answer_provider(c, status, result):
        return [{"id": "Q1", "answer": "0"}]

    out_root = tmp_path / "recovery"
    report = dh.run_case(
        case, planner_fn=recovering_planner,
        test_chat_fn=dh.gold_test_chat(case),
        answer_provider=answer_provider, run_root=out_root,
        prompt_sink=prompts)
    assert report["pass"] is True, report
    assert report["recovery"]["answered"] is True
    assert report["recovery"]["clarification_rounds"]
    assert [a["status"] for a in report["recovery"]["attempts"]] == [
        stop_status, "satisfied"]
    ans_path = out_root / "task" / "answers.json"
    assert ans_path.is_file()
    payload = json.loads(ans_path.read_text(encoding="utf-8"))
    assert payload["lookup"]["Which default minimum should apply?"] == "0"
    assert payload["by_id"]["Q1"] == "0"
    assert calls["n"] == 2
    # The resumed planning-stage prompts carry the binding answer.
    assert any("RESOLVED CLARIFICATIONS" in p and "ANSWER: 0" in p
               for p in prompts)


def test_http_chat_wire_format_and_implementation_hook(tmp_path, monkeypatch):
    seen = {}

    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self._payload

    def fake_urlopen(req, timeout=1800.0):
        seen["url"] = req.full_url
        seen["timeout"] = timeout
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp(json.dumps({
            "choices": [{"message": {"content": '{"ok": true}'},
                         "finish_reason": "stop"}],
            "timings": {"prompt_n": 4, "predicted_n": 2},
        }).encode("utf-8"))

    monkeypatch.setattr(dh.urllib.request, "urlopen", fake_urlopen)
    res = dh.http_chat(8123, [{"role": "user", "content": "hi"}], 77,
                       model="m1")
    assert seen["url"] == "http://127.0.0.1:8123/v1/chat/completions"
    assert seen["body"]["model"] == "m1"
    assert seen["body"]["max_tokens"] == 77
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert res["content"] == '{"ok": true}'
    assert res["finish_reason"] == "stop"
    assert res["timings"]["prompt_n"] == 4

    case = _case("H2_discount_cents")
    called = {"n": 0}

    def implement(c, design_obj, task):
        called["n"] += 1
        assert design_obj["api_contract"]["exports"]
        return dict(c["gold_files"])

    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case),
        implementation_fn=implement, run_root=tmp_path / "impl_hook")
    assert report["pass"] is True, report
    assert called["n"] == 1
    assert report["implementation_source"] == "provided"


def test_live_test_chat_uses_reasoning_budget_on_every_turn(monkeypatch):
    seen = []

    def fake_http_chat(port, messages, n, **kwargs):
        seen.append({"port": port, "messages": messages, "n": n,
                     **kwargs})
        return {"content": "{}", "timings": {}}

    def fake_http_continue(port, previous_message_id, n, **kwargs):
        seen.append({"port": port, "previous_message_id": previous_message_id,
                     "n": n, **kwargs})
        return {"content": "{}", "timings": {}}

    monkeypatch.setattr(dh.it, "http_chat", fake_http_chat)
    monkeypatch.setattr(dh.it, "http_chat_continue", fake_http_continue)
    monkeypatch.setenv("INVARIANT_THINKING", "1")
    monkeypatch.setenv("INVARIANT_REASONING_BUDGET", "1234")
    monkeypatch.delenv("INVARIANT_REASONING_BUDGET_MESSAGE", raising=False)
    chat = dh.make_live_test_chat(8123, model="m1")
    msgs = [{"role": "user", "content": "hi"}]
    chat(msgs, 77)
    chat.continue_message("chatcmpl-1", 2000)
    assert len(seen) == 2
    assert seen[0]["messages"] == msgs
    assert seen[1]["previous_message_id"] == "chatcmpl-1"
    assert seen[1]["n"] == 2000
    for call in seen:
        assert call["port"] == 8123
        assert call["model"] == "m1"
        assert call["thinking"] is True
        assert call["reasoning_budget_tokens"] == 1234
        assert "Stop reasoning now" in call["reasoning_budget_message"]

    seen.clear()
    monkeypatch.setenv("INVARIANT_THINKING", "0")
    chat = dh.make_live_test_chat(8123)
    chat(msgs, 77)
    chat.continue_message("chatcmpl-2", 2000)
    for call in seen:
        assert call["thinking"] is False
        assert "reasoning_budget_tokens" not in call
        assert "reasoning_budget_message" not in call

    # Per-call overrides let concurrent benchmark workers use different
    # thinking/resume/budget settings without mutating os.environ.
    seen.clear()
    monkeypatch.setenv("INVARIANT_THINKING", "0")
    monkeypatch.setenv("INVARIANT_RESUME", "0")
    monkeypatch.setenv("INVARIANT_REASONING_BUDGET", "999")
    chat = dh.make_live_test_chat(
        8123, model="m2", thinking=True, resume=True,
        reasoning_budget=321, reasoning_budget_message="custom stop")
    assert hasattr(chat, "continue_message")
    chat(msgs, 55)
    chat.continue_message("chatcmpl-3", 999)
    for call in seen:
        assert call["model"] == "m2"
        assert call["thinking"] is True
        assert call["reasoning_budget_tokens"] == 321
        assert call["reasoning_budget_message"] == "custom stop"
    assert os.environ["INVARIANT_THINKING"] == "0"
    assert os.environ["INVARIANT_RESUME"] == "0"
    assert os.environ["INVARIANT_REASONING_BUDGET"] == "999"

    chat_no_resume = dh.make_live_test_chat(8123, thinking=False, resume=False)
    assert not hasattr(chat_no_resume, "continue_message")

    # Selective thinking: off for initial attempt, on for recovery/fresh.
    seen.clear()
    monkeypatch.setenv("INVARIANT_THINKING", "0")
    chat_recovery = dh.make_live_test_chat(
        8123, thinking="recovery", resume=True,
        reasoning_budget=222, reasoning_budget_message="recover stop")
    chat_recovery(msgs, 12)
    assert seen[-1]["thinking"] is False
    assert "reasoning_budget_tokens" not in seen[-1]
    chat_recovery.set_recovery_phase("recovery")
    chat_recovery(msgs, 12)
    assert seen[-1]["thinking"] is True
    assert seen[-1]["reasoning_budget_tokens"] == 222
    assert seen[-1]["reasoning_budget_message"] == "recover stop"
    chat_recovery.set_recovery_phase("initial")
    chat_recovery(msgs, 12)
    assert seen[-1]["thinking"] is False


def test_fail_fast_aborts_on_first_invariant_generation_failure(tmp_path):
    case = _case("H2_discount_cents")
    base_planner = dh.make_fake_planner(case)

    def planner(ws, task, clarifications=None):
        res = base_planner(ws, task, clarifications)
        if isinstance(res.get("design"), dict):
            invs = list(res["design"]["invariants"])
            invs.append({
                "id": "I2",
                "statement": "discount_cents returns an int for valid inputs",
                "target": "pricetag.pricing:discount_cents",
                "contract_refs": ["discount_cents"],
                "covers": ["discount_cents"], "oracle": "contract"})
            res["design"]["invariants"] = invs
        return res

    state = {"calls": 0}
    gold_payload = json.dumps({"tests": case["gold_tests"], "mutations": []})

    def chat(messages, n):
        state["calls"] += 1
        if state["calls"] == 1:
            return {"content": gold_payload, "timings": {"predicted_n": 20}}
        return {"content": "not json at all", "timings": {"predicted_n": 5}}

    out_root = tmp_path / "failfast"
    report = dh.run_case(
        case, planner_fn=planner, test_chat_fn=chat,
        run_root=out_root, fail_fast=True)
    assert report["pass"] is False
    assert report["early_abort"] == "invariant_generation_failed"
    assert report["execution"]["verdict"] == "invariant_generation_failed"
    assert report["execution"]["mutation_score"] is None
    assert report["execution"]["baseline_ok"] is False
    assert report["early_failure"]["invariant"] == "I2"
    assert report["generated_tests"]["per_invariant"][0]["n_tests"] > 0
    assert report["generated_tests"]["per_invariant"][1]["n_tests"] == 0
    assert state["calls"] == 3  # first invariant + one retry for the failed one
    assert not (out_root / "work").exists()  # mutation matrix skipped
    assert (out_root / "generated_tests.json").is_file()
    assert report["leakage"]["ok"] is True


def test_fail_fast_planner_failure_skips_invariant_generation(tmp_path):
    case = _case("H2_discount_cents")
    test_calls = {"n": 0}

    def planner(ws, task, clarifications=None):
        return {"status": "failed", "reason": "alignment unparsed",
                "failures": [{"id": "alignment_supervisor", "ok": False,
                              "evidence": "unparsed"}],
                "design": {}}

    def chat(messages, n):
        test_calls["n"] += 1
        return {"content": "{}", "timings": {}}

    report = dh.run_case(
        case, planner_fn=planner, test_chat_fn=chat,
        run_root=tmp_path / "planner_fail", fail_fast=True)
    assert report["pass"] is False
    assert report["early_abort"] == "planner_not_satisfied"
    assert report["execution"]["verdict"] == "planner_not_satisfied"
    assert test_calls["n"] == 0
    assert report["planner_reason"] == "alignment unparsed"
    assert (Path(tmp_path / "planner_fail") / "planner_result.json").is_file()


def test_run_live_fail_fast_stops_after_early_abort(tmp_path, monkeypatch):
    cases = dh.discover_cases()[:3]
    called: list[str] = []

    monkeypatch.setattr(dh, "make_live_planner",
                        lambda *a, **k: (lambda ws, task, clar=None: {}))
    monkeypatch.setattr(dh, "make_live_test_chat",
                        lambda *a, **k: (lambda msgs, n: {}))

    def fake_run_case(case, **kwargs):
        called.append(case["id"])
        return {"id": case["id"], "pass": False, "early_abort": "x",
                "planner_status": "failed", "planner_reason": "early",
                "contract": {"ok": False, "score": 0},
                "invariants": {"ok": False, "clauses": {"ratio": 0}},
                "execution": {"ok": False}, "recovery": {}, "leakage": {"ok": True}}

    monkeypatch.setattr(dh, "run_case", fake_run_case)
    report = dh.run_live(cases, port=9999, run_root=tmp_path / "live")
    assert called == [cases[0]["id"]]
    assert report["early_stopped"] == cases[0]["id"]
    assert report["requested_cases"] == 3
    assert report["summary"]["failed"] == 1


def test_run_case_uses_pluggable_evaluate_fn(tmp_path):
    case = _case("H2_discount_cents")
    calls = []

    def evaluate(rec, ws, work_root, **kwargs):
        calls.append((rec["invariant"]["id"], kwargs.get("coverage")))
        return it.validate_one(rec, ws, work_root, **kwargs)

    report = dh.run_case(
        case, planner_fn=dh.make_fake_planner(case),
        test_chat_fn=dh.gold_test_chat(case),
        evaluation_mode="blind", run_root=tmp_path / "eval_hook",
        evaluate_fn=evaluate)
    assert report["pass"] is True, report
    assert calls == [(case["id"], True)]


def test_classify_failure_covers_triage_classes():
    cases = [
        {"pass": False, "early_abort": "invariant_sizing_failed"},
        {"pass": False, "early_abort": "invariant_conformance_failed"},
        {"pass": False, "early_abort": "invariant_static_validation_failed"},
        {"pass": False, "early_abort": "invariant_generation_failed"},
        {"pass": False, "early_abort": "invariant_static_recovery_exhausted"},
        {"pass": False, "early_abort": "planner_not_satisfied"},
        {"pass": False, "early_abort": "contract_or_invariant_rubric_failed"},
        {"pass": False, "planner_status": "satisfied",
         "contract": {"ok": True}, "invariants": {"ok": True},
         "execution": {"ok": False, "baseline_ok": False},
         "leakage": {"ok": True}},
        {"pass": False, "planner_status": "satisfied",
         "contract": {"ok": True}, "invariants": {"ok": True},
         "execution": {"ok": False, "baseline_ok": True,
                       "verdict": "weak", "mutation_score": 0.5},
         "leakage": {"ok": True}},
        {"pass": False, "planner_status": "satisfied",
         "contract": {"ok": True}, "invariants": {"ok": True},
         "execution": {"ok": False, "baseline_ok": True,
                       "coverage": {"target_reached": False}},
         "leakage": {"ok": True}},
        {"pass": True, "execution": {"ok": True}},
    ]
    assert [dh.classify_failure(c) for c in cases] == [
        "sizing_failure", "conformance_failure",
        "static_validation_failure", "generation_failure",
        "static_recovery_exhausted", "planner_failure", "rubric_failure",
        "baseline_semantic_failure", "mutation_weakness",
        "coverage_failure", None]
    summary = dh.summarize_report([
        {"id": "A", "pass": False, "early_abort": "invariant_sizing_failed",
         "planner_status": "satisfied", "contract": {"ok": True, "score": 1},
         "invariants": {"ok": True, "clauses": {"ratio": 1}},
         "execution": {"ok": False}, "leakage": {"ok": True},
         "recovery": {}, "target_recovery": {"count": 0},
         "generated_tests": {}, "outcome": "fail",
         "clarification_mode": "autonomous"},
    ])
    assert summary["failure_classes"] == {"sizing_failure": 1}


def test_resolve_parallel_streams_respects_vram_slots_and_context(monkeypatch):
    monkeypatch.delenv("BENCH_MAX_STREAMS", raising=False)
    monkeypatch.delenv("BENCH_STREAM_TOKEN_RESERVE", raising=False)
    caps = dh.resolve_parallel_streams(
        10, server_np=10, ctx=131072, unified_kv=True)
    assert caps["context_cap"] == 8
    assert caps["max_safe"] == 7
    assert caps["effective"] == 7
    assert caps["capped"] is True
    # 65K unified KV only fits 4 streams at the 16K per-stream reserve.
    low_ctx = dh.resolve_parallel_streams(
        7, server_np=10, ctx=65536, unified_kv=True)
    assert low_ctx["context_cap"] == 4
    assert low_ctx["effective"] == 4
    # Never exceed server slots.
    few_slots = dh.resolve_parallel_streams(
        7, server_np=3, ctx=131072, unified_kv=True)
    assert few_slots["effective"] == 3
    # Explicit opt-in can raise the safe ceiling within ctx/slot limits.
    monkeypatch.setenv("BENCH_MAX_STREAMS", "8")
    wider = dh.resolve_parallel_streams(
        10, server_np=10, ctx=131072, unified_kv=True)
    assert wider["effective"] == 8


def test_run_live_runs_cases_in_parallel_when_requested(tmp_path, monkeypatch):
    import threading

    cases = [{"id": "A"}, {"id": "B"}, {"id": "C"}]
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    active = {"n": 0, "peak": 0}

    monkeypatch.setattr(dh, "make_live_planner",
                        lambda *a, **k: (lambda ws, task, clar=None: {}))
    monkeypatch.setattr(dh, "make_live_test_chat",
                        lambda *a, **k: (lambda msgs, n: {}))

    def fake_run_case(case, **kwargs):
        with lock:
            active["n"] += 1
            active["peak"] = max(active["peak"], active["n"])
        try:
            if case["id"] in ("A", "B"):
                barrier.wait(timeout=10)
            return {"id": case["id"], "pass": True, "early_abort": None,
                    "planner_status": "satisfied",
                    "contract": {"ok": True, "score": 1.0},
                    "invariants": {"ok": True, "clauses": {"ratio": 1.0}},
                    "execution": {"ok": True, "mutation_score": 1.0,
                                  "strict": True, "baseline_ok": True},
                    "recovery": {}, "leakage": {"ok": True}}
        finally:
            with lock:
                active["n"] -= 1

    monkeypatch.setattr(dh, "run_case", fake_run_case)
    report = dh.run_live(cases, port=9999,
                         run_root=tmp_path / "parallel_live",
                         fail_fast=False, parallel=2)
    assert report["parallel"] == 2
    assert active["peak"] == 2
    assert [c["id"] for c in report["cases"]] == ["A", "B", "C"]
    assert report["summary"]["passed"] == 3


def test_cli_discover_dry_run_and_usage(capsys):
    mod = dh
    assert mod.main([]) == 2
    assert mod.main(["--discover"]) == 0
    out = capsys.readouterr().out
    assert "H1_recent_window" in out and "H6_interval_merge" in out
    assert "H7_brackets_balanced" in out
    assert mod.main(["--dry-run", "--only", "H2_discount_cents"]) == 0
    text = capsys.readouterr().out
    data = json.loads(text)
    assert [c["id"] for c in data] == ["H2_discount_cents"]
    assert "gold_files" not in text and "gold_tests" not in text


def _summary_case(*, baseline_ok: bool, score: float, verdict: str,
                  conformance_ok, sizing_stats: dict | None = None) -> dict:
    entry = {"id": "I1", "n_tests": 2, "n_requested": 2,
             "n_parsed": 2, "n_accepted": 2, "n_rejected": 0,
             "conformance_ok": conformance_ok,
             "deduped_tests": 0, "merged_intents": 0}
    if sizing_stats is not None:
        entry["test_sizing"] = {"ok": True, "blocking": [],
                                "warnings": [], "stats": sizing_stats}
    return {
        "id": "case", "evaluation_mode": "blind", "pass": False,
        "strict_pass": False, "planner_status": "satisfied",
        "clarification_mode": "autonomous", "outcome": "fail",
        "contract": {"ok": True, "score": 1.0},
        "invariants": {"ok": True, "clauses": {"ratio": 1.0}},
        "recovery": {"answered": False},
        "target_recovery": {"count": 0},
        "generated_tests": {"source": "model_chat",
                            "per_invariant": [entry]},
        "execution": {
            "ok": False, "verdict": verdict, "strict": False,
            "mutation_score": score, "baseline_ok": baseline_ok,
            "suite_baseline_pass": baseline_ok,
            "baseline_tests": (
                {"total": 2, "passed": 2, "failed": 0, "flaky_excluded": 0,
                 "pass_ratio": 1.0, "failure_kinds": {}}
                if baseline_ok else
                {"total": 2, "passed": 1, "failed": 1, "flaky_excluded": 0,
                 "pass_ratio": 0.5, "failure_kinds": {"assertion": 1}}),
            "baseline_failing_tests": (
                [] if baseline_ok else
                [{"name": "test_bad", "failure_kind": "assertion"}]),
            "tests": [],
        },
    }


def test_summary_report_baseline_conformance_and_mutation_basis_fields():
    sized = {
        "deduped_tests": 1, "merged_intents": 1,
        "parameterized_functions": 2, "parameter_rows": 5,
        "duplicate_intents": 0, "uncovered_clauses": 1,
        "uncovered_hints": 2, "obligation_count": 4,
        "distinct_intent_count": 3, "test_functions": 2,
    }
    case_clean = _summary_case(
        baseline_ok=True, score=1.0, verdict="enforced",
        conformance_ok=True, sizing_stats=sized)
    case_clean["generated_tests"]["cross_invariant_dedupe"] = {
        "deduped_count": 2, "merged_intents": 2, "deduped": []}
    case_bad = _summary_case(
        baseline_ok=False, score=0.5,
        verdict="invariant_conformance_failed",
        conformance_ok=False)
    report = dh.summarize_report([case_clean, case_bad])
    # Existing schema keys remain present.
    assert report["cases"] == 2
    assert report["failed"] == 2
    assert report["baseline_ok"] == 1
    assert report["mean_mutation_score"] == 0.75
    assert report["mean_contract_score"] == 1.0
    assert report["mean_invariant_clause_ratio"] == 1.0
    # New honest reporting fields.
    assert report["generated_cases"] == 2
    assert report["conformance_failed_cases"] == 1
    assert report["sizing_failed_cases"] == 0
    assert report["baseline_clean_cases"] == 1
    assert report["baseline_passing_tests"] == 3
    assert report["baseline_failing_tests"] == 1
    assert report["baseline_test_pass_ratio"] == 0.75
    assert report["baseline_failure_kinds"] == {"assertion": 1}
    assert report["mutation_score_basis"] == "baseline_passing_tests_only"
    assert report["mean_mutation_score_baseline_clean_cases"] == 1.0
    assert report["deduped_tests"] == 3
    assert report["merged_intents"] == 3
    assert report["parameterized_functions"] == 2
    assert report["parameter_rows"] == 5
    assert report["uncovered_obligations"] == 1
    assert report["invariant_sizing"]["obligation_count"] == 4


def test_summary_report_static_recovery_fields():
    recovered = _summary_case(
        baseline_ok=True, score=1.0, verdict="enforced", conformance_ok=True)
    recovered["invariant_recovery_mode"] = "static"
    recovered["static_recovery_feedback_used"] = True
    recovered["static_recovery_exhausted"] = False
    recovered["generated_tests"]["recovery_mode"] = "static"
    recovered["generated_tests"]["per_invariant"][0]["static_recovery"] = {
        "mode": "static", "extra_attempts": 2, "recovered": True,
        "exhausted": False}
    exhausted = _summary_case(
        baseline_ok=False, score=None,
        verdict="invariant_static_recovery_exhausted",
        conformance_ok=False)
    exhausted["early_abort"] = "invariant_static_recovery_exhausted"
    exhausted["invariant_recovery_mode"] = "static"
    exhausted["static_recovery_feedback_used"] = True
    exhausted["static_recovery_exhausted"] = True
    exhausted["generated_tests"]["recovery_mode"] = "static"
    exhausted["generated_tests"]["per_invariant"][0]["static_recovery"] = {
        "mode": "static", "extra_attempts": 1, "recovered": False,
        "exhausted": True}
    report = dh.summarize_report([recovered, exhausted])
    assert report["static_recovery_cases"] == 2
    assert report["static_recovered_cases"] == 1
    assert report["static_recovery_exhausted_cases"] == 1
    assert report["static_recovery_extra_attempts"] == 3
    assert report["conformance_failed_cases"] == 1