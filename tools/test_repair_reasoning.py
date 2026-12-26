"""CPU regression tests for optional repair reasoning-budget turns."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import longscope_twoagent as ta  # noqa: E402
from harness.config import HarnessConfig  # noqa: E402
from harness.phase.debug_plan import (  # noqa: E402
    RepairDebugState, parse_debug_reply, run_repair_debug_round)
from harness.prompting.reasoning import (  # noqa: E402
    DEFAULT_REPAIR_JSON_INSTRUCTION, DEFAULT_REPAIR_REASONING_MESSAGE,
    chat_reasoning_budget, repair_reasoning_plan)

import resume_phase_from_checkpoint as rs  # noqa: E402


class _Resp:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.body).encode()


def _capture_urlopen(monkeypatch, replies):
    seen: list[dict] = []
    remaining = list(replies)

    def fake_urlopen(req, timeout=60):
        seen.append(self_body(req))
        body = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return _Resp(body)

    monkeypatch.setattr(ta.urllib.request, "urlopen", fake_urlopen)
    return seen


def self_body(req):
    return {"url": req.full_url, "body": json.loads(req.data.decode())}


def _chat_reply(content='{"edits": []}', reasoning="thought"):
    return {
        "timings": {"prompt_n": 20, "predicted_n": 30},
        "choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": content,
            "reasoning_content": reasoning}}],
    }


def _reasoning_env(monkeypatch):
    monkeypatch.setenv("HARNESS_REPAIR_REASONING", "1")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING_EXTRA", "1600")
    monkeypatch.delenv("HARNESS_REPAIR_REASONING_BUDGET", raising=False)
    monkeypatch.delenv("HARNESS_REPAIR_REASONING_BUDGET_MESSAGE", raising=False)
    monkeypatch.setenv("HARNESS_CTX", "131072")
    monkeypatch.setenv("HARNESS_NP", "10")
    monkeypatch.setenv("HARNESS_KV_UNIFIED", "1")
    monkeypatch.setenv("HARNESS_CONTEXT_SAFETY_MARGIN", "64")
    for key in ("HARNESS_TOP_P", "HARNESS_SEED", "HARNESS_CHAT_MODEL",
                "HARNESS_TEMPERATURE", "HARNESS_TOP_K"):
        monkeypatch.delenv(key, raising=False)


def test_repair_reasoning_config_env_defaults_and_parsing(monkeypatch):
    for key in ("HARNESS_REPAIR_REASONING", "HARNESS_REPAIR_REASONING_EXTRA",
                "HARNESS_REPAIR_REASONING_BUDGET",
                "HARNESS_REPAIR_REASONING_BUDGET_MESSAGE"):
        monkeypatch.delenv(key, raising=False)
    cfg = HarnessConfig.from_env()
    assert cfg.execution.repair_reasoning is False
    assert cfg.execution.repair_reasoning_extra == 1600
    assert cfg.execution.repair_reasoning_budget is None
    assert cfg.execution.repair_reasoning_budget_message == ""

    monkeypatch.setenv("HARNESS_REPAIR_REASONING", "1")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING_EXTRA", "700")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING_BUDGET", "900")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING_BUDGET_MESSAGE", "json now")
    cfg2 = HarnessConfig.from_env()
    assert cfg2.execution.repair_reasoning is True
    assert cfg2.execution.repair_reasoning_extra == 700
    assert cfg2.execution.repair_reasoning_budget == 900
    assert cfg2.execution.repair_reasoning_budget_message == "json now"

    monkeypatch.setenv("HARNESS_REPAIR_REASONING_BUDGET", "not-an-int")
    assert HarnessConfig.from_env().execution.repair_reasoning_budget is None


def test_repair_reasoning_request_budget_json_tail_and_capture(
        tmp_path, monkeypatch):
    _reasoning_env(monkeypatch)
    seen = _capture_urlopen(monkeypatch, [_chat_reply()])
    ws = tmp_path / "ws"
    ws.mkdir()
    reply = ta.chat_with_reads(
        ws, 8091, "SYSTEM", "FAILURE: assertion failed. JSON:", 2500,
        stage="Phase 1 repair attempt 1", phase=1, slot=3, reasoning=True)
    assert reply["content"] == '{"edits": []}'
    assert reply["reasoning"] == "thought"
    assert reply["reasoning_budget_tokens"] == 1600
    assert len(seen) == 1
    req = seen[0]
    assert req["url"].endswith("/v1/chat/completions")
    body = req["body"]
    assert body["max_tokens"] == 4100
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["reasoning_budget_tokens"] == 1600
    assert body["reasoning_budget_message"] == DEFAULT_REPAIR_REASONING_MESSAGE
    assert body["id_slot"] == 3
    assert body["stream"] is False and body["cache_prompt"] is True
    messages = body["messages"]
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    assert messages[1]["role"] == "user"
    assert messages[1]["content"].endswith(DEFAULT_REPAIR_JSON_INSTRUCTION)
    assert not messages[1]["content"].rstrip().endswith("{")


def test_repair_reasoning_plan_respects_extra_and_budget_env():
    messages = [{"role": "system", "content": "s"},
                {"role": "user", "content": "u"}]
    env = {"HARNESS_REPAIR_REASONING_EXTRA": "300",
           "HARNESS_REPAIR_REASONING_BUDGET_MESSAGE": "stop and emit json"}
    total, budget, msg = repair_reasoning_plan(
        messages, 100, env=env)
    assert total == 400 and budget == 300
    assert msg == "stop and emit json"
    env2 = dict(env, HARNESS_REPAIR_REASONING_BUDGET="0")
    total2, budget2, msg2 = repair_reasoning_plan(messages, 100, env=env2)
    assert total2 == 100 and budget2 == 0
    assert msg2 == "stop and emit json"
    # explicit per-call message overrides env; empty env uses default message.
    total3, budget3, msg3 = repair_reasoning_plan(
        messages, 50, budget_tokens=20, budget_message="custom", env={})
    assert (total3, budget3) == (70, 20) and msg3 == "custom"
    assert DEFAULT_REPAIR_JSON_INSTRUCTION


def test_chat_with_reads_reasoning_handles_tool_rounds(tmp_path, monkeypatch):
    _reasoning_env(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text("def value():\n    return 42\n",
                               encoding="utf-8")
    seen = _capture_urlopen(monkeypatch, [
        _chat_reply('{"read": ["mod.py"]}', "inspect first"),
        _chat_reply('{"edits": []}', "final answer"),
    ])
    reply = ta.chat_with_reads(
        ws, 8091, "SYSTEM", "FAILURE: fix value. JSON:", 1000,
        rounds=2, stage="Phase 1 repair attempt 1", phase=1, reasoning=True)
    assert reply["content"] == '{"edits": []}'
    assert len(seen) == 2
    second_msgs = seen[1]["body"]["messages"]
    assert second_msgs[2] == {"role": "assistant",
                              "content": '{"read": ["mod.py"]}'}
    assert "TOOL RESULT:" in second_msgs[3]["content"]
    assert "def value()" in second_msgs[3]["content"]
    assert second_msgs[3]["content"].endswith(DEFAULT_REPAIR_JSON_INSTRUCTION)
    assert all(r["body"]["chat_template_kwargs"] == {"enable_thinking": True}
               for r in seen)


def test_chat_with_reads_default_off_ignores_repair_reasoning_env(
        tmp_path, monkeypatch):
    _reasoning_env(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    seen = {}

    def fake_post(port, prompt, n_predict, timeout=3600, draft_n=None,
                  slot=None, cancel=None):
        seen["prompt"] = prompt
        return {"content": '{"edits": []}', "tail": '{"edits": []}',
                "timings": {}}

    monkeypatch.setattr(ta, "_post", fake_post)
    reply = ta.chat_with_reads(ws, 8091, "SYSTEM", "FAILURE: fix. JSON:",
                               1000, stage="Phase 1 edits", phase=1)
    assert reply["content"] == '{"edits": []}'
    assert seen["prompt"].endswith("{")


def test_executor_turn_call_reasoning_uses_budget_endpoint(monkeypatch):
    _reasoning_env(monkeypatch)
    seen = _capture_urlopen(monkeypatch, [_chat_reply()])
    reply = ta.executor_turn_call(
        8091, " SYSTEM ", " FAILURE: fix. ", 1200, slot=2, reasoning=True)
    assert reply["content"] == '{"edits": []}'
    body = seen[0]["body"]
    assert seen[0]["url"].endswith("/v1/chat/completions")
    assert body["max_tokens"] == 2800
    assert body["reasoning_budget_tokens"] == 1600
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["messages"][1]["content"].endswith(
        DEFAULT_REPAIR_JSON_INSTRUCTION)


def test_chat_reasoning_budget_malformed_and_transport_errors(monkeypatch):
    _reasoning_env(monkeypatch)
    replies = [{"error": "boom"}]
    seen = _capture_urlopen(monkeypatch, replies)
    out = chat_reasoning_budget(
        8091, [{"role": "user", "content": "hi"}], 100)
    assert len(seen) == 1 and out["content"] == ""
    assert out["finish_reason"] is None
    # HTTP/connection exceptions return a safe error dict, not an exception.
    def fail_urlopen(req, timeout=60):
        raise OSError("connection refused")

    monkeypatch.setattr(ta.urllib.request, "urlopen", fail_urlopen)
    err = chat_reasoning_budget(
        8091, [{"role": "user", "content": "hi"}], 100)
    assert err["error"].startswith("transport error:")


def test_executor_skip_initial_phase_starts_at_gate_and_passes_reasoning(
        tmp_path, monkeypatch):
    from test_harness_repairs import (_FakeRuntime, _PostScript, _run_ws,
                                      _setup_run_env, _value_gate)
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_MUTATION", "0")
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING", "1")
    ws, task = _run_ws(tmp_path)
    (ws / "whack26" / "value.py").write_text("VALUE = 1\n", encoding="utf-8")
    ph = dict(task["phases"][0])
    ph["_resume_skip_initial"] = True
    ph["_resume_unknowns"] = []
    ph["_resume_directives"] = ["set value to 3"]
    task["_resume_phases"] = [ph]
    task["_resume_invariants"] = ["x"]
    calls = []

    def fake_chat_with_reads(ws_arg, port, system, msg, n_predict, **kw):
        calls.append({"stage": kw.get("stage"), "reasoning": kw.get("reasoning"),
                      "msg": msg})
        if "agent tests" in str(kw.get("stage") or ""):
            return {"content": json.dumps({"edits": []}), "timings": {}}
        return {"content": json.dumps({"edits": [{
            "path": "whack26/value.py", "find": "VALUE = 1",
            "replace": "VALUE = 3"}]}), "reasoning": "reasoned fix",
            "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat_with_reads)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt, protocol="resume")
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    repair_calls = [c for c in calls
                    if str(c.get("stage") or "").startswith("Phase 1 repair")]
    assert repair_calls, calls
    assert all(c["reasoning"] is True for c in repair_calls)
    assert "set value to 3" in repair_calls[0]["msg"]
    assert not any("SURVEY:" in c["msg"] for c in calls)
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert rec["repair_attempts"] == 1
    assert rec["unresolved"] is False


def test_resume_repair_only_reads_phase_context_from_journal(
        tmp_path, monkeypatch, capsys):
    from test_audit_runtime_pipeline import (_make_workspace_task,
                                             _patch_resume)
    task, task_dir, _, _ = _make_workspace_task(
        tmp_path, phases=[{"id": 1, "goal": "task goal", "files": ["a.py"]},
                          {"id": 2, "goal": "g2", "files": ["b.py"],
                           "depends_on": [1]}])
    journal = tmp_path / "j.jsonl"
    records = [
        {"type": "model_state", "seq": 1, "role": "planner", "phase": None,
         "stage": "Phase plan (initial)",
         "content": json.dumps({
             "phases": [{"id": 1, "goal": "journal goal",
                         "files": ["a.py"], "depends_on": []},
                        {"id": 2, "goal": "journal g2",
                         "files": ["b.py"], "depends_on": [1]}],
             "invariants": ["journal invariant"]})},
        {"type": "model_state", "seq": 2, "role": "executor", "phase": 1,
         "stage": "Phase 1 survey",
         "content": json.dumps({"unknowns": ["question one"]})},
        {"type": "model_state", "seq": 3, "role": "planner", "phase": 1,
         "stage": "Phase 1 planner directives",
         "content": json.dumps({"directives": ["keep it small"]})},
    ]
    journal.write_text("\n".join(json.dumps(r) for r in records) + "\n",
                       encoding="utf-8")
    capture = {}
    _patch_resume(monkeypatch, tmp_path, task, task_dir, capture=capture)
    rc = rs.main(["--task", "synth", "--journal", str(journal),
                  "--repair-only"])
    out = capsys.readouterr().out
    assert rc == 0, out
    sent = capture["task"]
    assert sent["_resume_invariants"] == ["journal invariant"]
    first = sent["_resume_phases"][0]
    assert first["goal"] == "journal goal"
    assert first["_resume_skip_initial"] is True
    assert first["_resume_unknowns"] == ["question one"]
    assert first["_resume_directives"] == ["keep it small"]
    # Only the first phase skips initial work; later phases still run normally.
    assert not sent["_resume_phases"][1].get("_resume_skip_initial")
    assert sent["_resume_phases"][1]["id"] == 2


def test_repair_debug_plan_config_defaults_and_parsing(monkeypatch):
    for key in ("HARNESS_REPAIR_DEBUG_PLAN", "HARNESS_REPAIR_DEBUG_N",
                "HARNESS_REPAIR_DEBUG_REASONING_BUDGET",
                "HARNESS_REPAIR_DEBUG_REASONING_MESSAGE",
                "HARNESS_REPAIR_DEBUG_ROUNDS"):
        monkeypatch.delenv(key, raising=False)
    ex = HarnessConfig.from_env().execution
    assert ex.repair_debug_plan is False
    assert ex.repair_debug_n == 2500
    assert ex.repair_debug_reasoning_budget == 4096
    assert ex.repair_debug_reasoning_message == ""
    assert ex.repair_debug_rounds == 4
    state = RepairDebugState.from_env()
    assert state.enabled is False and state.rounds == 4
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_PLAN", "1")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_N", "1800")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_REASONING_BUDGET", "6000")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_REASONING_MESSAGE", "plan json now")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_ROUNDS", "5")
    ex2 = HarnessConfig.from_env().execution
    assert ex2.repair_debug_plan is True and ex2.repair_debug_n == 1800
    assert ex2.repair_debug_reasoning_budget == 6000
    assert ex2.repair_debug_reasoning_message == "plan json now"
    assert ex2.repair_debug_rounds == 5
    state2 = RepairDebugState.from_env()
    assert (state2.enabled, state2.n_predict, state2.budget_tokens,
            state2.rounds) == (True, 1800, 6000, 5)
    assert state2.budget_message == "plan json now"


def test_parse_debug_reply_plan_and_edits():
    reply = {
        "content": json.dumps({
            "diagnosis": "tuple membership bug",
            "plan": ["normalise tag to single string", "check membership"],
            "edits": [{"path": "pkg/a.py", "symbol": "f",
                       "replace": "def f(): return 1"}],
        }),
        "reasoning": "reasoning text", "timings": {"predicted_n": 10},
    }
    info, block, executable = parse_debug_reply(reply, wall_s=1.5)
    assert executable is True and info["executable"] is True
    assert info["diagnosis"] == "tuple membership bug"
    assert info["plan"] == ["normalise tag to single string",
                            "check membership"]
    assert info["edits"] == 1 and info["reasoning_chars"] == 14
    assert "DEBUG PLAN" in block and "tuple membership bug" in block
    assert "step 2: check membership" in block
    # A plan without executable edits is still carried as context.
    info2, block2, executable2 = parse_debug_reply(
        {"content": json.dumps({"diagnosis": "root", "plan": ["step"]})})
    assert executable2 is False and info2["edits"] == 0
    assert "DEBUG PLAN" in block2


def test_debug_round_multiple_tool_calls_then_reasoning_plan(
        tmp_path, monkeypatch):
    _reasoning_env(monkeypatch)
    monkeypatch.setenv("HARNESS_REPAIR_REASONING", "0")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_PLAN", "1")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_N", "1500")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_REASONING_BUDGET", "4096")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_REASONING_MESSAGE",
                       "stop and emit plan")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_ROUNDS", "4")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text("def value():\n    return 42\n",
                               encoding="utf-8")
    final_plan = json.dumps({
        "diagnosis": "wrong return value",
        "plan": ["inspect mod.py", "change return to 7"],
        "edits": [{"path": "mod.py", "find": "return 42",
                   "replace": "return 7"}],
    })
    seen = _capture_urlopen(monkeypatch, [
        _chat_reply('{"read": ["mod.py"]}', "read source"),
        _chat_reply('{"grep": "return"}', "check usage"),
        _chat_reply(final_plan, "plan is ready"),
    ])
    import agent_log as alog
    log_path = tmp_path / "debug.json"
    alog.configure(log_path)
    try:
        state = RepairDebugState.from_env()
        out = run_repair_debug_round(
            state, ta.chat_with_reads, ws=ws, port=8091, system="SYS",
            prefix_actual="PREFIX", repair_msg="REPAIR MSG", hint="HINT",
            extra_live="", diff_txt="", small_guidance="",
            stage="Phase 1 debug plan", phase=1, slot=3)
    finally:
        alog.reset()
    assert len(seen) == 3
    assert out["reply"] is not None
    assert out["repair_msg"] == "REPAIR MSG"
    assert state.info["diagnosis"] == "wrong return value"
    assert state.info["plan"] == ["inspect mod.py", "change return to 7"]
    assert state.info["edits"] == 1 and state.info["executable"] is True
    assert state.info["reasoning_chars"] == len("plan is ready")
    assert "DEBUG PLAN" in state.hint_prefix()
    for idx, req in enumerate(seen):
        body = req["body"]
        assert req["url"].endswith("/v1/chat/completions")
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        assert body["max_tokens"] == 5596
        assert body["reasoning_budget_tokens"] == 4096
        assert body["reasoning_budget_message"] == "stop and emit plan"
        assert body["messages"][1]["content"].endswith(
            "The harness executes these edits immediately; no prose or markdown.")
    # Later tool rounds keep the accumulated context and tool outputs.
    third = seen[2]["body"]["messages"]
    assert len(third) == 6
    assert "def value()" in third[3]["content"]
    assert "42" in third[3]["content"]
    assert "return 42" in third[5]["content"]
    entries = alog.read_entries(log_path.with_suffix(".agent_log.jsonl"))
    assert any("Tool request" in e["title"] for e in entries)
    assert any("Tool result" in e["title"] for e in entries)
    assert any("debug plan" in e["title"] and e["kind"] == "thought"
               for e in entries)


def test_executor_debug_plan_executes_and_carries_plan_to_next_attempt(
        tmp_path, monkeypatch):
    from test_harness_repairs import (_FakeRuntime, _PostScript, _run_ws,
                                      _setup_run_env, _value_gate)
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=3)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_MUTATION", "0")
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING", "0")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_PLAN", "1")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_N", "1500")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_REASONING_BUDGET", "3000")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_ROUNDS", "1")
    ws, task = _run_ws(tmp_path)
    ph = dict(task["phases"][0])
    ph["_resume_skip_initial"] = True
    ph["_resume_unknowns"] = []
    ph["_resume_directives"] = ["set value to 3"]
    task["_resume_phases"] = [ph]
    task["_resume_invariants"] = ["x"]
    calls = []

    def fake_chat_with_reads(ws_arg, port, system, msg, n_predict, **kw):
        calls.append({"stage": kw.get("stage"), "reasoning": kw.get("reasoning"),
                      "msg": msg, "budget": kw.get("reasoning_budget_tokens")})
        stage = str(kw.get("stage") or "")
        if stage == "Phase 1 debug plan":
            return {"content": json.dumps({
                "diagnosis": "value is 0, needs 3",
                "plan": ["set value to 2 first", "then raise to 3"],
                "edits": [{"path": "whack26/value.py",
                           "find": "VALUE = 0",
                           "replace": "VALUE = 2"}],
            }), "reasoning": "debug thoughts", "timings": {}}
        if "agent tests" in stage:
            return {"content": json.dumps({"edits": []}), "timings": {}}
        vals = __import__("re").findall(r"VALUE = (\d+)", msg)
        cur = int(vals[-1]) if vals else 2
        return {"content": json.dumps({"edits": [{
            "path": "whack26/value.py", "find": f"VALUE = {cur}",
            "replace": "VALUE = 3"}]}), "reasoning": "", "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat_with_reads)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt, protocol="resume")
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    debug_calls = [c for c in calls if c["stage"] == "Phase 1 debug plan"]
    repair_calls = [c for c in calls
                    if str(c["stage"] or "").startswith("Phase 1 repair")]
    assert len(debug_calls) == 1
    assert debug_calls[0]["reasoning"] is True
    assert debug_calls[0]["budget"] == 3000
    # Attempt 1 executes the debug plan edits; attempt 2 is a normal repair
    # turn without per-turn reasoning, and sees the debug plan context.
    assert len(repair_calls) == 1
    assert repair_calls[0]["stage"] == "Phase 1 repair attempt 2"
    assert repair_calls[0]["reasoning"] is False
    assert "DEBUG PLAN" in repair_calls[0]["msg"]
    assert "value is 0, needs 3" in repair_calls[0]["msg"]
    assert "then raise to 3" in repair_calls[0]["msg"]
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert rec["repair_attempts"] == 2
    assert rec["repair_debug_plan"]["diagnosis"] == "value is 0, needs 3"
    assert rec["repair_debug_plan"]["edits"] == 1
    assert rec["repair_debug_plan"]["executable"] is True


def test_repair_escalation_config_defaults_and_parsing(monkeypatch):
    for key in ("HARNESS_REPAIR_ESCALATE",
                "HARNESS_REPAIR_ESCALATE_RAW_ATTEMPTS",
                "HARNESS_REPAIR_ESCALATE_THINKING_ATTEMPTS"):
        monkeypatch.delenv(key, raising=False)
    ex = HarnessConfig.from_env().execution
    assert ex.repair_escalate is False
    assert ex.repair_escalate_raw_attempts == 1
    assert ex.repair_escalate_thinking_attempts == 1
    state = RepairDebugState.from_env()
    assert state.escalation is False and state.enabled is False
    monkeypatch.setenv("HARNESS_REPAIR_ESCALATE", "1")
    monkeypatch.setenv("HARNESS_REPAIR_ESCALATE_RAW_ATTEMPTS", "2")
    monkeypatch.setenv("HARNESS_REPAIR_ESCALATE_THINKING_ATTEMPTS", "1")
    ex2 = HarnessConfig.from_env().execution
    assert ex2.repair_escalate is True
    assert ex2.repair_escalate_raw_attempts == 2
    assert ex2.repair_escalate_thinking_attempts == 1
    state2 = RepairDebugState.from_env()
    assert state2.escalation is True and state2.enabled is True
    assert (state2.raw_attempts, state2.thinking_attempts) == (2, 1)


def test_repair_escalation_guards_tier_progression_and_deferral():
    state = RepairDebugState.from_env({
        "HARNESS_REPAIR_ESCALATE": "1",
        "HARNESS_REPAIR_ESCALATE_RAW_ATTEMPTS": "1",
        "HARNESS_REPAIR_ESCALATE_THINKING_ATTEMPTS": "1",
    })
    recs: list[dict] = [{}]
    assert state.begin_attempt(1, recs) is False
    assert state.current_tier == "raw"
    assert recs[-1]["repair_tier"] == "raw"
    assert recs[-1]["repair_reasoning"] is False
    # Guard: a pure edit-format failure without an exhausted retry cycle
    # stays raw instead of escalating.
    recs[-1].update({"categories": ["find0"],
                     "rejected": [{"why": "find occurs 0x"}],
                     "needs_fix": True})
    recs.append({})
    assert state.begin_attempt(2, recs) is False
    assert state.current_tier == "raw"
    assert recs[-1]["escalation_trigger"].startswith("guard:")
    assert recs[-1]["repair_tier"] == "raw"

    # Applied raw edit + failing gate escalates to small-thinking turn.
    state2 = RepairDebugState.from_env({
        "HARNESS_REPAIR_ESCALATE": "1"})
    recs2: list[dict] = [{}]
    assert state2.begin_attempt(1, recs2) is False
    recs2[-1].update({"applied": ["pkg/a.py"], "needs_fix": True})
    recs2.append({})
    assert state2.begin_attempt(2, recs2) is True
    assert state2.current_tier == "thinking"
    assert recs2[-1]["repair_reasoning"] is True
    assert recs2[-1]["escalation_trigger"] == (
        "previous_attempt_applied_edits")
    # Thinking attempt still leaves the gate failing -> guarded debug tier.
    recs2[-1].update({"applied": ["pkg/a.py"], "needs_fix": True})
    recs2.append({})
    assert state2.begin_attempt(3, recs2) is False
    assert state2.current_tier == "debug"
    assert recs2[-1]["repair_tier"] == "debug"
    assert recs2[-1]["repair_reasoning"] is False
    state2.done = True
    recs2.append({})
    assert state2.begin_attempt(4, recs2) is False
    assert state2.current_tier == "raw"
    assert recs2[-1]["escalation_trigger"] == "post_debug_raw"

    # Exhausted retry cycle also allows escalation; pure rejection without
    # retry exhaustion deferred debug escalation on attempt 3.
    state3 = RepairDebugState.from_env({"HARNESS_REPAIR_ESCALATE": "1"})
    recs3: list[dict] = [{}]
    state3.begin_attempt(1, recs3)
    recs3[-1].update({"retry_attempted": True, "needs_fix": True})
    recs3.append({})
    assert state3.begin_attempt(2, recs3) is True
    assert state3.current_tier == "thinking"
    recs3[-1].update({"categories": ["find0"],
                      "rejected": [{"why": "find occurs 0x"}],
                      "needs_fix": True})
    recs3.append({})
    assert state3.begin_attempt(3, recs3) is False
    assert state3.current_tier == "raw"
    assert recs3[-1]["escalation_trigger"].startswith("guard:")
    assert state3.current_tier != "debug"
    assert state3.debug_run == 0


def test_executor_escalation_raw_then_thinking_then_debug_plan(
        tmp_path, monkeypatch):
    from test_harness_repairs import (_FakeRuntime, _PostScript, _run_ws,
                                      _setup_run_env, _value_gate)
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=4)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_MUTATION", "0")
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING", "0")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_PLAN", "0")
    monkeypatch.setenv("HARNESS_REPAIR_ESCALATE", "1")
    monkeypatch.setenv("HARNESS_REPAIR_ESCALATE_RAW_ATTEMPTS", "1")
    monkeypatch.setenv("HARNESS_REPAIR_ESCALATE_THINKING_ATTEMPTS", "1")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_N", "1500")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_REASONING_BUDGET", "4096")
    monkeypatch.setenv("HARNESS_REPAIR_DEBUG_ROUNDS", "1")
    ws, task = _run_ws(tmp_path)
    ph = dict(task["phases"][0])
    ph["_resume_skip_initial"] = True
    ph["_resume_unknowns"] = []
    ph["_resume_directives"] = ["set value to 3"]
    task["_resume_phases"] = [ph]
    task["_resume_invariants"] = ["x"]
    calls = []

    def fake_chat_with_reads(ws_arg, port, system, msg, n_predict, **kw):
        stage = str(kw.get("stage") or "")
        calls.append({"stage": stage, "reasoning": kw.get("reasoning"),
                      "budget": kw.get("reasoning_budget_tokens"),
                      "msg": msg})
        if stage == "Phase 1 repair attempt 1":
            return {"content": json.dumps({"edits": [{
                "path": "whack26/value.py", "find": "VALUE = 0",
                "replace": "VALUE = 1"}]}), "reasoning": "", "timings": {}}
        if stage == "Phase 1 repair attempt 2":
            return {"content": json.dumps({"edits": [{
                "path": "whack26/value.py", "find": "VALUE = 1",
                "replace": "VALUE = 2"}]}), "reasoning": "small thought",
                "timings": {}}
        if stage == "Phase 1 debug plan":
            return {"content": json.dumps({
                "diagnosis": "raise value to 3",
                "plan": ["final edit to 3"],
                "edits": [{"path": "whack26/value.py", "find": "VALUE = 2",
                           "replace": "VALUE = 3"}],
            }), "reasoning": "debug thought", "timings": {}}
        if "agent tests" in stage:
            return {"content": json.dumps({"edits": []}), "timings": {}}
        return {"content": json.dumps({"edits": []}), "timings": {}}

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat_with_reads)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt, protocol="resume")
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    stages = [c["stage"] for c in calls]
    assert stages.index("Phase 1 repair attempt 1") < stages.index(
        "Phase 1 repair attempt 2") < stages.index("Phase 1 debug plan")
    repair1 = next(c for c in calls if c["stage"] == "Phase 1 repair attempt 1")
    repair2 = next(c for c in calls if c["stage"] == "Phase 1 repair attempt 2")
    dbg = next(c for c in calls if c["stage"] == "Phase 1 debug plan")
    assert repair1["reasoning"] is False
    assert repair2["reasoning"] is True
    assert dbg["reasoning"] is True and dbg["budget"] == 4096
    assert "Phase 1 repair attempt 3" not in stages
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert rec["repair_attempts"] == 3
    tiers = [r["repair_tier"] for r in rec["repair_attempt_records"]]
    assert tiers == ["raw", "thinking", "debug"]
    assert rec["repair_debug_plan"]["diagnosis"] == "raise value to 3"
    assert rec["repair_escalation"]["enabled"] is True
    assert rec["repair_escalation"]["raw_run"] == 1
    assert rec["repair_escalation"]["thinking_run"] == 1
    assert rec["repair_escalation"]["debug_run"] == 1


def test_semantic_gate_config_defaults_and_parsing(monkeypatch):
    for key in ("HARNESS_SEMANTIC_GATE", "HARNESS_SEMANTIC_GATE_N",
                "HARNESS_SEMANTIC_GATE_REASONING",
                "HARNESS_SEMANTIC_GATE_REASONING_BUDGET",
                "HARNESS_SEMANTIC_GATE_MAX_PROBES",
                "HARNESS_SEMANTIC_GATE_MAX_REPAIRS"):
        monkeypatch.delenv(key, raising=False)
    ex = HarnessConfig.from_env().execution
    assert ex.semantic_gate is False
    assert ex.semantic_gate_n == 2000
    assert ex.semantic_gate_reasoning is True
    assert ex.semantic_gate_reasoning_budget == 1600
    assert ex.semantic_gate_max_probes == 8
    assert ex.semantic_gate_max_repairs == 2
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE", "1")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_N", "1800")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_REASONING", "0")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_REASONING_BUDGET", "2200")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_MAX_PROBES", "5")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_MAX_REPAIRS", "4")
    ex2 = HarnessConfig.from_env().execution
    assert ex2.semantic_gate is True
    assert (ex2.semantic_gate_n, ex2.semantic_gate_reasoning,
            ex2.semantic_gate_reasoning_budget,
            ex2.semantic_gate_max_probes,
            ex2.semantic_gate_max_repairs) == (1800, False, 2200, 5, 4)


def test_semantic_probe_extraction_and_file_isolation(tmp_path, monkeypatch):
    from harness.phase import semantic_gate as sg
    content = json.dumps({"tests": [
        {"name": "test_a", "source": "```python\ndef test_a():\n"
                                    "    assert 1 + 1 == 2\n```"},
        {"name": "test_bad", "source": "def broken(:\n    pass\n"},
        {"name": "test_no_fn", "source": "x = 1\n"},
        "def test_b():\n    assert True\n",
        {"name": "test_dup", "source": "def test_a():\n    assert True\n"},
        {"name": "test_missing",
         "source": "def test_missing():\n    assert NoteStore() is None\n"},
        {"name": "test_c", "source": "def test_c():\n    assert 2 * 2 == 4\n"},
    ]})
    blocks = sg._extract_probes(content, 5)
    assert len(blocks) == 3
    assert sg._undefined_probe_names(
        "def test_x():\n    assert NoteStore() is None\n") == ["NoteStore"]
    assert blocks[0].startswith("def test_a")
    assert "def test_b()" in blocks[1]
    assert "def test_c()" in blocks[2]
    file_src = sg._probe_file_source(blocks)
    assert "import pytest" in file_src and "def test_a()" in file_src

    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "mod.py").write_text("def value():\n    return 2\n",
                                       encoding="utf-8")
    good = ("def test_value():\n    from pkg.mod import value\n"
            "    assert value() == 2\n")
    bad = ("def test_value():\n    from pkg.mod import value\n"
           "    assert value() == 3\n")
    rel = "tests/test_semantic_phase1.py"
    ok = sg.run_probe_file(ws, good, rel)
    assert ok["exit"] == 0, ok
    fail = sg.run_probe_file(ws, bad, rel)
    assert fail["exit"] != 0
    assert any("assert" in ln.lower() for ln in fail["tail"]), fail
    # Probe execution happens in an isolated copy, not the live workspace.
    assert not (ws / rel).exists()


def test_executor_semantic_gate_blocks_visible_green_and_repairs(
        tmp_path, monkeypatch):
    from test_harness_repairs import (_FakeRuntime, _PostScript, _run_ws,
                                      _setup_run_env, _value_gate)
    from harness.phase import semantic_gate as sg
    script = _PostScript(mode="fixed")
    _setup_run_env(monkeypatch, tmp_path, script, prefetch="0",
                   repair_attempts=2)
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_MUTATION", "0")
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    monkeypatch.setenv("HARNESS_REPAIR_REASONING", "0")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE", "1")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_N", "1200")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_REASONING_BUDGET", "600")
    monkeypatch.setenv("HARNESS_SEMANTIC_GATE_MAX_PROBES", "3")
    ws, task = _run_ws(tmp_path)
    (ws / "whack26" / "value.py").write_text("VALUE = 3\n", encoding="utf-8")
    ph = dict(task["phases"][0])
    ph["_resume_skip_initial"] = True
    ph["_resume_unknowns"] = []
    ph["_resume_directives"] = ["make VALUE four"]
    task["_resume_phases"] = [ph]
    task["_resume_invariants"] = ["x"]
    calls = []

    def fake_chat_with_reads(ws_arg, port, system, msg, n_predict, **kw):
        stage = str(kw.get("stage") or "")
        calls.append({"stage": stage, "msg": msg, "kw": kw})
        if stage in ("Phase 1 semantic tests",
                     "Phase 1 semantic verification"):
            return {"content": json.dumps({"tests": [{
                "name": "test_value_four",
                "source": "def test_value_four():\n"
                          "    from whack26.value import VALUE\n"
                          "    assert VALUE == 4\n"}]}),
                "reasoning": "edge case probe", "timings": {}}
        if stage == "Phase 1 repair attempt 1":
            return {"content": json.dumps({"edits": [{
                "path": "whack26/value.py", "find": "VALUE = 3",
                "replace": "VALUE = 4"}]}), "reasoning": "", "timings": {}}
        if "agent tests" in stage:
            return {"content": json.dumps({"edits": []}), "timings": {}}
        return {"content": json.dumps({"edits": []}), "timings": {}}

    def fake_probe_file(ws_arg, source, rel, py_gate=None):
        txt = (Path(ws_arg) / "whack26" / "value.py").read_text(
            encoding="utf-8")
        if "VALUE = 4" in txt:
            return {"exit": 0, "tail": ["1 passed"], "last": "1 passed"}
        return {"exit": 1,
                "tail": ["E       assert 3 == 4",
                         "tests/test_semantic_phase1.py:3: AssertionError"],
                "last": "1 failed"}

    monkeypatch.setattr(sg, "run_probe_file", fake_probe_file)
    monkeypatch.setattr(ta, "chat_with_reads", fake_chat_with_reads)
    rt = _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    gate, _ = _value_gate()
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=gate, runtime=rt, protocol="resume")
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    sem_calls = [c for c in calls if c["stage"] == "Phase 1 semantic tests"]
    repair_calls = [c for c in calls
                    if str(c["stage"] or "").startswith("Phase 1 repair")]
    assert len(sem_calls) == 1
    sem_kw = sem_calls[0]["kw"]
    assert sem_kw.get("reasoning") is True
    assert sem_kw.get("reasoning_budget_tokens") == 600
    assert len(repair_calls) == 1
    assert "SEMANTIC GATE FAILED" in repair_calls[0]["msg"]
    assert "assert VALUE == 4" in repair_calls[0]["msg"]
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0, rec
    assert rec["repair_attempts"] == 1
    assert rec["unresolved"] is False
    assert rec["semantic_gate"]["enabled"] is True
    assert rec["semantic_gate"]["passed"] is True
    assert rec["semantic_gate"]["generated"] is True
    assert rec["semantic_gate"]["probes"] == 1
    assert rec["semantic_gate"]["probe_runs"] == 2


def test_semantic_gate_marks_suspect_probes_inconclusive_after_max_repairs(
        tmp_path, monkeypatch):
    from harness.phase import semantic_gate as sg
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    import agent_log as alog
    log_path = tmp_path / "sem.json"
    alog.configure(log_path)
    try:
        state = sg.SemanticGateState(
            enabled=True, ws=ws,
            task={"spec": ["VALUE should be 2"], "title": "t"},
            ph={"id": 1, "goal": "set value", "files": ["mod.py"]},
            max_probes=2, max_repairs=1,
            chat_fn=lambda *a, **k: {
                "content": json.dumps({"tests": [{
                    "name": "test_never",
                    "source": "def test_never():\n"
                              "    from mod import VALUE\n"
                              "    assert VALUE == 999\n"}]}),
                "reasoning": "", "timings": {}})
        monkeypatch.setattr(sg, "run_probe_file", lambda *a, **k: {
            "exit": 1, "tail": ["E assert 1 == 999"], "last": "1 failed"})
        first = state.check()
        assert first and "SEMANTIC GATE FAILED" in first
        assert state.passed is False and state.inconclusive is False
        assert state.probe_runs == 1
        second = state.check()
        assert second == ""
        assert state.passed is True and state.inconclusive is True
        assert state.probe_runs == 2
        summary = state.summary()
        assert summary["inconclusive"] is True
        assert summary["max_repairs"] == 1
    finally:
        alog.reset()


def test_semantic_gate_verifier_filters_invalid_probes(tmp_path, monkeypatch):
    from harness.phase import semantic_gate as sg
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    import agent_log as alog
    log_path = tmp_path / "semverify.json"
    alog.configure(log_path)
    calls = []

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        stage = str(kw.get("stage") or "")
        calls.append(stage)
        if stage == "Phase 1 semantic tests":
            return {"content": json.dumps({"tests": [
                {"name": "test_good",
                 "source": "def test_good():\n    from mod import VALUE\n"
                           "    assert VALUE == 1\n"},
                {"name": "test_bad",
                 "source": "def test_bad():\n    from mod import VALUE\n"
                           "    assert VALUE == 999\n"},
            ]}), "reasoning": "", "timings": {}}
        if stage == "Phase 1 semantic verification":
            return {"content": json.dumps({"tests": [
                {"name": "test_good",
                 "source": "def test_good():\n    from mod import VALUE\n"
                           "    assert VALUE == 1\n"},
            ]}), "reasoning": "reviewed", "timings": {}}
        return {"content": json.dumps({"tests": []}), "timings": {}}

    try:
        state = sg.SemanticGateState(
            enabled=True, ws=ws, task={"spec": ["VALUE is 1"]},
            ph={"id": 1, "goal": "check value", "files": ["mod.py"]},
            max_probes=4, max_repairs=2, chat_fn=fake_chat)
        monkeypatch.setattr(sg, "run_probe_file", lambda *a, **k: {
            "exit": 0, "tail": ["1 passed"], "last": "1 passed"})
        assert state.check() == ""
        assert calls == ["Phase 1 semantic tests",
                         "Phase 1 semantic verification"]
        assert state.raw_probe_count == 2
        assert len(state.probe_blocks) == 1
        assert "test_good" in state.probe_source
        assert "test_bad" not in state.probe_source
        assert state.passed is True
        summary = state.summary()
        assert summary["raw_probes"] == 2
        assert summary["probes"] == 1
    finally:
        alog.reset()


def test_semantic_gate_verifier_rejection_fails_open_inconclusive(
        tmp_path):
    from harness.phase import semantic_gate as sg
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    import agent_log as alog
    alog.configure(tmp_path / "semreject.json")
    calls = []

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        stage = str(kw.get("stage") or "")
        calls.append(stage)
        if stage == "Phase 1 semantic tests":
            return {"content": json.dumps({"tests": [{
                "name": "test_bad",
                "source": "def test_bad():\n    assert False\n"}]}),
                "timings": {}}
        if stage == "Phase 1 semantic verification":
            return {"content": json.dumps({"tests": []}), "timings": {}}
        return {"content": json.dumps({"tests": []}), "timings": {}}

    try:
        state = sg.SemanticGateState(
            enabled=True, ws=ws, task={"spec": ["x"]},
            ph={"id": 1, "goal": "g", "files": ["mod.py"]},
            chat_fn=fake_chat)
        assert state.check() == ""
        assert calls == ["Phase 1 semantic tests",
                         "Phase 1 semantic verification"]
        assert state.passed is True and state.inconclusive is True
        assert state.probe_blocks == []
        assert "rejected all probes" in state.error
    finally:
        alog.reset()



