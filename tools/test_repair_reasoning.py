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
