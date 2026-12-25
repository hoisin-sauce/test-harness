"""Model-generation failure modes across all 13 longscope_twoagent call sites.

Every test asserts SAFE behaviour: malformed model output is rejected, retried
or recorded as failure; it never crashes with AttributeError/TypeError and
never turns a model failure into verified success or a bad workspace edit.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402
import mutation as mutation_mod  # noqa: E402
import outcome as _outcome  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_harness_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("HARNESS_") or k.startswith("LLAMA_"):
            monkeypatch.delenv(k, raising=False)
    ta._DOC_LOCAL.__dict__.pop("warnings", None)
    yield
    ta._DOC_LOCAL.__dict__.pop("warnings", None)
    ta._agent_log.reset()
    ta._events.configure(None, None)


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "value.py").write_text("VALUE = 0\n", encoding="utf-8")
    (ws / "tests" / "test_value.py").write_text(
        "def test_value():\n    assert True\n", encoding="utf-8")
    return ws


def _task(phases=None, required=None) -> dict:
    phases = phases or [
        {"id": 1, "goal": "set value", "files": ["whack26/value.py"],
         "depends_on": []},
        {"id": 2, "goal": "next", "files": ["whack26/value.py"],
         "depends_on": [1]},
        {"id": 3, "goal": "last", "files": ["whack26/value.py"],
         "depends_on": [2]},
    ]
    return {
        "id": "t_model_failures",
        "title": "model failure test",
        "spec": ["Set VALUE to 3"],
        "required_files": required or ["whack26/value.py"],
        "visible_test_paths": ["tests/test_value.py"],
        "phase_tests": ["tests/test_value.py"],
        "phases": phases,
        "visible": True,
    }


class _FakeRuntime:
    def __init__(self, npar: int = 3, port: int = 9997,
                 save_dir: Path | None = None):
        self.port = port
        self.npar = npar
        self.planner = "self"
        self.plan_port = port
        self.pool = ta.SlotPool(list(range(npar)))
        self.parent_slot = None
        self.request_broker = None
        self.plan_proc = None
        self.exec_proc = None
        self.slot_save_dir = save_dir or Path(".")

    def plan_up(self):
        return self.exec_proc

    def plan_down(self):
        return None


def _raw(content):
    return {"content": content,
            "tail": content if isinstance(content, str) else "",
            "reasoning": "", "timings": {"prompt_n": 10, "predicted_n": 2}}


def _ok(obj) -> dict:
    return _raw(json.dumps(obj))


def _classify(prompt: str, n_predict: int) -> str:
    if n_predict == 0 and "REPAIR STRATEGY:" in prompt:
        return "prefetch"
    if "SURVEY: what do you need to know?" in prompt:
        return "survey"
    if "Split the task into 3-5 ordered phases" in prompt:
        return "plan_retry" if "Your previous reply was not a plan" in prompt else "plan"
    if "EXECUTOR QUESTIONS:" in prompt:
        return "directives"
    if "SELF-REVIEW:" in prompt:
        return "self_review"
    if "Write regression tests for what PHASE" in prompt:
        return "agent_tests"
    if "Your tests are not sufficient:" in prompt:
        return "strengthen"
    if "FINAL REPAIR" in prompt and "Your previous reply was rejected because:" in prompt:
        return "final_repair_retry"
    if "A hidden acceptance test failed:" in prompt:
        if "YOUR PREVIOUS REPLY CONTAINED NO USABLE EDITS" in prompt:
            return "final_repair_retry"
        return "final_repair"
    if "Your previous reply was rejected because:" in prompt:
        return "repair_retry"
    if "THE PHASE TESTS FAILED:" in prompt:
        if "YOUR PREVIOUS EDITS WERE REJECTED:" in prompt:
            return "repair_retry"
        if "ALTERNATIVE STRATEGY" in prompt:
            return "repair_alt"
        return "repair"
    if "YOUR PREVIOUS EDITS WERE REJECTED:" in prompt:
        return "act_reject_retry"
    if "You emitted no edits. Emit at least one minimal edit now" in prompt:
        return "act_retry"
    if "INCOMPLETE PHASE: you have not edited these declared target files yet" in prompt:
        return "continue"
    if "DIRECTIVES:" in prompt:
        return "act"
    return "other"


def _valid_plan() -> dict:
    return {"phases": [
        {"id": 1, "goal": "set value", "files": ["whack26/value.py"],
         "depends_on": []},
        {"id": 2, "goal": "next", "files": ["whack26/value.py"],
         "depends_on": [1]},
        {"id": 3, "goal": "last", "files": ["whack26/value.py"],
         "depends_on": [2]},
    ], "invariants": ["x"]}


def _default_act(prompt, n_predict, calls):
    if "VALUE = 0" in prompt:
        return _ok({"edits": [{"path": "whack26/value.py",
                               "find": "VALUE = 0", "replace": "VALUE = 1"}]})
    return _ok({"edits": []})


_DEFAULT_HANDLERS = {
    "plan": _ok(_valid_plan()),
    "plan_retry": _ok(_valid_plan()),
    "survey": _ok({"unknowns": []}),
    "directives": _ok({"directives": ["set value"]}),
    "act": _default_act,
    "act_retry": _ok({"edits": []}),
    "act_reject_retry": _ok({"edits": []}),
    "continue": _ok({"edits": []}),
    "agent_tests": _ok({"edits": []}),
    "self_review": _ok({"ok": True}),
    "strengthen": _ok({"edits": []}),
    "repair": _ok({"edits": []}),
    "repair_alt": _ok({"edits": []}),
    "repair_retry": _ok({"edits": []}),
    "final_repair": _ok({"edits": []}),
    "final_repair_retry": _ok({"edits": []}),
    "prefetch": _raw(""),
    "other": _ok({}),
}


def _script(handlers: dict | None = None):
    handlers = dict(handlers or {})
    calls: list[dict] = []

    def post(port, prompt, n_predict, timeout=3600, draft_n=None,
             slot=None, cancel=None):
        cat = _classify(prompt, n_predict)
        calls.append({"cat": cat, "prompt": prompt, "n_predict": n_predict,
                      "slot": slot})
        h = handlers.get(cat, handlers.get("*", _DEFAULT_HANDLERS.get(cat)))
        if h is None:
            return _ok({})
        if isinstance(h, Exception):
            raise h
        res = h(prompt, n_predict, calls) if callable(h) else h
        if isinstance(res, Exception):
            raise res
        return res

    post.calls = calls
    return post


def _setup(monkeypatch, tmp_path: Path, script=None, env: dict | None = None):
    defaults = {
        "HARNESS_PLANNER_THINKING": "0",
        "HARNESS_MUTATION": "0",
        "HARNESS_MUTMUT": "0",
        "HARNESS_SKELETON": "0",
        "HARNESS_REPAIR_PREFETCH": "0",
        "HARNESS_PARALLEL_REPAIR": "1",
        "HARNESS_REPAIR_ATTEMPTS": "1",
        "HARNESS_PREFETCH_WAIT_S": "0",
        "HARNESS_SELF_REVIEW": "0",
        "HARNESS_FAIL_FAST_PHASE": "0",
        "HARNESS_MUTATION_STRICT": "1",
        "HARNESS_ACT_CONTINUE": "1",
    }
    defaults.update(env or {})
    for k, v in defaults.items():
        monkeypatch.setenv(k, str(v))
    if script is not None:
        monkeypatch.setattr(ta, "_post", script)
    events_path = tmp_path / "events.jsonl"
    ta._events.configure(events_path, tmp_path / "questions.json")
    ta._agent_log.configure(tmp_path / "agent_log")
    return events_path


def _direct_setup(monkeypatch, tmp_path: Path, script=None):
    if script is not None:
        monkeypatch.setattr(ta, "_post", script)
    ta._events.configure(tmp_path / "events.jsonl", tmp_path / "questions.json")
    ta._agent_log.configure(tmp_path / "agent_log")


def _gate_expect(expected: int = 3):
    def gate(w):
        try:
            src = (Path(w) / "whack26" / "value.py").read_text(encoding="utf-8")
        except OSError:
            return {"exit": 1, "s": 0.01, "tail": ["E missing file"],
                    "last": "missing file"}
        m = re.search(r"VALUE\s*=\s*(\d+)", src)
        val = int(m.group(1)) if m else -1
        if val == expected:
            return {"exit": 0, "s": 0.01, "tail": ["1 passed"],
                    "last": "1 passed"}
        return {"exit": 1, "s": 0.01,
                "tail": [f"E assert VALUE == {expected}",
                         f"FAILED tests/test_value.py::test_value - VALUE={val}"],
                "last": "failed"}
    return gate


def _pass_gate(w):
    return {"exit": 0, "s": 0.01, "tail": ["1 passed"], "last": "1 passed"}


def _run(ws, task, tmp_path, gate, runtime=None, max_phases=1):
    rt = runtime or _FakeRuntime(npar=3, save_dir=tmp_path / "slots")
    return ta.run(ws, task, tmp_path / "run", max_phases=max_phases,
                  gate=gate, runtime=rt)


def _value(ws: Path) -> str:
    return (ws / "whack26" / "value.py").read_text(encoding="utf-8")


def _norm_paths(items) -> list[str]:
    return [str(x).replace("\\", "/") for x in (items or [])]


def _assert_not_verified(gate_result):
    oc = _outcome.compute_outcome({
        "gates": {"visible": gate_result or {"exit": 1, "tail": ["failed"]},
                  "hidden": {"exit": 0, "tail": ["ok"]}},
        "oracle": {"final": {"ok": bool((gate_result or {}).get("exit", 1) == 0)}},
        "corpus": {"ok": True}, "integrity": {"ok": True},
    })
    assert oc["outcome"] != "success_verified"


# ===========================================================================
# 1. Planner initial phase plan (lines ~5585-5631)
# ===========================================================================

def test_site1_planner_plan_empty_none_content(tmp_path, monkeypatch):
    script = _script({"plan": _raw(None), "plan_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"]
    assert out["plan"] == {}
    assert out.get("plan_fallback") is True
    assert len(out["phases"]) == 1
    assert [c["cat"] for c in script.calls].count("plan_retry") == 1


def test_site1_planner_plan_prose_markdown(tmp_path, monkeypatch):
    prose = "```markdown\nHere is my plan:\n1. do it\n```"
    script = _script({"plan": _raw(prose), "plan_retry": _raw(prose)})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"]
    assert out.get("plan_fallback") is True
    assert out["phases"]


def test_site1_planner_plan_truncated_three_phase_salvaged(tmp_path, monkeypatch):
    truncated = ('{"phases":['
                 '{"id":1,"goal":"set value","files":["whack26/value.py"]},'
                 '{"id":2,"goal":"next","files":["whack26/value.py"]},'
                 '{"id":3,"goal":"last","files":["whack26/value.py"]},'
                 '{"id":4,"goal":"trun')
    # strict JSON fails; the lenient parser salvages the 3 complete phases
    assert ta.json_obj(truncated) is None
    salvaged = ta.json_obj_lenient(truncated) or {}
    assert len(salvaged.get("phases") or []) == 3
    script = _script({"plan": _raw(truncated),
                      "plan_retry": _ok(_valid_plan())})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"] is None
    assert not out.get("plan_fallback")
    assert len(out["plan"]["phases"]) == 3
    assert [c["cat"] for c in script.calls].count("plan_retry") == 0


def test_site1_planner_plan_truncated_below_min_then_retry_valid(tmp_path, monkeypatch):
    truncated = ('{"phases":[{"id":1,"goal":"set value","files":["whack26/value.py"]},'
                 '{"id":2,"goal":"next","files":["whack26/value.py"]}')
    salvaged = ta.json_obj_lenient(truncated) or {}
    assert len(salvaged.get("phases") or []) == 2  # truncated plan < 3 phases
    script = _script({"plan": _raw(truncated),
                      "plan_retry": _ok(_valid_plan())})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"] is None
    assert not out.get("plan_fallback")
    assert len(out["plan"]["phases"]) == 3
    assert [c["cat"] for c in script.calls].count("plan_retry") == 1


def test_site1_planner_plan_non_dict_json_list(tmp_path, monkeypatch):
    script = _script({"plan": _raw('["not", "a", "plan"]'),
                      "plan_retry": _raw('["still", "not", "a", "dict"]')})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"]
    assert out["plan"] == {}
    assert out.get("plan_fallback") is True
    assert out["phases"][0]["phase"] == 1


def test_site1_planner_plan_accepts_supplied_two_phase_task(tmp_path, monkeypatch):
    phases = [
        {"id": 1, "goal": "set value", "files": ["whack26/value.py"],
         "depends_on": []},
        {"id": 2, "goal": "next", "files": ["whack26/value.py"],
         "depends_on": [1]},
    ]
    plan = {"phases": phases, "invariants": ["x"]}
    script = _script({"plan": _ok(plan), "plan_retry": _ok(plan)})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(phases=phases), tmp_path, _pass_gate)
    assert out.get("plan_error") is None, out
    assert not out.get("plan_fallback")
    assert [p["id"] for p in out["plan"]["phases"]] == [1, 2]
    assert [p["phase"] for p in out["phases"]] == [1]


def test_site1_planner_plan_non_dict_phase_entries(tmp_path, monkeypatch):
    bad = _ok({"phases": ["phase one", 2, {"id": 3}]})
    script = _script({"plan": bad, "plan_retry": bad})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"]
    assert out.get("plan_fallback") is True
    assert all(isinstance(p, dict) for p in out["phases"])


def test_site1_planner_plan_template_echo_shape_rejected(tmp_path, monkeypatch):
    # >=3 phases so the rejection is specifically the template placeholder path
    echo = _ok({"phases": [
        {"id": 1, "goal": "set value", "files": ["whack26/value.py"], "depends_on": []},
        {"id": 2, "goal": "short goal", "files": ["relative/path.py"], "depends_on": []},
        {"id": 3, "goal": "last", "files": ["whack26/value.py"], "depends_on": []},
    ], "invariants": ["one line"]})
    script = _script({"plan": echo, "plan_retry": echo})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"]
    assert "placeholder path" in out["plan_error"]
    assert out.get("plan_fallback") is True
    assert out["plan"] == {}
    assert len(out["phases"]) == 1
    assert [c["cat"] for c in script.calls].count("plan_retry") == 1


def test_site1_planner_plan_transport_exception(tmp_path, monkeypatch):
    boom = RuntimeError("model server down")
    script = _script({"plan": boom, "plan_retry": boom})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["plan_error"]
    assert out.get("plan_fallback") is True
    assert len(out["phases"]) == 1


# ===========================================================================
# 2. Planner phase directives (lines ~5762-5780)
# ===========================================================================

def test_site2_directives_empty_none(tmp_path, monkeypatch):
    script = _script({"directives": _raw(None)})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    rec = out["phases"][0]
    assert rec["directives"] == []
    assert rec["gate"]["exit"] == 0


def test_site2_directives_invalid_json_prose(tmp_path, monkeypatch):
    script = _script({"directives": _raw("Apply the changes carefully.")})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["directives"] == []


def test_site2_directives_wrong_type_int(tmp_path, monkeypatch):
    script = _script({"directives": _ok({"directives": 5})})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["directives"] == []


def test_site2_directives_wrong_type_string(tmp_path, monkeypatch):
    script = _script({"directives": _ok({"directives": "set value"})})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    # a scalar string is malformed schema, never iterated into characters
    assert out["phases"][0]["directives"] == []


def test_site2_directives_wrong_type_dict(tmp_path, monkeypatch):
    script = _script({"directives": _ok({"directives": {"a": "b"}})})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["directives"] == []


def test_site2_directives_transport_exception(tmp_path, monkeypatch):
    script = _script({"directives": RuntimeError("directives failed")})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    rec = out["phases"][0]
    assert rec["directives"] == []
    plan_calls = [c for c in out["calls"] if c.get("stage") == "phase1-plan"]
    assert plan_calls and plan_calls[0].get("error")


# ===========================================================================
# 3. Executor phase survey (lines ~5739-5758)
# ===========================================================================

def test_site3_survey_empty_none(tmp_path, monkeypatch):
    script = _script({"survey": _raw(None)})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["unknowns"] == []


def test_site3_survey_prose_invalid_json(tmp_path, monkeypatch):
    script = _script({"survey": _raw("I need to know the schema.")})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["unknowns"] == []


def test_site3_survey_wrong_type_int(tmp_path, monkeypatch):
    script = _script({"survey": _ok({"unknowns": 42})})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["unknowns"] == []


def test_site3_survey_wrong_type_string(tmp_path, monkeypatch):
    script = _script({"survey": _ok({"unknowns": "what schema?"})})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["unknowns"] == []


def test_site3_survey_wrong_type_dict(tmp_path, monkeypatch):
    script = _script({"survey": _ok({"unknowns": {"q": "why"}})})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["unknowns"] == []


def test_site3_survey_transport_exception(tmp_path, monkeypatch):
    script = _script({"survey": RuntimeError("survey failed")})
    _setup(monkeypatch, tmp_path, script)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _pass_gate)
    assert out["phases"][0]["unknowns"] == []
    survey_calls = [c for c in out["calls"] if c.get("stage") == "phase1-survey"]
    assert survey_calls and survey_calls[0].get("error")


# ===========================================================================
# 4. Executor initial phase edits (lines ~5794-5840)
# ===========================================================================

def test_site4_act_empty_then_retry_valid(tmp_path, monkeypatch):
    script = _script({
        "act": _raw(None),
        "act_retry": _ok({"edits": [{"path": "whack26/value.py",
                                     "find": "VALUE = 0",
                                     "replace": "VALUE = 3"}]}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    assert out["phases"][0]["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    assert [c["cat"] for c in script.calls].count("act_retry") == 1


def test_site4_act_prose_no_edits_not_success(tmp_path, monkeypatch):
    prose = _raw("I would change VALUE to three.")
    script = _script({"act": prose, "act_retry": prose,
                      "repair": prose, "repair_retry": prose})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 0\n"
    _assert_not_verified(rec["gate"])


def test_site4_act_truncated_json_salvage_valid(tmp_path, monkeypatch):
    raw = ('{"edits":[{"path":"whack26/value.py","find":"VALUE = 0",'
           '"replace":"VALUE = 3"},{"path":"whack26/value.py",'
           '"find":"VALUE = 3","replace":"VALUE = trun')
    script = _script({"act": _raw(raw)})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    assert out["phases"][0]["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"


@pytest.mark.parametrize("bad_edits", [
    7, "not-a-list", {"path": "whack26/value.py", "find": "VALUE = 0",
                      "replace": "VALUE = 3"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site4_act_wrong_typed_edits(tmp_path, monkeypatch, bad_edits):
    bad = _ok({"edits": bad_edits})
    script = _script({"act": bad, "act_retry": bad,
                      "repair": bad, "repair_retry": bad})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["applied"] == []
    assert _value(ws) == "VALUE = 0\n"


def test_site4_act_template_echo_placeholder_path(tmp_path, monkeypatch):
    placeholder = _ok({"edits": [{"path": "relative/path.py",
                                  "find": "x = 1", "replace": "x = 2"}]})
    script = _script({"act": placeholder, "repair": placeholder,
                      "repair_retry": placeholder})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("placeholder path" in str(r.get("why")) for r in rec["rejected"])
    assert _value(ws) == "VALUE = 0\n"


def test_site4_act_locked_test_edit_rejected(tmp_path, monkeypatch):
    locked = _ok({"edits": [{"path": "tests/test_value.py",
                             "find": "assert True",
                             "replace": "assert False"}]})
    script = _script({"act": locked, "repair": locked,
                      "repair_retry": locked})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    before = (ws / "tests" / "test_value.py").read_text(encoding="utf-8")
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("immutable" in str(r.get("why")) for r in rec["rejected"])
    assert (ws / "tests" / "test_value.py").read_text(encoding="utf-8") == before


def test_site4_act_hallucinated_symbol_rejected(tmp_path, monkeypatch):
    halluc = _ok({"edits": [{"path": "whack26/value.py",
                             "symbol": "Value.missing",
                             "replace": "def missing(self):\n    return 1\n"}]})
    script = _script({"act": halluc, "repair": halluc,
                      "repair_retry": halluc})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["rejected"]
    whys = [str(r.get("why")) for r in rec["rejected"]]
    assert any(("matches 0 definitions" in w or "not found" in w)
               and "symbol" in w for w in whys)
    assert _value(ws) == "VALUE = 0\n"


def test_site4_act_syntax_error_rejected(tmp_path, monkeypatch):
    broken = _ok({"edits": [{"path": "whack26/value.py",
                             "whole_file": True,
                             "content": "def broken(:\n"}]})
    script = _script({"act": broken, "repair": broken,
                      "repair_retry": broken})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("syntax" in str(r.get("why")) for r in rec["rejected"])
    assert _value(ws) == "VALUE = 0\n"


def test_site4_act_duplicate_and_noop_edits(tmp_path, monkeypatch):
    edit = {"path": "whack26/value.py", "find": "VALUE = 0",
            "replace": "VALUE = 3"}
    noop = {"path": "whack26/value.py", "find": "VALUE = 3",
            "replace": "VALUE = 3"}
    script = _script({"act": _ok({"edits": [edit, dict(edit), noop]})})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert len(rec["applied"]) == 1
    assert any("no-op" in str(r.get("why")) for r in rec["rejected"])
    assert _value(ws) == "VALUE = 3\n"


def test_site4_act_transport_exception_no_false_success(tmp_path, monkeypatch):
    boom = RuntimeError("executor transport down")
    script = _script({"act": boom, "act_retry": boom,
                      "repair": boom, "repair_retry": boom})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 0\n"
    _assert_not_verified(rec["gate"])


# ===========================================================================
# 5. Executor rejected-edits retry (lines ~5853-5908)
# ===========================================================================

def _bad_find_edit():
    return {"path": "whack26/value.py", "find": "NO SUCH LINE",
            "replace": "VALUE = 2"}


def test_site5_retry_empty_preserves_rejection(tmp_path, monkeypatch):
    script = _script({"act": _ok({"edits": [_bad_find_edit()]}),
                      "act_reject_retry": _raw(None),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("find occurs 0x" in str(r.get("why")) for r in rec["rejected"])
    assert _value(ws) == "VALUE = 0\n"


def test_site5_retry_prose_preserves_rejection(tmp_path, monkeypatch):
    script = _script({"act": _ok({"edits": [_bad_find_edit()]}),
                      "act_reject_retry": _raw("I cannot fix that."),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("find occurs 0x" in str(r.get("why")) for r in rec["rejected"])


def test_site5_retry_valid_corrected_preserves_history(tmp_path, monkeypatch):
    script = _script({
        "act": _ok({"edits": [_bad_find_edit()]}),
        "act_reject_retry": _ok({"edits": [
            {"path": "whack26/value.py", "find": "VALUE = 0",
             "replace": "VALUE = 3"}]}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    # applying a corrected retry edit must not erase the earlier rejection record
    assert any("find occurs 0x" in str(r.get("why")) for r in rec["rejected"])


def test_site5_retry_truncated_salvage_preserves_history(tmp_path, monkeypatch):
    raw = ('{"edits":[{"path":"whack26/value.py","find":"VALUE = 0",'
           '"replace":"VALUE = 3"},{"path":"whack26/value.py",'
           '"find":"VALUE = 3","replace":"VALUE = trun')
    script = _script({"act": _ok({"edits": [_bad_find_edit()]}),
                      "act_reject_retry": _raw(raw)})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    assert any("find occurs 0x" in str(r.get("why")) for r in rec["rejected"])


@pytest.mark.parametrize("bad_edits", [
    7, "bad", {"path": "whack26/value.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site5_retry_wrong_typed_edits(tmp_path, monkeypatch, bad_edits):
    script = _script({"act": _ok({"edits": [_bad_find_edit()]}),
                      "act_reject_retry": _ok({"edits": bad_edits}),
                      "repair": _ok({"edits": []}),
                      "repair_retry": _ok({"edits": []})})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 0\n"
    assert any("find occurs 0x" in str(r.get("why")) for r in rec["rejected"])


def test_site5_retry_template_echo_rejected(tmp_path, monkeypatch):
    script = _script({
        "act": _ok({"edits": [_bad_find_edit()]}),
        "act_reject_retry": _ok({"edits": [
            {"path": "relative/path.py", "find": "x = 1", "replace": "x = 2"}]}),
        "repair": _ok({"edits": []}), "repair_retry": _ok({"edits": []}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    whys = [str(r.get("why")) for r in rec["rejected"]]
    assert any("find occurs 0x" in w for w in whys)
    assert any("placeholder path" in w for w in whys)


def test_site5_retry_locked_test_rejected(tmp_path, monkeypatch):
    script = _script({
        "act": _ok({"edits": [_bad_find_edit()]}),
        "act_reject_retry": _ok({"edits": [
            {"path": "tests/test_value.py", "find": "assert True",
             "replace": "assert False"}]}),
        "repair": _ok({"edits": []}), "repair_retry": _ok({"edits": []}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    before = (ws / "tests" / "test_value.py").read_text(encoding="utf-8")
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("immutable" in str(r.get("why")) for r in rec["rejected"])
    assert (ws / "tests" / "test_value.py").read_text(encoding="utf-8") == before


def test_site5_retry_transport_exception(tmp_path, monkeypatch):
    script = _script({
        "act": _ok({"edits": [_bad_find_edit()]}),
        "act_reject_retry": RuntimeError("retry transport failed"),
        "repair": _ok({"edits": []}), "repair_retry": _ok({"edits": []}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("find occurs 0x" in str(r.get("why")) for r in rec["rejected"])
    assert _value(ws) == "VALUE = 0\n"


# ===========================================================================
# 6. Executor remaining-files continuation (lines ~5917-5983)
# ===========================================================================

def _site6_ws_task(tmp_path: Path, missing_other: bool = False):
    ws = _ws(tmp_path)
    (ws / "whack26" / "third.py").write_text("THIRD = 0\n", encoding="utf-8")
    if not missing_other:
        (ws / "whack26" / "other.py").write_text("OTHER = 0\n", encoding="utf-8")
    phases = [
        {"id": 1, "goal": "set value",
         "files": ["whack26/value.py", "whack26/other.py", "whack26/third.py"],
         "depends_on": []},
        {"id": 2, "goal": "next", "files": ["whack26/value.py"],
         "depends_on": [1]},
        {"id": 3, "goal": "last", "files": ["whack26/value.py"],
         "depends_on": [2]},
    ]
    task = _task(phases=phases,
                 required=["whack26/value.py", "whack26/other.py",
                           "whack26/third.py"])
    return ws, task


def _site6_script(continue_handler, **overrides):
    handlers = {"plan": _ok({"phases": [
        {"id": 1, "goal": "set value",
         "files": ["whack26/value.py", "whack26/other.py", "whack26/third.py"],
         "depends_on": []},
        {"id": 2, "goal": "next", "files": ["whack26/value.py"], "depends_on": [1]},
        {"id": 3, "goal": "last", "files": ["whack26/value.py"], "depends_on": [2]},
    ]}), "plan_retry": _ok(_valid_plan()), "continue": continue_handler}
    handlers.update(overrides)
    return _script(handlers)


def test_site6_continue_empty_none(tmp_path, monkeypatch):
    script = _site6_script(_raw(None))
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    out = _run(ws, task, tmp_path, _pass_gate)
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8") == "OTHER = 0\n"
    assert any(c["cat"] == "continue" for c in script.calls)
    assert _norm_paths(out["phases"][0]["applied"]) == ["whack26/value.py"]


def test_site6_continue_prose_invalid_json(tmp_path, monkeypatch):
    script = _site6_script(_raw("I edited the remaining files."))
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    _run(ws, task, tmp_path, _pass_gate)
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8") == "OTHER = 0\n"
    assert (ws / "whack26" / "third.py").read_text(encoding="utf-8") == "THIRD = 0\n"


def test_site6_continue_truncated_salvage_applies(tmp_path, monkeypatch):
    raw = ('{"edits":[{"path":"whack26/other.py","find":"OTHER = 0",'
           '"replace":"OTHER = 1"},{"path":"whack26/third.py",'
           '"find":"THIRD = 0","replace":"THIRD = trun')
    script = _site6_script(_raw(raw))
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    _run(ws, task, tmp_path, _pass_gate)
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8") == "OTHER = 1\n"
    assert (ws / "whack26" / "third.py").read_text(encoding="utf-8") == "THIRD = 0\n"


@pytest.mark.parametrize("bad_edits", [
    9, "bad", {"path": "whack26/other.py", "find": "OTHER = 0",
               "replace": "OTHER = 1"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site6_continue_wrong_typed_edits(tmp_path, monkeypatch, bad_edits):
    script = _site6_script(_ok({"edits": bad_edits}))
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    out = _run(ws, task, tmp_path, _pass_gate)
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8") == "OTHER = 0\n"
    assert _norm_paths(out["phases"][0]["applied"]) == ["whack26/value.py"]


def test_site6_continue_template_echo_rejected(tmp_path, monkeypatch):
    bad = _ok({"edits": [{"path": "relative/path.py",
                          "find": "x = 1", "replace": "x = 2"}]})
    script = _site6_script(bad)
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    out = _run(ws, task, tmp_path, _pass_gate)
    assert any("placeholder path" in str(r.get("why"))
               for r in out["phases"][0]["rejected"])
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8") == "OTHER = 0\n"


def test_site6_continue_locked_test_rejected(tmp_path, monkeypatch):
    bad = _ok({"edits": [{"path": "tests/test_value.py",
                          "find": "assert True", "replace": "assert False"}]})
    script = _site6_script(bad)
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    before = (ws / "tests" / "test_value.py").read_text(encoding="utf-8")
    out = _run(ws, task, tmp_path, _pass_gate)
    assert any("immutable" in str(r.get("why"))
               for r in out["phases"][0]["rejected"])
    assert (ws / "tests" / "test_value.py").read_text(encoding="utf-8") == before


def test_site6_continue_syntax_error_rejected(tmp_path, monkeypatch):
    bad = _ok({"edits": [{"path": "whack26/other.py",
                          "whole_file": True, "content": "def broken(:\n"}]})
    script = _site6_script(bad)
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    out = _run(ws, task, tmp_path, _pass_gate)
    assert any("syntax" in str(r.get("why"))
               for r in out["phases"][0]["rejected"])
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8") == "OTHER = 0\n"


def test_site6_continue_transport_exception(tmp_path, monkeypatch):
    script = _site6_script(RuntimeError("continue failed"))
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path)
    out = _run(ws, task, tmp_path, _pass_gate)
    assert (ws / "whack26" / "other.py").read_text(encoding="utf-8") == "OTHER = 0\n"
    assert _norm_paths(out["phases"][0]["applied"]) == ["whack26/value.py"]


def test_site6_continue_missing_declared_file_not_success(tmp_path, monkeypatch):
    script = _site6_script(_raw(""), repair=_raw(""), repair_retry=_raw(""))
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws, task = _site6_ws_task(tmp_path, missing_other=True)
    out = _run(ws, task, tmp_path, _pass_gate)
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["gate"]["exit"] != 0
    assert not (ws / "whack26" / "other.py").exists()
    _assert_not_verified(rec["gate"])


# ===========================================================================
# 7. Executor self-review (lines ~6069-6133, parse_self_review ~4790-4809)
# ===========================================================================

@pytest.mark.parametrize("raw", ["[1, 2, 3]", '"just a string"', "42"],
                         ids=["json_list", "json_string", "json_int"])
def test_site7_parse_self_review_non_dict_json(raw):
    p = ta.parse_self_review(raw)
    assert p["parsed"] is False and p["caught"] is False
    assert p["edits"] == []


def test_site7_parse_self_review_empty_and_prose():
    for raw in ("", "   ", "not json at all"):
        p = ta.parse_self_review(raw)
        assert p["parsed"] is False and p["caught"] is False


def test_site7_parse_self_review_non_dict_edit_entries():
    p = ta.parse_self_review(
        '{"ok": false, "edits": [123, "bad", {"path": "whack26/value.py", '
        '"find": "VALUE = 0", "replace": "VALUE = 1"}]}')
    assert p["parsed"] is True and p["ok"] is False
    assert len(p["edits"]) == 1 and isinstance(p["edits"][0], dict)
    assert p["edits_error"] == "ignored 2 non-object edit entries"


@pytest.mark.parametrize("bad_edits", [
    5, "bad", {"path": "whack26/value.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site7_parse_self_review_malformed_edits_container(bad_edits):
    p = ta.parse_self_review(json.dumps({"ok": False, "edits": bad_edits}))
    assert p["parsed"] is True and p["ok"] is False
    assert p["edits"] == []
    assert p["edits_error"] == "edits must be a list of edit objects"


def test_site7_self_review_ok_false_no_edits_not_success(tmp_path, monkeypatch):
    script = _script({"self_review": _ok({"ok": False, "edits": []}),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script,
           {"HARNESS_SELF_REVIEW": "1", "HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    sr = rec["self_review"]
    assert sr["ok"] is False and sr["parsed"] is True and sr["caught"] is True
    assert sr["applied"] == [] and sr["rejected"] == []
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    _assert_not_verified(rec["gate"])


def test_site7_self_review_unparsable_prose(tmp_path, monkeypatch):
    script = _script({"self_review": _raw("I think the code is fine."),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script,
           {"HARNESS_SELF_REVIEW": "1", "HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    sr = rec["self_review"]
    assert sr["parsed"] is False and sr["caught"] is False
    assert rec["unresolved"] is True


@pytest.mark.parametrize("bad_edits", [
    5, "bad", {"path": "whack26/value.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site7_self_review_malformed_edits_schema(tmp_path, monkeypatch, bad_edits):
    script = _script({"self_review": _ok({"ok": False, "edits": bad_edits}),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script,
           {"HARNESS_SELF_REVIEW": "1", "HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    sr = rec["self_review"]
    assert sr["parsed"] is True and sr["ok"] is False
    # malformed edits schema is ignored observably, not applied as an edit
    assert sr["edits_error"] == "edits must be a list of edit objects"
    assert sr["applied"] == [] and sr["rejected"] == []
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"


def test_site7_self_review_locked_test_edit_rejected(tmp_path, monkeypatch):
    sr_edit = {"ok": False, "edits": [
        {"path": "tests/test_value.py", "find": "assert True",
         "replace": "assert False"}]}
    script = _script({"self_review": _ok(sr_edit),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script,
           {"HARNESS_SELF_REVIEW": "1", "HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    before = (ws / "tests" / "test_value.py").read_text(encoding="utf-8")
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    sr = rec["self_review"]
    assert sr["applied"] == [] and sr["rejected"]
    assert any("immutable" in str(r.get("why")) for r in sr["rejected"])
    assert (ws / "tests" / "test_value.py").read_text(encoding="utf-8") == before
    assert rec["unresolved"] is True


def test_site7_self_review_syntax_error_edit_rejected(tmp_path, monkeypatch):
    sr_edit = {"ok": False, "edits": [
        {"path": "whack26/value.py", "find": "VALUE = 1",
         "replace": "VALUE = ("}]}
    script = _script({"self_review": _ok(sr_edit),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script,
           {"HARNESS_SELF_REVIEW": "1", "HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    sr = rec["self_review"]
    assert sr["applied"] == [] and sr["rejected"]
    assert any("syntax" in str(r.get("why")) for r in sr["rejected"])
    assert _value(ws) == "VALUE = 1\n"
    assert rec["unresolved"] is True


def test_site7_self_review_noop_edit_rejected(tmp_path, monkeypatch):
    sr_edit = {"ok": False, "edits": [
        {"path": "whack26/value.py", "find": "VALUE = 1",
         "replace": "VALUE = 1"}]}
    script = _script({"self_review": _ok(sr_edit),
                      "repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script,
           {"HARNESS_SELF_REVIEW": "1", "HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    sr = rec["self_review"]
    assert sr["applied"] == [] and sr["rejected"]
    assert any("no-op" in str(r.get("why")) for r in sr["rejected"])
    assert rec["unresolved"] is True


def test_site7_self_review_transport_exception(tmp_path, monkeypatch):
    script = _script({"repair": _raw(""), "repair_retry": _raw("")})
    _setup(monkeypatch, tmp_path, script,
           {"HARNESS_SELF_REVIEW": "1", "HARNESS_PARALLEL_REPAIR": "0"})
    orig = ta.chat_with_reads

    def flaky(ws, port, system, msg, n_predict, **kw):
        if "SELF-REVIEW:" in msg:
            raise RuntimeError("self-review transport failed")
        return orig(ws, port, system, msg, n_predict, **kw)

    monkeypatch.setattr(ta, "chat_with_reads", flaky)
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    sr = rec["self_review"]
    assert sr["enabled"] is True and sr["caught"] is False
    assert "error" in sr and "self-review transport failed" in sr["error"]
    assert rec["unresolved"] is True


# ===========================================================================
# 8. Executor agent-test generation (write_agent_tests lines ~3082-3172)
# ===========================================================================

def _write_agent_env(tmp_path: Path, monkeypatch, reply, current_rc=0,
                     baseline_rc=1):
    ws = _ws(tmp_path)
    base_snap = tmp_path / "base"
    (base_snap / "tests").mkdir(parents=True)
    ta._events.configure(tmp_path / "events.jsonl", tmp_path / "questions.json")
    ta._agent_log.configure(tmp_path / "agent_log")
    monkeypatch.setattr(ta, "PY_GATE", Path(sys.executable))
    monkeypatch.setattr(ta, "chat_with_reads", lambda *a, **k: reply)
    rc = {"current": current_rc, "baseline": baseline_rc}

    def fake_pytest(w, rel, timeout=120):
        return rc["baseline"] if Path(w) == base_snap else rc["current"]

    monkeypatch.setattr(ta, "_pytest_file", fake_pytest)
    return ws, base_snap


def test_site8_write_agent_tests_empty_content(tmp_path, monkeypatch):
    ws, _ = _write_agent_env(tmp_path, monkeypatch, _raw(None))
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False and res["passed_now"] is None
    assert "no test edit produced" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_prose_invalid_json(tmp_path, monkeypatch):
    ws, _ = _write_agent_env(tmp_path, monkeypatch, _raw("Here are tests."))
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False
    assert "no test edit produced" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_truncated_salvage(tmp_path, monkeypatch):
    content = ('def test_value():\n    assert 1 + 1 == 2\n')
    raw = ('{"edits":[{"path":"tests/test_agent_phase1.py","find":"",'
           '"replace":' + json.dumps(content) + '},{"path":"tests/test_agent_phase1.py",'
           '"find":"x","replace":"trun')
    ws, base_snap = _write_agent_env(tmp_path, monkeypatch, _raw(raw))
    res = ta.write_agent_tests(ws, base_snap, "", {"id": 1}, "- none", port=9)
    assert res["written"] is True and res["passed_now"] is True
    assert res["failed_on_baseline"] is True and res["vacuous"] is False
    assert (ws / res["file"]).read_text(encoding="utf-8") == content


@pytest.mark.parametrize("bad_edits", [
    3, "bad", {"path": "tests/test_agent_phase1.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site8_write_agent_tests_wrong_typed_edits(tmp_path, monkeypatch, bad_edits):
    ws, _ = _write_agent_env(tmp_path, monkeypatch, _ok({"edits": bad_edits}))
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False
    assert "no test edit produced" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_wrong_path_filtered(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_visible.py", "find": "",
                            "replace": "def test_x():\n    assert 1 == 1\n"}]})
    ws, _ = _write_agent_env(tmp_path, monkeypatch, reply)
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False
    assert "no test edit produced" in res["note"]
    assert not (ws / "tests" / "test_visible.py").exists()


def test_site8_write_agent_tests_template_placeholder_rejected(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py", "find": "",
                            "replace": "..."}]})
    ws, _ = _write_agent_env(tmp_path, monkeypatch, reply)
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False
    assert "placeholder" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_syntax_error_rejected(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py", "find": "",
                            "replace": "def broken(:\n"}]})
    ws, _ = _write_agent_env(tmp_path, monkeypatch, reply)
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False
    assert "syntax" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_failing_tests_removed(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py", "find": "",
                            "replace": "def test_x():\n    assert 1 == 2\n"}]})
    ws, _ = _write_agent_env(tmp_path, monkeypatch, reply, current_rc=1)
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is True and res["passed_now"] is False
    assert res.get("discarded") is True
    assert "do not pass" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_tautology_removed(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py", "find": "",
                            "replace": "def test_x():\n    assert True\n"}]})
    ws, _ = _write_agent_env(tmp_path, monkeypatch, reply, current_rc=0,
                             baseline_rc=1)
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is True and res.get("tautology")
    assert res.get("discarded") is True
    assert "tautological" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_vacuous_removed(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py", "find": "",
                            "replace": "def test_x():\n    x = 1 + 1\n    assert x == 2\n"}]})
    ws, base_snap = _write_agent_env(tmp_path, monkeypatch, reply,
                                     current_rc=0, baseline_rc=0)
    res = ta.write_agent_tests(ws, base_snap, "", {"id": 1}, "- none", port=9)
    assert res["passed_now"] is True and res["failed_on_baseline"] is False
    assert res["vacuous"] is True
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_transport_exception(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    ta._events.configure(tmp_path / "events.jsonl", tmp_path / "questions.json")
    ta._agent_log.configure(tmp_path / "agent_log")
    monkeypatch.setattr(ta, "chat_with_reads",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("agent test model down")))
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False
    assert "model error" in res["note"]
    assert not (ws / res["file"]).exists()


def test_site8_write_agent_tests_non_dict_reply(tmp_path, monkeypatch):
    ws, _ = _write_agent_env(tmp_path, monkeypatch, None)
    res = ta.write_agent_tests(ws, None, "", {"id": 1}, "- none", port=9)
    assert res["written"] is False
    assert "model error" in res["note"]
    assert not (ws / res["file"]).exists()


# ===========================================================================
# 9. Executor mutation-strengthening tests (lines ~6540-6576)
# ===========================================================================

def _mutation_run(tmp_path, monkeypatch, strengthen_handler, *,
                  current_rc_sequence=(0, 0), mutation_results=None):
    ws = _ws(tmp_path)
    target = ws / "tests" / "test_agent_phase1.py"
    original = "def test_agent():\n    x = 1 + 1\n    assert x == 2\n"
    target.write_text(original, encoding="utf-8")
    script = _script({"strengthen": strengthen_handler})
    _setup(monkeypatch, tmp_path, script, {
        "HARNESS_MUTATION": "1",
        "HARNESS_MUTMUT": "0",
        "HARNESS_MUTATION_STRICT": "1",
        "HARNESS_PARALLEL_REPAIR": "0",
    })
    rc_calls = {"n": 0}

    def fake_pytest(w, rel, timeout=120):
        idx = min(rc_calls["n"], len(current_rc_sequence) - 1)
        rc_calls["n"] += 1
        return current_rc_sequence[idx]

    monkeypatch.setattr(ta, "_pytest_file", fake_pytest)
    results = list(mutation_results or [
        {"total": 2, "killed": 1, "survived": ["mutant"],
         "uncovered": ["line"]},
        {"total": 2, "killed": 2, "survived": [], "uncovered": []},
    ])
    mut_calls = []

    def fake_mutation(ws_arg, base_snap, applied, targets, py, **kw):
        mut_calls.append({"ws": str(ws_arg), "applied": list(applied),
                          "targets": list(targets)})
        idx = min(len(mut_calls) - 1, len(results) - 1)
        return dict(results[idx])

    monkeypatch.setattr(mutation_mod, "mutation_check", fake_mutation)
    out = _run(ws, _task(), tmp_path, _gate_expect(1))
    return out, ws, target, original, mut_calls, script


def test_site9_strengthen_empty_content(tmp_path, monkeypatch):
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, _raw(None))
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 0 and rec["rejected"] == 0
    assert rec["tests_pass"] is False
    assert target.read_text(encoding="utf-8") == original
    assert len(mut_calls) == 1


def test_site9_strengthen_prose_invalid_json(tmp_path, monkeypatch):
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, _raw("Tests look good to me."))
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 0 and rec["tests_pass"] is False
    assert target.read_text(encoding="utf-8") == original
    assert len(mut_calls) == 1


@pytest.mark.parametrize("bad_edits", [
    4, "bad", {"path": "tests/test_agent_phase1.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site9_strengthen_wrong_typed_edits(tmp_path, monkeypatch, bad_edits):
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, _ok({"edits": bad_edits}))
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 0 and rec["tests_pass"] is False
    assert target.read_text(encoding="utf-8") == original
    assert len(mut_calls) == 1


def test_site9_strengthen_template_placeholder_rejected(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py",
                            "find": "assert x == 2", "replace": "..."}]})
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, reply)
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 0 and rec["rejected"] == 1
    assert rec["tests_pass"] is False
    assert target.read_text(encoding="utf-8") == original


def test_site9_strengthen_wrong_target_not_applied(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "whack26/value.py",
                            "find": "VALUE = 1", "replace": "VALUE = 99"}]})
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, reply)
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 0 and rec["rejected"] == 1
    assert rec["wrong_target"] == 1
    assert _value(ws) == "VALUE = 1\n"
    assert target.read_text(encoding="utf-8") == original


def test_site9_strengthen_failing_tests_rolled_back(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py",
                            "find": "assert x == 2",
                            "replace": "assert x == 999"}]})
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, reply, current_rc_sequence=(0, 1))
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 1 and rec["tests_pass"] is False
    assert rec["rolled_back"] is True
    assert target.read_text(encoding="utf-8") == original
    assert len(mut_calls) == 1


def test_site9_strengthen_rechecks_mutation_after_pass(tmp_path, monkeypatch):
    reply = _ok({"edits": [{"path": "tests/test_agent_phase1.py",
                            "find": "assert x == 2",
                            "replace": "assert x == 2\n    assert 2 + 2 == 4"}]})
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, reply, current_rc_sequence=(0, 0))
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 1 and rec["tests_pass"] is True
    assert rec["rolled_back"] is False
    assert len(mut_calls) == 2
    assert rec["recheck"] == {"total": 2, "killed": 2,
                              "survived": [], "uncovered": []}
    assert "assert 2 + 2 == 4" in target.read_text(encoding="utf-8")


def test_site9_strengthen_transport_exception(tmp_path, monkeypatch):
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, RuntimeError("strengthen transport failed"))
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 0 and rec["tests_pass"] is False
    assert rec.get("error") and "strengthen transport failed" in rec["error"]
    assert target.read_text(encoding="utf-8") == original


def test_site9_strengthen_non_dict_edit_entries(tmp_path, monkeypatch):
    out, ws, target, original, mut_calls, _ = _mutation_run(
        tmp_path, monkeypatch, _ok({"edits": [123, "bad"]}))
    rec = out["mutation_strengthened"][0]
    assert rec["applied"] == 0 and rec["wrong_target"] == 2
    assert rec["rejected"] == 2
    assert target.read_text(encoding="utf-8") == original


# ===========================================================================
# 10. Phase repair attempts incl. parallel candidates + primary
# ===========================================================================

def test_site10_parallel_candidates_malformed_json(tmp_path, monkeypatch):
    prose = _raw("I cannot produce JSON.")
    script = _script({"repair": prose, "repair_alt": prose,
                      "repair_retry": prose})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "1"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 1\n"
    records = rec["repair_attempt_records"]
    assert len(records) == 1
    cands = records[0]["parallel_candidates"]
    assert len(cands) == 2
    assert all(c["applied"] == 0 for c in cands)
    _assert_not_verified(rec["gate"])


@pytest.mark.parametrize("bad_reply", [
    _raw('["not", "an", "edits", "object"]'),
    _ok({"edits": 5}),
    _ok({"edits": "bad"}),
    _ok({"edits": {"path": "whack26/value.py"}}),
], ids=["json_list", "edits_int", "edits_string", "edits_dict"])
def test_site10_parallel_candidate_wrong_schema(tmp_path, monkeypatch, bad_reply):
    script = _script({"repair": bad_reply, "repair_alt": bad_reply,
                      "repair_retry": bad_reply})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "1"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    cands = rec["repair_attempt_records"][0]["parallel_candidates"]
    assert len(cands) == 2
    assert all(c["applied"] == 0 for c in cands)
    assert _value(ws) == "VALUE = 1\n"


def test_site10_parallel_transport_error_falls_back_to_primary(tmp_path, monkeypatch):
    repair_calls = {"n": 0}

    def repair_handler(prompt, n_predict, calls):
        repair_calls["n"] += 1
        if repair_calls["n"] == 1:
            raise RuntimeError("parallel candidate transport failed")
        return _ok({"edits": [{"path": "whack26/value.py",
                               "find": "VALUE = 1", "replace": "VALUE = 3"}]})

    script = _script({"repair": repair_handler,
                      "repair_alt": RuntimeError("alt transport failed")})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "1"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    assert repair_calls["n"] == 2  # parallel normal + primary fallback
    attempt = rec["repair_attempt_records"][0]
    assert attempt["chosen_candidate"] == "single"
    assert len(attempt["parallel_candidates"]) == 2
    assert all(c.get("error") and c["score"] is None
               for c in attempt["parallel_candidates"])


def test_site10_parallel_template_echo_not_chosen(tmp_path, monkeypatch):
    placeholder = _ok({"edits": [{"path": "relative/path.py",
                                  "find": "x = 1", "replace": "x = 2"}]})
    valid = _ok({"edits": [{"path": "whack26/value.py",
                            "find": "VALUE = 1", "replace": "VALUE = 3"}]})
    script = _script({"repair": placeholder, "repair_alt": valid})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "1"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    attempt = rec["repair_attempt_records"][0]
    assert attempt["chosen_candidate"] == "alt"
    cands = {c["candidate"]: c for c in attempt["parallel_candidates"]}
    assert cands["normal"]["applied"] == 0 and cands["normal"]["rejected"] >= 1
    assert cands["alt"]["applied"] == 1


def test_site10_primary_malformed_json_parallel_off(tmp_path, monkeypatch):
    prose = _raw("not json")
    script = _script({"repair": prose, "repair_retry": prose})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 1\n"
    assert rec["repair_attempt_records"][0]["applied"] == []


@pytest.mark.parametrize("bad_edits", [
    6, "bad", {"path": "whack26/value.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site10_primary_wrong_typed_edits_parallel_off(tmp_path, monkeypatch, bad_edits):
    bad = _ok({"edits": bad_edits})
    script = _script({"repair": bad, "repair_retry": bad})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    assert rec["repair_attempt_records"][0]["applied"] == []


def test_site10_primary_transport_exception_parallel_off(tmp_path, monkeypatch):
    boom = RuntimeError("primary repair transport failed")
    script = _script({"repair": boom, "repair_retry": boom})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    attempt = rec["repair_attempt_records"][0]
    assert "primary_error" in attempt and "primary repair transport failed" in attempt["primary_error"]
    assert "retry_error" in attempt


# ===========================================================================
# 11. Phase repair retry after rejected/no-edit (lines ~7040-7096)
# ===========================================================================

def test_site11_repair_no_edits_then_retry_valid(tmp_path, monkeypatch):
    script = _script({
        "repair": _ok({"edits": []}),
        "repair_retry": _ok({"edits": [{"path": "whack26/value.py",
                                        "find": "VALUE = 1",
                                        "replace": "VALUE = 3"}]}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    assert rec["repair_attempts"] == 1
    assert any("no usable edits" in r for r in rec["repair_rejections"])


def test_site11_repair_no_edits_then_retry_empty(tmp_path, monkeypatch):
    script = _script({"repair": _ok({"edits": []}),
                      "repair_retry": _raw(None)})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    assert any("no usable edits" in r for r in rec["repair_rejections"])


def test_site11_repair_rejected_then_retry_prose(tmp_path, monkeypatch):
    script = _script({"repair": _ok({"edits": [_bad_find_edit()]}),
                      "repair_retry": _raw("still not json")})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    assert any("find occurs 0x" in r for r in rec["repair_rejections"])


def test_site11_repair_rejected_then_retry_valid_preserves_history(tmp_path, monkeypatch):
    script = _script({
        "repair": _ok({"edits": [_bad_find_edit()]}),
        "repair_retry": _ok({"edits": [{"path": "whack26/value.py",
                                        "find": "VALUE = 1",
                                        "replace": "VALUE = 3"}]}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    assert any("find occurs 0x" in r for r in rec["repair_rejections"])
    cats = rec["repair_rejection_cats"]
    assert "find0" in cats


def test_site11_repair_rejected_then_retry_truncated_salvage(tmp_path, monkeypatch):
    raw = ('{"edits":[{"path":"whack26/value.py","find":"VALUE = 1",'
           '"replace":"VALUE = 3"},{"path":"whack26/value.py",'
           '"find":"VALUE = 3","replace":"VALUE = trun')
    script = _script({"repair": _ok({"edits": [_bad_find_edit()]}),
                      "repair_retry": _raw(raw)})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"
    assert any("find occurs 0x" in r for r in rec["repair_rejections"])


@pytest.mark.parametrize("bad_edits", [
    8, "bad", {"path": "whack26/value.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site11_repair_retry_wrong_typed_edits(tmp_path, monkeypatch, bad_edits):
    script = _script({"repair": _ok({"edits": [_bad_find_edit()]}),
                      "repair_retry": _ok({"edits": bad_edits})})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    assert any("find occurs 0x" in r for r in rec["repair_rejections"])


def test_site11_repair_retry_template_echo_rejected(tmp_path, monkeypatch):
    script = _script({
        "repair": _ok({"edits": [_bad_find_edit()]}),
        "repair_retry": _ok({"edits": [{"path": "relative/path.py",
                                        "find": "x = 1", "replace": "x = 2"}]}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    assert any("find occurs 0x" in r for r in rec["repair_rejections"])
    assert any("placeholder path" in r for r in rec["repair_rejections"])


def test_site11_repair_retry_locked_test_rejected(tmp_path, monkeypatch):
    script = _script({
        "repair": _ok({"edits": [_bad_find_edit()]}),
        "repair_retry": _ok({"edits": [{"path": "tests/test_value.py",
                                        "find": "assert True",
                                        "replace": "assert False"}]}),
    })
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    before = (ws / "tests" / "test_value.py").read_text(encoding="utf-8")
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert any("immutable" in r for r in rec["repair_rejections"])
    assert (ws / "tests" / "test_value.py").read_text(encoding="utf-8") == before


def test_site11_repair_retry_transport_exception(tmp_path, monkeypatch):
    script = _script({"repair": _ok({"edits": [_bad_find_edit()]}),
                      "repair_retry": RuntimeError("repair retry transport failed")})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert _value(ws) == "VALUE = 1\n"
    attempt = rec["repair_attempt_records"][0]
    assert "retry_error" in attempt and "repair retry transport failed" in attempt["retry_error"]
    assert any("find occurs 0x" in r for r in rec["repair_rejections"])


# ===========================================================================
# 12. Final repair repair_once + retry (lines ~7751-7865)
# ===========================================================================

def _repair_once_run(tmp_path, monkeypatch, replies, *, gate=None):
    ws = _ws(tmp_path)
    task = {"spec": ["Set VALUE to 3"],
            "required_files": ["whack26/value.py"]}
    rt = ta.SharedRuntime(npar=2, log=tmp_path / "unused")
    ta._events.configure(tmp_path / "events.jsonl", tmp_path / "questions.json")
    ta._agent_log.configure(tmp_path / "agent_log")
    calls = []
    seq = list(replies)

    def fake_chat(ws_arg, port, system, msg, n_predict, **kw):
        calls.append({"msg": msg, "n_predict": n_predict})
        idx = min(len(calls) - 1, len(seq) - 1)
        item = seq[idx]
        if callable(item):
            item = item(ws_arg, msg, len(calls))
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(ta, "chat_with_reads", fake_chat)
    out = ta.repair_once(ws, task, tmp_path / "run", "HINT",
                         gate=gate or _gate_expect(3), runtime=rt)
    return out, ws, rt, calls


def test_site12_repair_once_both_empty_not_success(tmp_path, monkeypatch):
    out, ws, rt, calls = _repair_once_run(
        tmp_path, monkeypatch, [_raw(""), _raw(None)])
    assert len(out["calls"]) == 2
    assert out["applied"] == [] and out["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 0\n"
    assert sorted(rt.pool.available) == [0, 1]
    _assert_not_verified(out["gate"])


def test_site12_repair_once_both_prose_invalid(tmp_path, monkeypatch):
    out, ws, rt, calls = _repair_once_run(
        tmp_path, monkeypatch, [_raw("I fixed it."), _raw("Done.")])
    assert len(out["calls"]) == 2
    assert out["applied"] == [] and out["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 0\n"
    _assert_not_verified(out["gate"])


def test_site12_repair_once_truncated_salvage_applies(tmp_path, monkeypatch):
    raw = ('{"edits":[{"path":"whack26/value.py","find":"VALUE = 0",'
           '"replace":"VALUE = 3"},{"path":"whack26/value.py",'
           '"find":"VALUE = 3","replace":"VALUE = trun')
    out, ws, rt, calls = _repair_once_run(tmp_path, monkeypatch, [_raw(raw)])
    assert len(out["calls"]) == 1
    assert _norm_paths(out["applied"]) == ["whack26/value.py"]
    assert out["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"


@pytest.mark.parametrize("bad_edits", [
    2, "bad", {"path": "whack26/value.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site12_repair_once_wrong_typed_edits_then_retry_valid(tmp_path, monkeypatch, bad_edits):
    replies = [_ok({"edits": bad_edits}),
               _ok({"edits": [{"path": "whack26/value.py",
                               "find": "VALUE = 0",
                               "replace": "VALUE = 3"}]})]
    out, ws, rt, calls = _repair_once_run(tmp_path, monkeypatch, replies)
    assert len(out["calls"]) == 2
    assert _norm_paths(out["applied"]) == ["whack26/value.py"]
    assert out["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"


@pytest.mark.parametrize("bad_edits", [
    2, "bad", {"path": "whack26/value.py"},
], ids=["edits_int", "edits_string", "edits_dict"])
def test_site12_repair_once_retry_wrong_typed_edits(tmp_path, monkeypatch, bad_edits):
    replies = [_raw(""), _ok({"edits": bad_edits})]
    out, ws, rt, calls = _repair_once_run(tmp_path, monkeypatch, replies)
    assert len(out["calls"]) == 2
    assert out["applied"] == [] and out["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 0\n"
    _assert_not_verified(out["gate"])


def test_site12_repair_once_placeholder_not_applied(tmp_path, monkeypatch):
    placeholder = _ok({"edits": [{"path": "relative/path.py",
                                  "find": "x = 1", "replace": "x = 2"}]})
    out, ws, rt, calls = _repair_once_run(
        tmp_path, monkeypatch, [placeholder, _raw("")])
    assert len(out["calls"]) == 2
    assert out["applied"] == []
    assert any("placeholder path" in str(r.get("why"))
               for r in out["rejected"])
    assert out["gate"]["exit"] != 0
    assert not (ws / "relative" / "path.py").exists()


def test_site12_repair_once_transport_exception_both(tmp_path, monkeypatch):
    out, ws, rt, calls = _repair_once_run(
        tmp_path, monkeypatch, [RuntimeError("model down"),
                                RuntimeError("still down")])
    assert len(out["calls"]) == 2
    assert out["applied"] == [] and out["gate"]["exit"] != 0
    assert "still down" in out.get("error", "")
    assert out["calls"][0].get("error") and out["calls"][1].get("error")
    assert sorted(rt.pool.available) == [0, 1]
    _assert_not_verified(out["gate"])


def test_site12_repair_once_transport_exception_then_retry_valid(tmp_path, monkeypatch):
    valid = _ok({"edits": [{"path": "whack26/value.py",
                            "find": "VALUE = 0", "replace": "VALUE = 3"}]})
    out, ws, rt, calls = _repair_once_run(
        tmp_path, monkeypatch, [RuntimeError("model down"), valid])
    assert len(out["calls"]) == 2
    assert out["calls"][0].get("error")
    assert not out["calls"][1].get("error")
    # the successful retry must not leave the first transport error at top level
    assert not out.get("error")
    assert _norm_paths(out["applied"]) == ["whack26/value.py"]
    assert out["gate"]["exit"] == 0
    assert _value(ws) == "VALUE = 3\n"


def test_site12_repair_once_no_improvement_gate_fails(tmp_path, monkeypatch):
    first = _ok({"edits": [{"path": "whack26/value.py",
                            "find": "VALUE = 0", "replace": "VALUE = 1"}]})
    second = _ok({"edits": [{"path": "whack26/value.py",
                             "find": "VALUE = 1", "replace": "VALUE = 3"}]})
    out, ws, rt, calls = _repair_once_run(tmp_path, monkeypatch, [first, second])
    assert len(out["calls"]) == 1  # applied something, so no retry turn
    assert _norm_paths(out["applied"]) == ["whack26/value.py"]
    assert out["gate"]["exit"] != 0
    assert _value(ws) == "VALUE = 1\n"
    _assert_not_verified(out["gate"])


def test_site12_repair_once_retry_locked_test_and_syntax_rejected(tmp_path, monkeypatch):
    locked = _ok({"edits": [{"path": "tests/test_value.py",
                             "find": "assert True",
                             "replace": "assert False"}]})
    out, ws, rt, calls = _repair_once_run(
        tmp_path, monkeypatch, [_raw(""), locked])
    before = (ws / "tests" / "test_value.py").read_text(encoding="utf-8")
    assert len(out["calls"]) == 2
    assert out["applied"] == []
    assert any("immutable" in str(r.get("why")) for r in out["rejected"])
    assert (ws / "tests" / "test_value.py").read_text(encoding="utf-8") == before
    assert out["gate"]["exit"] != 0


def test_site12_repair_once_non_dict_reply_no_crash(tmp_path, monkeypatch):
    out, ws, rt, calls = _repair_once_run(
        tmp_path, monkeypatch, [None, None])
    assert len(out["calls"]) == 2
    assert out["applied"] == [] and out["gate"]["exit"] != 0
    assert out["calls"][0].get("error")
    _assert_not_verified(out["gate"])


# ===========================================================================
# 13. chat_with_reads tool loop / transport malformed responses
# ===========================================================================

class _FakeResp:
    def __init__(self, data: bytes):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._data


def test_site13_post_malformed_json_body(tmp_path, monkeypatch):
    _direct_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(ta.urllib.request, "urlopen",
                        lambda req, timeout=60: _FakeResp(b"{not json"))
    res = ta._post(8091, "prompt", 5)
    assert res["content"] == "" and res["tail"] == ""
    assert res.get("error") and "transport error" in res["error"]


@pytest.mark.parametrize("payload", [["a", "list"], None, "a string"],
                         ids=["json_list", "json_null", "json_string"])
def test_site13_post_non_dict_json_response(monkeypatch, payload):
    monkeypatch.setattr(ta, "_http_json", lambda *a, **k: payload)
    res = ta._post(8091, "prompt", 5)
    assert res["content"] == "" and res["tail"] == ""
    assert "malformed completion response" in res.get("error", "")


@pytest.mark.parametrize("content", [
    42, {"nested": "object"}, ["list", "content"],
], ids=["content_int", "content_dict", "content_list"])
def test_site13_post_content_wrong_type(monkeypatch, content):
    monkeypatch.setattr(ta, "_http_json", lambda *a, **k: {
        "content": content, "timings": {"prompt_n": 1}})
    res = ta._post(8091, "prompt", 5)
    assert isinstance(res["content"], str) and isinstance(res["tail"], str)
    assert res["content"].startswith("{")


def test_site13_post_missing_content_field(monkeypatch):
    monkeypatch.setattr(ta, "_http_json", lambda *a, **k: {"timings": {}})
    res = ta._post(8091, "prompt", 5)
    assert res["content"] == "{" and res["tail"] == ""
    assert isinstance(res["timings"], dict)


def test_site13_post_transport_exception(monkeypatch):
    def boom(*a, **k):
        raise OSError("connection refused")
    monkeypatch.setattr(ta, "_http_json", boom)
    res = ta._post(8091, "prompt", 5)
    assert res["content"] == "" and res["tail"] == ""
    assert "transport error" in res.get("error", "")
    assert ta._edits_from_reply(res["content"]) == []


def test_site13_post_cancel_still_raises_request_cancelled():
    token = ta.CancelToken()
    token.cancel()
    with pytest.raises(ta.RequestCancelled):
        ta._post(8091, "prompt", 5, cancel=token)


@pytest.mark.parametrize("payload", [
    ["not", "a", "dict"],
    {"choices": "not-a-list"},
    {"choices": [{"message": {"content": 123, "reasoning_content": {"x": 1}}}]},
], ids=["non_dict", "choices_string", "content_and_reasoning_wrong_type"])
def test_site13_chat_reasoning_malformed_response(monkeypatch, payload):
    monkeypatch.setattr(ta, "_http_json", lambda *a, **k: payload)
    res = ta.chat_reasoning(8091, [{"role": "user", "content": "hi"}], 10)
    assert isinstance(res["content"], str)
    assert isinstance(res["reasoning"], str)
    assert isinstance(res["timings"], dict)


def _chat_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "mod.py").write_text("def value():\n    return 42\n", encoding="utf-8")
    return ws


def test_site13_chat_with_reads_invalid_json_breaks(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    script = _script({"*": _raw("not json at all")})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert reply["content"] == "not json at all"
    assert len(script.calls) == 1


def test_site13_chat_with_reads_non_dict_json_content(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    script = _script({"*": _raw('["not", "an", "object"]')})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert reply["content"] == '["not", "an", "object"]'
    assert len(script.calls) == 1


@pytest.mark.parametrize("field,bad_value", [
    ("read", 7), ("docs", 7), ("grep", 7), ("read", {"mod.py": 1}),
    ("grep", {"pattern": "x"}),
], ids=["read_int", "docs_int", "grep_int", "read_dict", "grep_dict"])
def test_site13_chat_with_reads_wrong_typed_tool_fields(tmp_path, monkeypatch, field, bad_value):
    ws = _chat_ws(tmp_path)
    script = _script({"*": _ok({field: bad_value})})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert isinstance(reply["content"], str)
    assert len(script.calls) == 1


def test_site13_chat_with_reads_read_list_non_str(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    script = _script({"*": _ok({"read": [123, None, {"x": 1}]})})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert isinstance(reply["content"], str)
    assert len(script.calls) == 1


def test_site13_chat_with_reads_unknown_tool_request(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    script = _script({"*": _ok({"unknown_tool": {"a": 1}})})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert "unknown_tool" in reply["content"]
    assert len(script.calls) == 1


def test_site13_chat_with_reads_malformed_find_symbol_and_range(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    replies = [_ok({"find_symbol": {"name": 123}, "read_range": "bad-range"}),
               _ok({"edits": []})]
    script = _script({"*": lambda prompt, n, calls: replies[min(len(calls) - 1, 1)]})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert len(script.calls) == 2
    assert reply["content"] == json.dumps({"edits": []})


def test_site13_chat_with_reads_rounds_exhausted(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    script = _script({"*": _ok({"read": ["mod.py"]})})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert len(script.calls) == 3
    assert reply["content"] == json.dumps({"read": ["mod.py"]})
    # still a tool request, no edits parsed -> callers must not treat as success
    assert not ta._edits_from_reply(reply["content"])


def test_site13_chat_with_reads_missing_file_tool_empty_breaks(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    script = _script({"*": _ok({"read": ["missing.py"]})})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert isinstance(reply["content"], str)
    assert len(script.calls) == 1


def test_site13_chat_with_reads_transport_exception_on_tool_turn(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    script = _script({"*": lambda prompt, n, calls: (
        _ok({"read": ["mod.py"]}) if len(calls) == 1
        else (_ for _ in ()).throw(RuntimeError("second turn failed")))})
    _direct_setup(monkeypatch, tmp_path, script)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert len(script.calls) == 2
    assert reply["content"] == ""
    assert "second turn failed" in reply.get("error", "")


def test_site13_chat_with_reads_non_dict_reply(tmp_path, monkeypatch):
    ws = _chat_ws(tmp_path)
    _direct_setup(monkeypatch, tmp_path, lambda *a, **k: None)
    reply = ta.chat_with_reads(ws, 9, "sys", "msg", 100, rounds=2)
    assert reply["content"] == ""
    assert reply.get("error")


# ===========================================================================
# Direct unit coverage for edit parsing / field validation helpers
# ===========================================================================

@pytest.mark.parametrize("edit,needle", [
    ({"path": "whack26/value.py", "find": 123, "replace": "VALUE = 3"},
     "find must be a string"),
    ({"path": "whack26/value.py", "find": {"a": 1}, "replace": "VALUE = 3"},
     "find must be a string"),
    ({"path": "whack26/value.py", "find": True, "replace": "VALUE = 3"},
     "find must be a string"),
    ({"path": "whack26/value.py", "find": "VALUE = 0", "replace": 123},
     "replace must be a string"),
    ({"path": "whack26/value.py", "find": "VALUE = 0", "replace": ["x"]},
     "replace must be a string"),
    ({"path": "whack26/value.py", "find": "VALUE = 0", "new_body": {"x": 1}},
     "new_body must be a string"),
    ({"path": "whack26/value.py", "find": "VALUE = 0", "body": 7},
     "body must be a string"),
    ({"path": "whack26/value.py", "whole_file": True, "content": 123},
     "content must be a string"),
    ({"path": "whack26/value.py", "whole_file": True,
      "content": {"code": "VALUE = 3\n"}}, "content must be a string"),
    ({"path": "whack26/value.py", "whole_file": True, "file_content": 123},
     "file_content must be a string"),
    ({"path": "whack26/value.py", "diff": 123}, "diff must be a string"),
    ({"path": "whack26/value.py", "patch": ["--- a/x"]},
     "patch must be a string"),
], ids=[
    "find_int", "find_dict", "find_bool", "replace_int", "replace_list",
    "new_body_dict", "body_int", "content_int", "content_dict",
    "file_content_int", "diff_int", "patch_list",
])
def test_apply_edits_rejects_non_string_fields_without_crashing(tmp_path, edit, needle):
    ws = _ws(tmp_path)
    applied, rejected = ta.apply_edits(ws, [edit], log=False)
    assert applied == []
    assert rejected and needle in str(rejected[0].get("why"))
    assert _value(ws) == "VALUE = 0\n"


@pytest.mark.parametrize("edit", [
    {"path": "whack26/value.py", "find": 123, "replace": "VALUE = 3"},
    {"path": "whack26/value.py", "find": "VALUE = 0", "replace": 123},
    {"path": "whack26/value.py", "whole_file": True, "content": 123},
], ids=["find_int", "replace_int", "content_int"])
def test_site4_act_non_string_edit_fields_safe_reject(tmp_path, monkeypatch, edit):
    bad = _ok({"edits": [edit]})
    script = _script({"act": bad, "act_retry": bad,
                      "repair": bad, "repair_retry": bad})
    _setup(monkeypatch, tmp_path, script, {"HARNESS_PARALLEL_REPAIR": "0"})
    ws = _ws(tmp_path)
    out = _run(ws, _task(), tmp_path, _gate_expect(3))
    rec = out["phases"][0]
    assert rec["unresolved"] is True
    assert rec["applied"] == []
    assert any("must be a string" in str(r.get("why")) for r in rec["rejected"])
    assert _value(ws) == "VALUE = 0\n"


@pytest.mark.parametrize("raw", [
    json.dumps({"edits": 7}),
    json.dumps({"edits": "bad"}),
    json.dumps({"edits": {"path": "a.py", "find": "x", "replace": "y"}}),
    json.dumps({"edits": None}),
    json.dumps({"edits": []}),
    json.dumps(["not", "an", "object"]),
    None,
    42,
    {"edits": []},
], ids=["edits_int", "edits_str", "edits_dict", "edits_none", "edits_empty",
        "json_list", "raw_none", "raw_int", "raw_dict"])
def test_edits_from_reply_wrong_typed_container_or_raw_returns_empty(raw):
    assert ta._edits_from_reply(raw) == []


def test_edits_from_reply_non_dict_entries_are_safely_rejected(tmp_path):
    raw = json.dumps({"edits": [
        123, "bad", None,
        {"path": "whack26/value.py", "find": "VALUE = 0", "replace": "VALUE = 3"},
    ]})
    edits = ta._edits_from_reply(raw)
    assert isinstance(edits, list) and len(edits) == 4
    assert sum(isinstance(e, dict) for e in edits) == 1
    ws = _ws(tmp_path)
    applied, rejected = ta.apply_edits(ws, edits, log=False)
    assert _norm_paths(applied) == ["whack26/value.py"]
    assert len(rejected) == 3
    assert all("not an object" in str(r.get("why")) for r in rejected)
    assert _value(ws) == "VALUE = 3\n"


def test_edits_from_reply_salvages_truncated_mixed_entries():
    raw = ('{"edits":[{"path":"whack26/value.py","find":"VALUE = 0",'
           '"replace":"VALUE = 3"},{"path":"whack26/value.py",'
           '"find":"VALUE = 3","replace":"VALUE = trun')
    edits = ta._edits_from_reply(raw)
    assert edits == [{"path": "whack26/value.py", "find": "VALUE = 0",
                      "replace": "VALUE = 3"}]


def test_coerce_text_list_wrong_container_and_mixed_items():
    for bad in (None, 5, "text", {"a": "b"}, True):
        assert ta._coerce_text_list(bad, 3, 50) == []
    mixed = ["first", None, "", "   ", 7, {"nested": 1}, ["x"], ("y",),
             "second", "third"]
    assert ta._coerce_text_list(mixed, 3, 50) == ["first", "7", "second"]
    assert ta._coerce_text_list(["abcdef"], 2, 3) == ["abc"]
