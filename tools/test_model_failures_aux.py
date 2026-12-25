"""Model-generation failure-mode tests for the (non-GPU) model consumers.

Covers five consumption points:
1. tools/longscope_model.py initial plan generation
2. tools/longscope_model.py per-phase patch generation
3. tools/testdev_agent.py per-symbol test generation
4. tools/opencode_model.py warmup generation
5. tools/longscope_task.py model/design result + check_plan handling

All tests assert fail-closed behaviour: malformed model output is rejected or
recorded as an error, never treated as success, never overwrites an existing
file with empty content, and never leaks AttributeError/TypeError crashes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
import urllib.error
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_model as lm  # noqa: E402
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import opencode_model as om  # noqa: E402
import testdev_agent as tda  # noqa: E402


class _Proc:
    def __init__(self):
        self.terminated = 0
        self.killed = 0

    def terminate(self):
        self.terminated += 1

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed += 1


# ===========================================================================
# 1. longscope_model.py initial plan generation
# ===========================================================================

def _lm_run(monkeypatch, tmp_path, replies, *, ws=None, task=None, gate=None):
    if ws is None:
        ws = tmp_path / "ws"
        ws.mkdir(parents=True, exist_ok=True)
    replies = list(replies)
    state = {"i": 0}

    def fake_chat(prompt, n_predict, timeout=3600):
        if state["i"] >= len(replies):
            raise AssertionError("unexpected extra model call")
        item = replies[state["i"]]
        state["i"] += 1
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(lm, "start_server", lambda log_path, ctx=40960: _Proc())
    monkeypatch.setattr(lm, "chat", fake_chat)
    monkeypatch.setattr(lm, "time", types.SimpleNamespace(sleep=lambda s=None: None))
    return lm.run(
        ws,
        task if task is not None else {"required_files": [], "spec": ["do the task"]},
        tmp_path / "server.log",
        gate=gate,
    )


@pytest.mark.parametrize("content", ["", "   \n", None],
                         ids=["empty", "whitespace", "none"])
def test_p1_empty_or_none_plan_content_rejected(monkeypatch, tmp_path, content):
    out = _lm_run(monkeypatch, tmp_path, [{"content": content, "timings": {}}])
    assert out["plan"] is None
    assert out["error"] == "plan JSON unparsable"
    assert "phase_results" not in out
    assert len(out["calls"]) == 1


@pytest.mark.parametrize(
    "reply",
    [None, [], "not-a-dict", 7, {"content": None, "timings": "bad"},
     {"content": "", "timings": ["bad"]}],
    ids=["none_reply", "list_reply", "string_reply", "int_reply",
         "none_content_bad_timings", "empty_content_list_timings"],
)
def test_p1_non_dict_reply_and_bad_timings_no_crash(monkeypatch, tmp_path, reply):
    out = _lm_run(monkeypatch, tmp_path, [reply])
    assert out["plan"] is None
    assert out["error"] == "plan JSON unparsable"
    assert len(out["calls"]) == 1
    assert out["calls"][0]["prompt_n"] is None


@pytest.mark.parametrize(
    "content",
    [
        "Here is the plan you asked for:\n1. Refactor pipeline\n2. Add tests",
        "```json\n{\"phases\": [{\"id\": 1, \"goal\": \"cut off\"",
        "{\"phases\": [{\"id\": 1, \"goal\": \"missing closing brace\"",
        "{not valid json at all}",
    ],
    ids=["prose", "fenced_truncated", "truncated", "malformed_object"],
)
def test_p1_prose_fence_and_truncated_json_rejected(monkeypatch, tmp_path, content):
    out = _lm_run(monkeypatch, tmp_path, [{"content": content, "timings": {}}])
    assert out["plan"] is None
    assert out["error"] == "plan JSON unparsable"
    assert "phase_results" not in out


@pytest.mark.parametrize(
    "plan_obj,expected_error",
    [
        ({"phases": "one phase"}, "plan phases must be a list"),
        ({"phases": {"id": 1}}, "plan phases must be a list"),
        ({"phases": 3}, "plan phases must be a list"),
        ({"phases": None}, "plan phases must be a list"),
        ({"phases": ["not-a-dict"]}, "plan phase entry must be an object"),
        ({"phases": [{"id": 1}, "bad", 9]}, "plan phase entry must be an object"),
    ],
    ids=["phases_str", "phases_dict", "phases_int", "phases_none",
         "phase_str_entry", "phase_mixed_entries"],
)
def test_p1_wrong_plan_schema_types_rejected(monkeypatch, tmp_path,
                                             plan_obj, expected_error):
    out = _lm_run(monkeypatch, tmp_path,
                  [{"content": json.dumps(plan_obj), "timings": {}}])
    assert out["error"] == expected_error
    assert "phase_results" not in out


def test_p1_mixed_and_unhashable_phase_ids_rejected(monkeypatch, tmp_path):
    plan = {
        "phases": [
            {"id": "b", "goal": "B", "files": []},
            {"id": ["unhashable"], "goal": "U", "files": []},
            {"id": 1, "goal": "A", "files": []},
        ],
        "invariants": ["I"],
    }
    gate_calls = []
    out = _lm_run(
        monkeypatch, tmp_path,
        [{"content": json.dumps(plan), "timings": {}}],
        gate=lambda ws: gate_calls.append(ws) or {"ok": True, "exit": 0},
    )
    assert "error" in out
    assert "phase id must be int or string" in out["error"]
    assert "phase_results" not in out
    assert gate_calls == []
    assert len(out["calls"]) == 1


@pytest.mark.parametrize(
    "phases,expected",
    [
        ([{"id": 1, "files": []}, {"id": "2", "files": []}],
         "phase ids must all be int or all be string"),
        ([{"id": 1, "files": []}, {"id": 1, "files": []}],
         "duplicate phase id"),
        ([{"files": []}], "phase id must be int or string"),
        ([{"id": True, "files": []}], "phase id must be int or string"),
        ([{"id": 1, "files": []}, {"id": 2, "files": "x"}],
         "files must be a list of strings"),
        ([{"id": 1, "files": []}, {"id": 2, "files": [123]}],
         "files must be a list of strings"),
        ([{"id": 1, "files": []},
          {"id": 2, "files": [], "depends_on": "1"}],
         "depends_on must be a list"),
        ([{"id": 1, "files": []},
          {"id": 2, "files": [], "depends_on": [None]}],
         "invalid dependency"),
    ],
    ids=["mixed_id_types", "duplicate_ids", "missing_id", "bool_id",
         "files_string", "files_non_string_entry", "deps_string",
         "deps_bad_entry"],
)
def test_p1_malformed_phase_schema_rejected(monkeypatch, tmp_path, phases,
                                            expected):
    plan = {"phases": phases, "invariants": ["I"]}
    gate_calls = []
    out = _lm_run(
        monkeypatch, tmp_path,
        [{"content": json.dumps(plan), "timings": {}}],
        gate=lambda ws: gate_calls.append(ws) or {"ok": True, "exit": 0},
    )
    assert "error" in out
    assert expected in out["error"]
    assert "phase_results" not in out
    assert gate_calls == []
    assert len(out["calls"]) == 1


def test_p1_plan_request_exception_and_bad_timings_structured(monkeypatch, tmp_path):
    out = _lm_run(monkeypatch, tmp_path, [TimeoutError("plan generation timed out")])
    assert out["plan"] is None
    assert "plan request failed" in out["error"]
    assert "timed out" in out["error"]
    assert out["calls"] == []

    plan = {"phases": []}
    out2 = _lm_run(
        monkeypatch, tmp_path,
        [{"content": json.dumps(plan), "timings": "not-a-dict"}],
    )
    assert out2["plan"] == plan
    assert "error" not in out2
    assert out2["calls"][0] == {
        "stage": "plan", "prompt_n": None, "predicted_n": None,
        "prefill_tok_s": None,
    }


def test_p1_json_obj_non_string_and_non_object_inputs():
    assert lm._json_obj(None) is None
    assert lm._json_obj(123) is None
    assert lm._json_obj({"phases": []}) is None
    assert lm._json_obj("[1, 2]") is None
    assert lm._json_obj("null") is None


# ===========================================================================
# 2. longscope_model.py per-phase patch generation
# ===========================================================================

def _ws_with_file(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "a.py").write_text("ORIGINAL = 1\n", encoding="utf-8")
    (ws / "outside.txt").write_text("OUTSIDE\n", encoding="utf-8")
    return ws


def _one_phase_plan():
    return {
        "phases": [{"id": 1, "goal": "edit a", "files": ["whack26/a.py"]}],
        "invariants": ["I"],
    }


@pytest.mark.parametrize(
    "files_value",
    [
        None,
        "whack26/a.py",
        42,
        {"path": "whack26/a.py", "content": "X = 9\n"},
        [None, 5, "not-a-dict", {"path": 123, "content": "X = 9\n"},
         {"path": "whack26/a.py", "content": None}],
    ],
    ids=["files_none", "files_string", "files_int", "files_dict",
         "files_mixed_entries"],
)
def test_p2_patch_files_wrong_shape_no_crash_no_write(monkeypatch, tmp_path,
                                                      files_value):
    ws = _ws_with_file(tmp_path)
    plan_reply = {"content": json.dumps(_one_phase_plan()), "timings": {}}
    patch_reply = {"content": json.dumps({"files": files_value}), "timings": {}}
    out = _lm_run(monkeypatch, tmp_path, [plan_reply, patch_reply], ws=ws,
                  gate=lambda w: {"ok": True, "exit": 0})
    assert out["phase_results"][0]["applied"] == 0
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "ORIGINAL = 1\n"


@pytest.mark.parametrize(
    "file_entry",
    [
        {"path": "whack26/a.py"},
        {"path": "whack26/a.py", "content": None},
        {"path": "whack26/a.py", "content": ""},
        {"path": "whack26/a.py", "content": "  \n\t"},
        {"path": "whack26/a.py", "content": 123},
        {"path": "whack26/a.py", "content": {"code": "X = 9\n"}},
        {"path": "whack26/a.py", "content": True},
        {"path": "whack26/a.py", "content": ["X = 9\n"]},
    ],
    ids=["content_missing", "content_null", "content_empty",
         "content_whitespace", "content_int", "content_dict",
         "content_bool", "content_list"],
)
def test_p2_empty_or_invalid_content_never_overwrites(monkeypatch, tmp_path,
                                                      file_entry):
    ws = _ws_with_file(tmp_path)
    plan_reply = {"content": json.dumps(_one_phase_plan()), "timings": {}}
    patch_reply = {"content": json.dumps({"files": [file_entry]}), "timings": {}}
    out = _lm_run(monkeypatch, tmp_path, [plan_reply, patch_reply], ws=ws,
                  gate=lambda w: {"ok": True, "exit": 0})
    assert out["phase_results"][0]["applied"] == 0
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "ORIGINAL = 1\n"


def test_p2_traversal_absolute_and_escape_paths_rejected(monkeypatch, tmp_path):
    ws = _ws_with_file(tmp_path)
    bad_paths = [
        "../escape.py",
        "whack26/../escape.py",
        "tests/../whack26/a.py",
        "/abs.py",
        "\\abs.py",
        "C:/tmp/evil.py",
        "C:relative.py",
        "D:/tmp/evil.py",
        "whack26\\..\\escape.py",
        "whack26/../../outside.txt",
        "notes/../../escape.py",
        ".",
        "",
    ]
    entries = [{"path": p, "content": "BAD = 1\n"} for p in bad_paths]
    plan_reply = {"content": json.dumps(_one_phase_plan()), "timings": {}}
    patch_reply = {"content": json.dumps({"files": entries}), "timings": {}}
    out = _lm_run(monkeypatch, tmp_path, [plan_reply, patch_reply], ws=ws,
                  gate=lambda w: {"ok": True, "exit": 0})
    assert out["phase_results"][0]["applied"] == 0
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "ORIGINAL = 1\n"
    assert not (ws / "escape.py").exists()
    assert not (tmp_path / "escape.py").exists()
    assert not (ws / "abs.py").exists()
    assert (ws / "outside.txt").read_text(encoding="utf-8") == "OUTSIDE\n"


def test_p2_valid_patch_applies_content_and_runs_gate(monkeypatch, tmp_path):
    ws = _ws_with_file(tmp_path)
    gate_calls = []

    def gate(w):
        gate_calls.append(w)
        return {"ok": True, "exit": 0}

    plan_reply = {"content": json.dumps(_one_phase_plan()), "timings": {}}
    patch_reply = {"content": json.dumps({"files": [
        {"path": "whack26/a.py", "content": "A = 2\n"},
    ]}), "timings": {}}
    out = _lm_run(monkeypatch, tmp_path, [plan_reply, patch_reply], ws=ws,
                  gate=gate)
    assert "error" not in out
    assert out["phase_results"][0]["applied"] == 1
    assert out["phase_results"][0]["gate"] == {"ok": True, "exit": 0}
    assert gate_calls == [ws]
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "A = 2\n"


def test_p2_non_whack26_task_required_path_applied(monkeypatch, tmp_path):
    ws = tmp_path / "ws"
    (ws / "notes").mkdir(parents=True)
    (ws / "notes" / "store.py").write_text("VALUE = 1\n", encoding="utf-8")
    plan = {
        "phases": [{"id": 1, "goal": "edit store",
                    "files": ["notes/store.py"]}],
        "invariants": ["I"],
    }
    patch = {"files": [
        {"path": "notes/store.py", "content": "VALUE = 2\n"},
        {"path": "ledger/entry.py", "content": "ENTRY = 3\n"},
        {"path": "../escape.py", "content": "BAD\n"},
        {"path": "C:/tmp/evil.py", "content": "BAD\n"},
    ]}
    gate_calls = []
    out = _lm_run(
        monkeypatch, tmp_path,
        [{"content": json.dumps(plan), "timings": {}},
         {"content": json.dumps(patch), "timings": {}}],
        ws=ws,
        task={"required_files": ["notes/store.py"], "spec": ["edit notes"]},
        gate=lambda w: gate_calls.append(w) or {"ok": True, "exit": 0},
    )
    assert "error" not in out
    assert out["phase_results"][0]["applied"] == 2
    assert gate_calls == [ws]
    assert (ws / "notes" / "store.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (ws / "ledger" / "entry.py").read_text(encoding="utf-8") == "ENTRY = 3\n"
    assert not (tmp_path / "escape.py").exists()
    assert not (ws / "escape.py").exists()


@pytest.mark.parametrize(
    "patch_reply",
    [
        {"content": "", "timings": {}},
        {"content": None, "timings": {}},
        {"content": "Here is the patch:\n```python\nx = 1\n```", "timings": {}},
        {"content": "{\"files\": [{\"path\": \"whack26/a.py\"", "timings": {}},
        None,
        [],
        {"content": "{}", "timings": "bad-timings"},
        {"content": "{\"files\": \"oops\"}", "timings": {}},
    ],
    ids=["empty", "null", "prose", "truncated_json", "none_reply",
         "list_reply", "bad_timings", "files_string"],
)
def test_p2_malformed_patch_reply_no_crash_no_write(monkeypatch, tmp_path,
                                                    patch_reply):
    ws = _ws_with_file(tmp_path)
    plan_reply = {"content": json.dumps(_one_phase_plan()), "timings": {}}
    out = _lm_run(monkeypatch, tmp_path, [plan_reply, patch_reply], ws=ws,
                  gate=lambda w: {"ok": True, "exit": 0})
    assert out["phase_results"][0]["applied"] == 0
    assert out["phase_results"][0]["gate"] == {"ok": True, "exit": 0}
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "ORIGINAL = 1\n"


@pytest.mark.parametrize(
    "phase_files",
    [5, {"a": 1}, "whack26/a.py", [123, None, "whack26/a.py"]],
    ids=["int", "dict", "string", "mixed_list"],
)
def test_p2_plan_phase_files_wrong_type_rejected(monkeypatch, tmp_path,
                                                 phase_files):
    ws = _ws_with_file(tmp_path)
    plan = {"phases": [{"id": 1, "goal": "g", "files": phase_files}],
            "invariants": ["I"]}
    gate_calls = []
    out = _lm_run(
        monkeypatch, tmp_path,
        [{"content": json.dumps(plan), "timings": {}}],
        ws=ws,
        gate=lambda w: gate_calls.append(w) or {"ok": True, "exit": 0},
    )
    assert "error" in out
    assert "files must be a list of strings" in out["error"]
    assert "phase_results" not in out
    assert gate_calls == []
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "ORIGINAL = 1\n"


def test_p2_plan_phase_files_none_treated_as_empty(monkeypatch, tmp_path):
    ws = _ws_with_file(tmp_path)
    plan = {"phases": [{"id": 1, "goal": "g", "files": None}],
            "invariants": ["I"]}
    out = _lm_run(
        monkeypatch, tmp_path,
        [{"content": json.dumps(plan), "timings": {}},
         {"content": "{}", "timings": {}}],
        ws=ws, gate=lambda w: {"ok": True, "exit": 0},
    )
    assert "error" not in out
    assert len(out["phase_results"]) == 1
    assert out["phase_results"][0]["applied"] == 0
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "ORIGINAL = 1\n"


def test_p2_patch_request_exception_recorded_not_crash(monkeypatch, tmp_path):
    ws = _ws_with_file(tmp_path)
    plan_reply = {"content": json.dumps(_one_phase_plan()), "timings": {}}
    out = _lm_run(monkeypatch, tmp_path,
                  [plan_reply, TimeoutError("patch generation timed out")],
                  ws=ws, gate=lambda w: {"ok": True, "exit": 0})
    result = out["phase_results"][0]
    assert result["applied"] == 0
    assert result["gate"] is None
    assert "patch request failed" in result["error"]
    assert "error" in out["calls"][1]
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "ORIGINAL = 1\n"


# ===========================================================================
# 3. testdev_agent.py per-symbol test generation
# ===========================================================================

class _Resp:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def _fake_urlopen(monkeypatch, body=None, exc=None):
    def fake(req, timeout=None):
        if exc is not None:
            raise exc
        return _Resp(body)
    monkeypatch.setattr(tda.urllib.request, "urlopen", fake)


@pytest.mark.parametrize(
    "body",
    [b"", b"{not json", b"<html>bad gateway</html>", b"[]", b"null", b'"text"'],
    ids=["empty_body", "malformed_json", "html_prose", "json_list",
         "json_null", "json_string"],
)
def test_p3_complete_malformed_http200_response_structured_error(monkeypatch, body):
    _fake_urlopen(monkeypatch, body=body)
    code, meta = tda.complete("prompt", max_tokens=16)
    assert code == ""
    assert meta.get("error")
    assert "wall_s" in meta


@pytest.mark.parametrize(
    "payload",
    [
        {"error": {"message": "context overflow"}},
        {"timings": {"prompt_n": 5}},
        {"content": None, "timings": {}},
        {"content": "", "timings": {}},
        {"content": "   \n", "timings": {}},
    ],
    ids=["error_json", "missing_content", "content_null",
         "content_empty", "content_whitespace"],
)
def test_p3_complete_error_json_missing_content_rejected(monkeypatch, payload):
    _fake_urlopen(monkeypatch, body=json.dumps(payload).encode("utf-8"))
    code, meta = tda.complete("prompt", max_tokens=16)
    assert code == ""
    assert meta.get("error")
    if payload.get("error"):
        assert "context overflow" in meta["error"]


@pytest.mark.parametrize(
    "timings",
    [
        {"prompt_n": "many", "prompt_per_second": "fast",
         "predicted_per_second": None, "predicted_n": "few"},
        {"prompt_n": 1, "prompt_per_second": [], "predicted_per_second": {},
         "predicted_n": 2},
        "not-a-dict",
        None,
    ],
    ids=["bad_numeric_strings", "wrong_timing_types", "string_timings",
         "null_timings"],
)
def test_p3_complete_bad_timings_no_typeerror(monkeypatch, timings):
    payload = {"content": "import os\n\ndef test_x():\n    assert os\n",
               "timings": timings}
    _fake_urlopen(monkeypatch, body=json.dumps(payload).encode("utf-8"))
    code, meta = tda.complete("prompt")
    assert code.startswith("import os")
    assert meta["prefill_tok_s"] == 0.0
    assert meta["decode_tok_s"] == 0.0
    assert "error" not in meta


@pytest.mark.parametrize(
    "exc,needle",
    [
        (TimeoutError("completion timed out"), "timed out"),
        (urllib.error.URLError("connection refused"), "refused"),
        (OSError("socket write failed"), "socket"),
        (urllib.error.HTTPError("http://127.0.0.1/completion", 503,
                                "Service Unavailable", {}, None), "503"),
        (subprocess.TimeoutExpired(["llama-server"], 1800), "timed out"),
    ],
    ids=["timeout", "url_error", "socket_error", "http_error",
         "timeout_expired"],
)
def test_p3_complete_transport_error_returns_error_not_raise(monkeypatch, exc, needle):
    _fake_urlopen(monkeypatch, exc=exc)
    code, meta = tda.complete("prompt")
    assert code == ""
    assert meta.get("error") and needle in meta["error"]


def test_p3_clean_code_non_string_and_prose_do_not_crash():
    assert tda.clean_code(None) == ""
    assert tda.clean_code(123) == ""
    assert tda.clean_code(["x"]) == ""
    # prose with no import is preserved for pytest to reject as invalid code,
    # never silently treated as no-op success.
    assert tda.clean_code("Here is a test: assert True") == (
        "Here is a test: assert True")


def _setup_testdev(tmp_path, monkeypatch, symbols):
    repo = tmp_path / "repo"
    (repo / "whack26" / "research").mkdir(parents=True)
    src = repo / "whack26" / "research" / "pipeline.py"
    src.write_text("def f():\n    return 1\n", encoding="utf-8")
    conf = repo / "tests" / "conftest.py"
    conf.parent.mkdir(parents=True)
    conf.write_text("CONF", encoding="utf-8")
    run_dir = tmp_path / "run"
    monkeypatch.setattr(tda, "REPO", repo)
    monkeypatch.setattr(tda, "SRC", src)
    monkeypatch.setattr(tda, "CONFTEST", conf)
    monkeypatch.setattr(tda, "RUN_DIR", run_dir)
    monkeypatch.setattr(tda, "EXE", tmp_path / "srv.exe")
    monkeypatch.setattr(tda, "WHACK_PY", tmp_path / "py.exe")
    monkeypatch.setattr(tda, "SYMBOLS", symbols)
    monkeypatch.setattr(tda, "wait_health", lambda timeout=420: True)
    monkeypatch.setattr(tda.subprocess, "Popen", lambda *a, **k: _Proc())
    return run_dir


def _install_fake_pytest(monkeypatch, results):
    queue = list(results)
    calls = []

    def fake_run_pytest(dirpath, extra_env=None):
        calls.append(dict(extra_env or {}))
        if not queue:
            raise AssertionError("unexpected pytest invocation")
        return queue.pop(0)

    monkeypatch.setattr(tda, "run_pytest", fake_run_pytest)
    return calls


@pytest.mark.parametrize(
    "generated,meta",
    [
        ("", {"error": "malformed JSON response"}),
        ("   \n", {}),
        ("", {}),
        (None, {}),
    ],
    ids=["error_meta", "whitespace_code", "empty_code", "none_code"],
)
def test_p3_main_generation_failure_not_counted_as_pass(monkeypatch, tmp_path,
                                                       generated, meta):
    run_dir = _setup_testdev(tmp_path, monkeypatch, ["sym_a"])
    monkeypatch.setattr(tda, "complete", lambda prompt, max_tokens=400: (generated, meta))
    calls = _install_fake_pytest(monkeypatch, [])
    assert tda.main() == 0
    assert calls == []
    out = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert out["steps"] == 1
    assert out["passed"] == 0
    assert out["nonvacuous"] == 0
    row = out["rows"][0]
    assert row["pytest_rc"] is None
    assert row.get("error")
    generated_file = (run_dir / "test_generated_pipeline.py").read_text(encoding="utf-8")
    assert "None" not in generated_file


@pytest.mark.parametrize(
    "generated,pytest_results,expected_passed,expected_nonvacuous",
    [
        ("Here is a pytest test for f", [(2, "SyntaxError")], 0, 0),
        ("def test_f(:\n    assert f() == 1", [(2, "SyntaxError")], 0, 0),
        ("from whack26.research.pipeline import does_not_exist\n"
         "def test_f():\n    assert does_not_exist() == 1",
         [(2, "ImportError while collecting")], 0, 0),
        ("def test_f():\n    assert True", [(0, "1 passed"), (0, "1 passed")], 1, 0),
        ("def test_f():\n    assert f() == 1",
         [(0, "1 passed"), (2, "ERROR collecting conftest")], 1, 0),
    ],
    ids=["prose", "truncated_syntax_error", "wrong_import_collection_error",
         "vacuous_test", "fault_injection_collection_error"],
)
def test_p3_main_bad_generated_tests_never_nonvacuous(
        monkeypatch, tmp_path, generated, pytest_results,
        expected_passed, expected_nonvacuous):
    run_dir = _setup_testdev(tmp_path, monkeypatch, ["sym_a"])
    monkeypatch.setattr(
        tda, "complete",
        lambda prompt, max_tokens=400: (generated, {"prompt_n": 10, "tokens": 4}))
    calls = _install_fake_pytest(monkeypatch, pytest_results)
    assert tda.main() == 0
    out = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert out["steps"] == 1
    assert out["passed"] == expected_passed
    assert out["nonvacuous"] == expected_nonvacuous
    row = out["rows"][0]
    if expected_passed == 0:
        assert row["pytest_rc"] != 0
        assert row["fault_rc"] is None
        assert calls == [{}]
    else:
        assert row["pytest_rc"] == 0
        assert row["fault_rc"] == pytest_results[1][0]
        assert calls[-1].get("TDEV_FAULT") == "sym_a"


# ===========================================================================
# 4. opencode_model.py warmup generation
# ===========================================================================

def _warmup_with(monkeypatch, *, body=None, exc=None):
    def fake_urlopen(req, timeout=None):
        if exc is not None:
            raise exc
        return _Resp(body if isinstance(body, bytes) else body.encode("utf-8"))

    monkeypatch.setattr(om.urllib.request, "urlopen", fake_urlopen)
    return om.warmup(port=1, timeout=1)


@pytest.mark.parametrize(
    "body",
    [b"", b"{broken json", b"<html>502 bad gateway</html>"],
    ids=["empty_body", "malformed_json", "html_prose"],
)
def test_p4_warmup_malformed_http200_rejected(monkeypatch, body):
    res = _warmup_with(monkeypatch, body=body)
    assert res["ok"] is False
    assert res.get("error")
    assert "elapsed_s" in res


@pytest.mark.parametrize(
    "body", [b"null", b"[]", b'"ok"', b"123", b"true"],
    ids=["null", "list", "string", "int", "bool"],
)
def test_p4_warmup_non_object_json_rejected(monkeypatch, body):
    res = _warmup_with(monkeypatch, body=body)
    assert res["ok"] is False
    assert "not a JSON object" in res["error"]


@pytest.mark.parametrize(
    "payload,needle",
    [
        ({"error": {"message": "context overflow"}}, "overflow"),
        ({"error": "server busy", "timings": {"prompt_n": 1, "predicted_n": 1}},
         "server busy"),
    ],
    ids=["error_object", "error_with_timings"],
)
def test_p4_warmup_error_json_rejected_even_with_200(monkeypatch, payload, needle):
    res = _warmup_with(monkeypatch, body=json.dumps(payload))
    assert res["ok"] is False
    assert needle in res["error"]


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": []},
        {"timings": None},
        {"timings": []},
        {"timings": {}},
        {"timings": "fast"},
    ],
    ids=["missing_timings", "null_timings", "list_timings", "empty_timings",
         "string_timings"],
)
def test_p4_warmup_missing_or_malformed_timings_rejected(monkeypatch, payload):
    res = _warmup_with(monkeypatch, body=json.dumps(payload))
    assert res["ok"] is False
    assert "timings" in res["error"]


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [], "timings": {"prompt_n": 1, "predicted_n": 2}},
        {"choices": [{"message": {"content": ""}}],
         "timings": {"prompt_n": 1, "predicted_n": 2}},
        {"choices": [{"message": {"content": None}}],
         "timings": {"prompt_n": 1, "predicted_n": 2}},
        {"choices": [{"text": "   "}], "timings": {"prompt_n": 1, "predicted_n": 2}},
    ],
    ids=["no_choices", "empty_message_content", "null_message_content",
         "empty_text_content"],
)
def test_p4_warmup_empty_content_rejected(monkeypatch, payload):
    res = _warmup_with(monkeypatch, body=json.dumps(payload))
    assert res["ok"] is False
    assert res.get("error")


@pytest.mark.parametrize(
    "exc,needle",
    [
        (TimeoutError("warmup timed out"), "timed out"),
        (OSError("connection refused"), "refused"),
        (urllib.error.URLError("backend down"), "down"),
    ],
    ids=["timeout", "os_error", "url_error"],
)
def test_p4_warmup_transport_error_structured(monkeypatch, exc, needle):
    res = _warmup_with(monkeypatch, exc=exc)
    assert res["ok"] is False
    assert needle in res["error"]
    assert "elapsed_s" in res


def test_p4_warmup_success_and_valid_choices_still_ok(monkeypatch):
    res = _warmup_with(
        monkeypatch,
        body=json.dumps({"timings": {"prompt_n": 5, "predicted_n": 8}}),
    )
    assert res["ok"] is True
    assert res["prompt_n"] == 5 and res["predicted_n"] == 8

    res2 = _warmup_with(
        monkeypatch,
        body=json.dumps({
            "choices": [{"message": {"content": "ok"}}],
            "timings": {"prompt_n": 3, "predicted_n": 4},
        }),
    )
    assert res2["ok"] is True
    assert res2["prompt_n"] == 3 and res2["predicted_n"] == 4


# ===========================================================================
# 5. longscope_task.py model/design result + check_plan handling
# ===========================================================================

_ENV_KEYS = (
    "HARNESS_FAIL_FAST_PHASE",
    "HARNESS_MAX_WALL_S",
    "HARNESS_DEADLINE_TS",
    "HARNESS_GATE_TIMEOUT_S",
    "HARNESS_FINAL_GATE_TIMEOUT_S",
    "HARNESS_PYTEST_XDIST",
    "HARNESS_EVENTS_PATH",
    "HARNESS_QUESTIONS_PATH",
    "HARNESS_AGENT_LOG_PATH",
    "HARNESS_AGENT_LOG_MD",
)


@pytest.fixture(autouse=True)
def _isolate_lt(monkeypatch):
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(lt, "VISIBLE_TESTS", set())
    lt._agent_log.reset()
    lt._events.configure(None, None)
    yield
    lt._GATE_CACHE.clear()
    lt._XDIST_CACHE.clear()
    lt._agent_log.reset()
    lt._events.configure(None, None)


def _attempt_setup(tmp_path, monkeypatch, *, protocol="single", mode="agent"):
    repo = tmp_path / "repo"
    (repo / "whack26" / "research").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "whack26" / "research" / "x.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "test_x.py").write_text(
        "from whack26.research.x import X\n\n"
        "def test_x():\n    assert X == 1\n", encoding="utf-8")
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "visible" / "test_v.py").write_text(
        "def test_v():\n    assert True\n", encoding="utf-8")
    ref = task_dir / "reference" / "whack26" / "research"
    ref.mkdir(parents=True)
    (ref / "x.py").write_text("X = 2\n", encoding="utf-8")
    monkeypatch.setattr(lt, "REPO", repo)
    monkeypatch.setattr(lt, "RUNS", tmp_path / "runs")
    opts = {
        "mode": mode,
        "planner": "model",
        "protocol": protocol,
        "plan_file": None,
        "max_phases": None,
        "oracle": False,
        "oracle_strict": False,
        "out": str(tmp_path / "out.json"),
        "planned_changes": None,
        "answers": None,
        "extra_context": [],
    }
    args = argparse.Namespace(**opts)
    task = {
        "id": "t",
        "title": "t",
        "spec": ["x"],
        "required_files": ["whack26/research/x.py"],
        "phases": [
            {"id": 1, "goal": "x", "files": ["whack26/research/x.py"]},
            {"id": 2, "goal": "y", "files": ["whack26/research/x.py"],
             "depends_on": [1]},
            {"id": 3, "goal": "z", "files": ["whack26/research/x.py"],
             "depends_on": [2]},
        ],
        "visible": True,
        "reference": True,
    }
    return args, task, task_dir, Path(opts["out"])


def _passing_gates(monkeypatch):
    calls = {"phase": [], "final": []}

    def fake_phase_gate(ws, targets=None, focus=None):
        calls["phase"].append((Path(ws), targets, focus))
        return {"exit": 0, "s": 0.0, "tail": ["1 passed"],
                "last": "1 passed", "timed_out": False}

    def fake_gates(ws, task_arg, tag, integrity=None):
        calls["final"].append((Path(ws), tag))
        return {"visible": {"exit": 0, "tail": ["1 passed"]},
                "hidden": {"exit": 0, "tail": ["1 passed"]}}

    monkeypatch.setattr(lt, "run_phase_gate", fake_phase_gate)
    monkeypatch.setattr(lt, "run_gates", fake_gates)
    return calls


def _valid_model_plan():
    return {
        "phases": [
            {"id": 1, "goal": "x", "files": ["whack26/research/x.py"]},
            {"id": 2, "goal": "y", "files": ["whack26/research/x.py"],
             "depends_on": [1]},
            {"id": 3, "goal": "z", "files": ["whack26/research/x.py"],
             "depends_on": [2]},
        ],
        "invariants": ["I"],
        "risks": [],
    }


def test_p5_check_plan_non_dict_plans_rejected_not_crash(tmp_path):
    ws = tmp_path / "ws"
    for bad in (None, [], "plan", 42, True, 3.5):
        errs = lt.check_plan(bad, {"required_files": []}, ws)
        assert isinstance(errs, list) and errs
        assert "plan must be a JSON object" in errs[0]


@pytest.mark.parametrize(
    "plan,expected",
    [
        ({"invariants": ["I"], "phases": "three"}, "plan phases must be a list"),
        ({"invariants": ["I"], "phases": {"1": {}}}, "plan phases must be a list"),
        ({"invariants": ["I"], "phases": 7}, "plan phases must be a list"),
        ({"invariants": ["I"], "phases": [None, 5, "x"]},
         "phase entry must be an object"),
        ({"invariants": ["I"], "phases": [
            {"id": 1, "files": 5},
            {"id": 2, "files": {"a": 1}},
            {"id": 3, "files": [123, {"x": 1}]},
        ]}, "files must be a list of strings"),
        ({"invariants": ["I"], "phases": [
            {"id": 1, "files": [], "depends_on": "2"},
            {"id": 2, "files": [], "depends_on": [None, {}, []]},
            {"id": 3, "files": []},
        ]}, "invalid dependency"),
    ],
    ids=["phases_str", "phases_dict", "phases_int", "non_dict_entries",
         "files_wrong_types", "deps_unhashable_and_wrong_type"],
)
def test_p5_check_plan_malformed_phase_shapes_no_crash(tmp_path, plan, expected):
    ws = tmp_path / "ws"
    ws.mkdir()
    errs = lt.check_plan(plan, {"required_files": []}, ws)
    assert isinstance(errs, list) and errs
    assert any(expected in e for e in errs), errs


def test_p5_check_plan_unhashable_ids_and_mixed_ids_no_crash(tmp_path):
    ws = tmp_path / "ws"
    (ws / "a.py").parent.mkdir(parents=True, exist_ok=True)
    (ws / "a.py").write_text("a = 1\n", encoding="utf-8")
    unhash = {"invariants": ["I"], "phases": [
        {"id": [], "files": ["a.py"]},
        {"id": {"nested": 1}, "files": ["a.py"]},
        {"id": 1, "files": ["a.py"]},
    ]}
    errs = lt.check_plan(unhash, {"required_files": ["a.py"]}, ws)
    assert any("phase id must be int or string" in e for e in errs)
    assert not any("plan does not touch required file" in e for e in errs)

    mixed = {"invariants": ["I"], "phases": [
        {"id": 1, "files": ["a.py"]},
        {"id": "2", "files": ["a.py"]},
        {"id": 3, "files": ["a.py"]},
    ]}
    merrs = lt.check_plan(mixed, {"required_files": ["a.py"]}, ws)
    assert "phase ids must all be int or all be string" in merrs


@pytest.mark.parametrize(
    "raw_plan",
    ["not-a-dict", [], 7, None],
    ids=["string", "list", "int", "none"],
)
def test_p5_model_run_plan_non_dict_rejected_as_failure(monkeypatch, tmp_path,
                                                       raw_plan):
    args, task, task_dir, _ = _attempt_setup(tmp_path, monkeypatch)
    _passing_gates(monkeypatch)
    monkeypatch.setattr(lm, "run", lambda *a, **k: {"plan": raw_plan, "calls": []})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["plan_valid"] is False
    assert res["plan_errors"]
    assert res["model_error"]
    assert res["ok"] is False
    assert res["outcome"] == "failed"


def test_p5_model_run_error_field_recorded_not_ignored(monkeypatch, tmp_path):
    args, task, task_dir, out = _attempt_setup(tmp_path, monkeypatch)
    _passing_gates(monkeypatch)
    monkeypatch.setattr(lm, "run", lambda *a, **k: {
        "error": "plan JSON unparsable", "plan": None, "calls": []})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["model"]["error"] == "plan JSON unparsable"
    assert res["model_error"] == "plan JSON unparsable"
    assert res["plan_valid"] is False
    assert res["ok"] is False
    assert res["outcome"] == "failed"
    assert out.exists()

    # Even if a superficially valid plan accompanies the error, the model
    # failure must not be turned into success.
    sub = tmp_path / "sub"
    sub.mkdir()
    args2, task2, task_dir2, _ = _attempt_setup(sub, monkeypatch)
    _passing_gates(monkeypatch)
    monkeypatch.setattr(lm, "run", lambda *a, **k: {
        "error": "decode cut off", "plan": _valid_model_plan(), "calls": []})
    res2 = lt._run_attempt(args2, task2, task_dir2, "", None, None, None, 0, 1)
    assert res2["plan_valid"] is True
    assert res2["model_error"] == "decode cut off"
    assert res2["ok"] is False
    assert res2["outcome"] == "failed"


def test_p5_model_run_raises_structured_failure_not_crash(monkeypatch, tmp_path):
    args, task, task_dir, _ = _attempt_setup(tmp_path, monkeypatch)
    _passing_gates(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("model server exploded")

    monkeypatch.setattr(lm, "run", boom)
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert "model server exploded" in res["model_error"]
    assert "model server exploded" in res["model"]["error"]
    assert res["plan_valid"] is False
    assert res["ok"] is False
    assert res["outcome"] == "failed"


@pytest.mark.parametrize("ret", [None, "bad", [1, 2], 3],
                         ids=["none", "string", "list", "int"])
def test_p5_model_run_non_dict_result_no_crash(monkeypatch, tmp_path, ret):
    args, task, task_dir, _ = _attempt_setup(tmp_path, monkeypatch)
    _passing_gates(monkeypatch)
    monkeypatch.setattr(lm, "run", lambda *a, **k: ret)
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert "non-object" in res["model_error"]
    assert res["plan_valid"] is False
    assert res["ok"] is False
    assert res["outcome"] == "failed"


def test_p5_model_invalid_plan_marks_failure_and_valid_control_passes(monkeypatch,
                                                                     tmp_path):
    args, task, task_dir, _ = _attempt_setup(tmp_path, monkeypatch)
    _passing_gates(monkeypatch)
    bad_plan = {"phases": [{"id": 1, "files": ["whack26/research/x.py"]}],
                "invariants": []}
    monkeypatch.setattr(lm, "run", lambda *a, **k: {
        "plan": bad_plan, "calls": []})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["plan_valid"] is False
    assert res["plan_errors"]
    assert "invalid model plan" in res["model_error"]
    assert res["ok"] is False
    assert res["outcome"] == "failed"

    sub = tmp_path / "valid"
    sub.mkdir()
    args2, task2, task_dir2, _ = _attempt_setup(sub, monkeypatch)
    _passing_gates(monkeypatch)
    monkeypatch.setattr(lm, "run", lambda *a, **k: {
        "plan": _valid_model_plan(), "calls": []})
    res2 = lt._run_attempt(args2, task2, task_dir2, "", None, None, None, 0, 1)
    assert res2["plan_valid"] is True
    assert res2["plan_errors"] == []
    assert "model_error" not in res2
    assert res2["ok"] is True
    assert res2["outcome"] == "success_unverified"


def test_p5_ta_run_raises_recorded_for_two_agent_and_design(monkeypatch, tmp_path):
    for protocol, sub_name in (("two-agent", "two"), ("design", "design")):
        sub = tmp_path / sub_name
        sub.mkdir()
        args, task, task_dir, _ = _attempt_setup(
            sub, monkeypatch, protocol=protocol)
        _passing_gates(monkeypatch)

        def boom(*a, **k):
            raise RuntimeError("two-agent planner crashed")

        monkeypatch.setattr(ta, "run", boom)
        res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
        assert "two-agent planner crashed" in res["model_error"]
        assert "two-agent planner crashed" in res["two_agent"]["error"]
        assert res["ok"] is False
        assert res["outcome"] == "failed"


@pytest.mark.parametrize("ret", [None, "bad", [1]],
                         ids=["none", "string", "list"])
def test_p5_ta_run_non_dict_result_no_crash(monkeypatch, tmp_path, ret):
    args, task, task_dir, _ = _attempt_setup(
        tmp_path, monkeypatch, protocol="two-agent")
    _passing_gates(monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: ret)
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert "non-object" in res["model_error"]
    assert res["plan_valid"] is False
    assert res["ok"] is False
    assert res["outcome"] == "failed"


def test_p5_two_agent_plan_non_dict_and_error_ignored_fixed(monkeypatch, tmp_path):
    args, task, task_dir, _ = _attempt_setup(
        tmp_path, monkeypatch, protocol="two-agent")
    _passing_gates(monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "plan": "not-a-dict", "calls": []})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert "model plan is not an object" in res["model_error"]
    assert res["plan_valid"] is False
    assert res["ok"] is False
    assert res["outcome"] == "failed"

    sub = tmp_path / "err"
    sub.mkdir()
    args2, task2, task_dir2, _ = _attempt_setup(
        sub, monkeypatch, protocol="two-agent")
    _passing_gates(monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "error": "executor model failed", "plan": _valid_model_plan(),
        "calls": []})
    res2 = lt._run_attempt(args2, task2, task_dir2, "", None, None, None, 0, 1)
    assert res2["model_error"] == "executor model failed"
    assert res2["plan_valid"] is True
    assert res2["ok"] is False
    assert res2["outcome"] == "failed"


def test_p5_design_malformed_status_and_questions_no_crash(monkeypatch, tmp_path):
    args, task, task_dir, _ = _attempt_setup(
        tmp_path, monkeypatch, protocol="design")
    _passing_gates(monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "design": "not-a-dict", "plan": _valid_model_plan(), "calls": []})
    res = lt._run_attempt(args, task, task_dir, "", None, None, None, 0, 1)
    assert res["design_failed"] is True
    assert res["ok"] is False
    assert res["outcome"] == "failed"

    sub = tmp_path / "questions"
    sub.mkdir()
    args2, task2, task_dir2, out2 = _attempt_setup(
        sub, monkeypatch, protocol="design")
    _passing_gates(monkeypatch)
    monkeypatch.setattr(ta, "run", lambda *a, **k: {
        "design": {
            "status": "needs_clarification",
            "questions": [
                "not-a-question",
                {"id": "Q1", "text": "Which behavior?", "why": "ambiguous",
                 "options": None},
            ],
        },
        "plan": None, "calls": []})
    res2 = lt._run_attempt(args2, task2, task_dir2, "", None, None, None, 0, 1)
    assert res2["design_status"] == "needs_clarification"
    assert res2["needs_clarification"] is True
    assert res2["design_failed"] is False
    assert [q["id"] for q in res2["clarification_questions"]] == ["Q1"]
    qf = Path(res2["questions_file"])
    assert qf.exists()
    tpl = json.loads(qf.read_text(encoding="utf-8"))
    assert tpl["clarifications"][0]["id"] == "Q1"
    assert tpl["clarifications"][0]["options"] == []
    assert res2["ok"] is False
    assert res2["outcome"] == "needs_clarification"
    assert out2.exists()
