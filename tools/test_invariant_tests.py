"""CPU-only tests for tools/invariant_tests.py (no GPU, no harness).

Run: python -m pytest tools/test_invariant_tests.py -q
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import invariant_tests as it


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


GOOD_CODE = (
    "from mypkg.core import add\n\n\n"
    "def test_add_returns_sum():\n"
    "    assert add(2, 3) == 5\n"
    "    assert add(-1, 1) == 0\n"
)
GOOD_MUTATION = {
    "description": "subtract instead of add",
    "edits": [{"path": "mypkg/core.py", "find": "return a + b",
               "replace": "return a - b"}],
}
GOOD = {"test_name": "test_add_returns_sum", "code": GOOD_CODE,
        "mutations": [GOOD_MUTATION]}
WEAK = {
    "test_name": "test_add_weak",
    "code": ("from mypkg.core import add\n\n\n"
             "def test_add_weak():\n    assert add(2, 3) is not None\n"),
    "mutations": [GOOD_MUTATION],
}
MULTI = {
    "tests": [
        {"name": "test_add_weak", "kind": "positive",
         "code": ("from mypkg.core import add\n\n\n"
                  "def test_add_weak():\n    assert add(2, 3) is not None\n")},
        {"name": "test_add_sum", "kind": "positive", "code": GOOD_CODE},
        {"name": "test_add_negative", "kind": "negative",
         "code": ("import pytest\nfrom mypkg.core import add\n\n\n"
                  "def test_add_negative():\n"
                  "    with pytest.raises(TypeError):\n"
                  "        add('a', 1)\n")},
    ],
    "mutations": [GOOD_MUTATION],
}
TWO_MUTS = {
    "tests": [{"name": "test_add_sum", "kind": "positive", "code": GOOD_CODE}],
    "mutations": [
        GOOD_MUTATION,
        {"description": "behavior-preserving edit (comment)",
         "edits": [{"path": "mypkg/core.py", "find": "return a + b",
                    "replace": "return a + b  # unchanged behavior"}]},
    ],
}
BROKEN_MUT = {
    "tests": [{"name": "test_add_sum", "kind": "positive", "code": GOOD_CODE}],
    "mutations": [{"description": "syntax error",
                   "edits": [{"path": "mypkg/core.py", "find": "return a + b",
                              "replace": "return a +"}]}],
}


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


# --------------------------------------------------------------------------
# normalization / parsing
# --------------------------------------------------------------------------
def test_normalize_mixed_forms_and_duplicate_ids():
    invs = it.normalize_invariants([
        "no network at import time",
        {"id": "I1", "statement": "duplicate names raise", "covers": ["R1"]},
        {"text": ""},  # dropped
        {"id": "I2", "text": "cache rows are namespaced", "target": "whack26.research.cache:ResearchCache.get"},
    ])
    assert [x["id"] for x in invs] == ["I1", "I1_2", "I2"]
    assert invs[1]["covers"] == ["R1"]
    assert invs[2]["statement"] == "cache rows are namespaced"


def test_json_obj_lenient_repairs_truncation():
    truncated = '{"phases": [{"id": 1, "goal": "x"}], "invariants": ["a", "b'
    obj = it.json_obj_lenient(truncated)
    assert isinstance(obj, dict)
    assert obj["phases"] == [{"id": 1, "goal": "x"}]


def test_json_obj_lenient_accepts_fenced_json_with_braces_in_strings():
    raw = (
        "```json\n"
        '{"tests": [{"name": "test_braces", "kind": "property", '
        '"code": "def test_braces():\\n    text = {\\\"a\\\": 1}\\n'
        '    assert \\\"}\\\" in text"}]}\n'
        "```"
    )
    obj = it.json_obj_lenient(raw)
    assert isinstance(obj, dict)
    assert len(obj["tests"]) == 1
    parsed = it.parse_generation(raw)
    assert parsed and len(parsed["tests"]) == 1
    assert "assert" in parsed["tests"][0]["code"]


def test_parse_generation_normalizes_old_and_new_shapes():
    old = it.parse_generation(json.dumps(GOOD))
    assert len(old["tests"]) == 1 and old["tests"][0]["kind"] == "positive"
    new = it.parse_generation(json.dumps(MULTI))
    assert len(new["tests"]) == 3
    assert {t["kind"] for t in new["tests"]} == {"positive", "negative"}


# --------------------------------------------------------------------------
# static guards
# --------------------------------------------------------------------------
def test_ast_guard_accepts_real_test():
    assert it.ast_problems(GOOD_CODE) == []


def test_ast_guard_flags_tautology():
    probs = it.ast_problems("def test_x():\n    assert True\n")
    assert any("tautology" in p for p in probs)


def test_ast_guard_flags_network_import():
    probs = it.ast_problems(
        "import requests\n\ndef test_x():\n    assert requests is not None\n")
    assert any("network import" in p for p in probs)


def test_ast_guard_flags_missing_assert_and_double_function():
    probs = it.ast_problems(
        "def test_x():\n    x = 1\n\ndef test_y():\n    y = 2\n")
    assert any("no assert" in p for p in probs)
    probs2 = it.ast_problems("def helper():\n    assert 1 == 1\n")
    assert any("at least one test_" in p for p in probs2)


# --------------------------------------------------------------------------
# path safety
# --------------------------------------------------------------------------
def test_apply_edits_rejects_traversal(tmp_path):
    ws = _ws(tmp_path)
    originals = it.apply_edits(ws, [{"path": "../outside.py", "find": "x", "replace": "y"}])
    assert originals is None


# --------------------------------------------------------------------------
# generation parallelism
# --------------------------------------------------------------------------
def test_generation_runs_in_parallel(tmp_path):
    ws = _ws(tmp_path)
    active = {"now": 0, "max": 0}
    lock = threading.Lock()

    def chat(msgs, n):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        time.sleep(0.15)
        with lock:
            active["now"] -= 1
        return {"content": json.dumps(GOOD), "timings": {}}

    invs = it.normalize_invariants([f"invariant {i}" for i in range(6)])
    t0 = time.time()
    out = it.generate_tests(chat, invs, ws, fanout=6)
    wall = time.time() - t0
    assert len(out) == 6
    assert active["max"] >= 2, "requests were serialized"
    assert wall < 6 * 0.15, "wall time is not better than serial"


# --------------------------------------------------------------------------
# validation verdicts
# --------------------------------------------------------------------------
def test_validate_enforced_when_mutation_is_caught(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["add returns the sum of its inputs"])
    gen = it.generate_tests(_chat(GOOD), invs, ws)
    results = it.validate_generated(gen, ws)
    assert results[0]["verdict"] == "enforced", results[0]
    assert results[0]["mutation_score"] == 1.0
    assert results[0]["mutations"][0]["caught"] is True


def test_validate_weak_when_mutation_not_caught(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["add returns something"])
    gen = it.generate_tests(_chat(WEAK), invs, ws)
    results = it.validate_generated(gen, ws)
    assert results[0]["verdict"] == "weak", results[0]
    assert results[0]["mutation_score"] == 0.0


def test_multi_test_union_and_negative_flag(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])
    gen = it.generate_tests(_chat(MULTI), invs, ws)
    results = it.validate_generated(gen, ws)
    r = results[0]
    assert r["verdict"] == "enforced", r
    assert r["has_negative"] is True
    assert r["mutation_score"] == 1.0
    assert len(r["tests"]) == 3


def test_two_mutants_one_caught_scores_half(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["add sums"])
    gen = it.generate_tests(_chat(TWO_MUTS), invs, ws)
    results = it.validate_generated(gen, ws, min_mutation_score=0.5)
    assert results[0]["mutation_score"] == 0.5
    assert results[0]["verdict"] == "enforced"
    results = it.validate_generated(gen, ws, min_mutation_score=0.75)
    assert results[0]["verdict"] == "weak"


def test_import_breaking_mutant_is_not_counted(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["add sums"])
    gen = it.generate_tests(_chat(BROKEN_MUT), invs, ws)
    results = it.validate_generated(gen, ws)
    r = results[0]
    assert r["valid_mutants"] == 0
    assert r["verdict"] == "weak"


def test_validate_invalid_when_baseline_fails(tmp_path):
    ws = _ws(tmp_path)
    bad = {"test_name": "test_bad",
           "code": "from mypkg.core import nope\n\ndef test_bad():\n    assert nope()\n",
           "mutations": []}
    invs = it.normalize_invariants(["something"])
    gen = it.generate_tests(_chat(bad), invs, ws)
    results = it.validate_generated(gen, ws)
    assert results[0]["verdict"] == "invalid"
    assert results[0]["tests"][0]["baseline"]["ok"] is False


def test_validate_no_test_when_unparseable(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["something"])
    gen = it.generate_tests(
        lambda m, n: {"content": "sorry, no json here", "timings": {}}, invs, ws)
    results = it.validate_generated(gen, ws)
    assert results[0]["verdict"] == "no_test"


# --------------------------------------------------------------------------
# target coverage
# --------------------------------------------------------------------------
def test_target_file_mapping(tmp_path):
    ws = _ws(tmp_path)
    inv = {"target": "mypkg.core:add"}
    assert it.target_files(inv, ws) == [ws / "mypkg" / "core.py"]
    assert it.target_files({"target": "mypkg/core.py"}, ws) == [ws / "mypkg" / "core.py"]
    assert it.target_files({"target": ""}, ws) == []


def test_coverage_measures_target(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])
    gen = it.generate_tests(_chat(MULTI), invs, ws)
    results = it.validate_generated(gen, ws, coverage=True)
    cov = results[0]["coverage"]
    assert cov is not None, results[0]
    assert cov["target_reached"] is True
    assert cov["files"]["mypkg/core.py"]["covered"] >= 2
    assert cov["ratio"] is not None and cov["ratio"] > 0


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def test_build_report_summary(tmp_path):
    ws = _ws(tmp_path)
    invs = ["add returns the sum of its inputs", "add returns something"]
    payloads = {"add returns the sum of its inputs": GOOD,
                "add returns something": WEAK}

    def chat(msgs, n):
        stmt = next(k for k in payloads if k in msgs[1]["content"])
        return {"content": json.dumps(payloads[stmt]),
                "timings": {"predicted_n": 5, "prompt_n": 100}}

    report = it.build_report(chat, invs, ws, fanout=2)
    assert report["summary"]["n"] == 2
    assert report["summary"].get("enforced") == 1
    assert report["summary"].get("weak") == 1
    assert report["aggregate_predicted_tokens"] == 10

# --------------------------------------------------------------------------
# Layer 1 additions: pure helpers
# --------------------------------------------------------------------------
def test_coverage_of_relative_executed_paths(tmp_path):
    ws = _ws(tmp_path)
    target = ws / "mypkg" / "core.py"
    cov = it.coverage_of({"mypkg/core.py": [1, 2]}, ws, [target])
    assert cov["target_reached"] is True
    assert cov["files"]["mypkg/core.py"]["covered"] == 2
    assert cov["ratio"] == 1.0


def test_is_import_error_markers():
    assert it.is_import_error("ERROR collecting tests/test_x.py\nImportError: no")
    assert it.is_import_error("ModuleNotFoundError: No module named 'x'")
    assert not it.is_import_error("E   assert 2 == 3\n1 failed")


def test_parse_generation_preserves_sizing_metadata():
    payload = json.dumps({"tests": [{
        "name": "test_x", "kind": "property",
        "intent": "I1:clause:1",
        "covers": ["I1:clause:1", "I1:hint:boundary"],
        "group": "validation:limit",
        "code": "def test_x():\n    assert fn(1) == 1\n",
    }], "mutations": []})
    gen = it.parse_generation(payload)
    assert gen is not None
    test = gen["tests"][0]
    assert test["intent"] == "I1:clause:1"
    assert test["covers"] == ["I1:clause:1", "I1:hint:boundary"]
    assert test["group"] == "validation:limit"


def test_baseline_failure_kind_and_summary_fields():
    assert it.baseline_failure_kind({"guards": ["bad"]}) == "guard"
    assert it.baseline_failure_kind({"flaky": True}) == "flaky"
    assert it.baseline_failure_kind({
        "baseline": {"ok": False, "rc": None, "tail": "timeout after 5s"}},
    ) == "timeout"
    assert it.baseline_failure_kind({
        "baseline": {"ok": False, "rc": 1,
                     "tail": "E   assert 1 == 2\nAssertionError"}},
    ) == "assertion"
    assert it.baseline_failure_kind({
        "baseline": {"ok": False, "rc": 1,
                     "tail": "Traceback (most recent call last):\nValueError"}},
    ) == "exception"
    assert it.baseline_failure_kind({
        "baseline": {"ok": False, "rc": 1,
                     "tail": "ERROR collecting tests/test_x.py\n"
                             "parametrize row shape invalid"}},
    ) == "collection"
    assert it.baseline_failure_kind({
        "baseline": {"ok": False, "rc": 1,
                     "tail": "ModuleNotFoundError: No module named 'x'"}},
    ) == "import"
    good = {"name": "test_good", "baseline": {"ok": True}}
    bad = {"name": "test_bad",
           "baseline": {"ok": False, "rc": 1,
                        "tail": "E   assert 1 == 2\nAssertionError"}}
    summary = it.summarize([{
        "verdict": "enforced", "mutation_score": 1.0, "coverage": None,
        "has_negative": True, "tests": [good, bad],
    }])
    bt = summary["baseline_tests"]
    assert bt["total"] == 2
    assert bt["passed"] == 1
    assert bt["failed"] == 1
    assert bt["pass_ratio"] == 0.5
    assert bt["failure_kinds"] == {"assertion": 1}


def test_summarize_empty_and_mixed():
    assert it.summarize([])["n"] == 0
    mixed = [
        {"verdict": "enforced", "mutation_score": 1.0, "coverage": {"ratio": 0.5},
         "has_negative": True, "tests": []},
        {"verdict": "weak", "mutation_score": 0.0, "coverage": None,
         "has_negative": False, "tests": [{"flaky": True}]},
    ]
    s = it.summarize(mixed)
    assert s["enforced"] == 1 and s["weak"] == 1
    assert s["mean_mutation_score"] == 0.5
    assert s["mean_target_coverage"] == 0.5
    assert s["flaky_tests_excluded"] == 1


# --------------------------------------------------------------------------
# Layer 2 additions: behavioral / determinism
# --------------------------------------------------------------------------
def test_generate_retries_after_unparseable(tmp_path):
    ws = _ws(tmp_path)
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"content": "not json", "timings": {}}
        return {"content": json.dumps(GOOD), "timings": {}}

    invs = it.normalize_invariants(["x"])
    out = it.generate_tests(chat, invs, ws, retries=1)
    assert out["I1"]["generation"] is not None
    assert calls["n"] == 2


def test_fanout_equivalence(tmp_path):
    ws = _ws(tmp_path)
    payloads = {"add sums": GOOD, "add weak": WEAK}

    def chat(msgs, n):
        stmt = next(k for k in payloads if k in msgs[1]["content"])
        return {"content": json.dumps(payloads[stmt]),
                "timings": {"predicted_n": 5, "prompt_n": 50}}

    def sig(report):
        return [(x["id"], x["verdict"], x["mutation_score"]) for x in report["invariants"]]

    r1 = it.build_report(chat, ["add sums", "add weak"], ws, fanout=1)
    r4 = it.build_report(chat, ["add sums", "add weak"], ws, fanout=4)
    assert sig(r1) == sig(r4)


def test_validation_cleans_scratch(tmp_path):
    ws = _ws(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    invs = it.normalize_invariants(["add sums"])
    gen = it.generate_tests(_chat(GOOD), invs, ws)
    it.validate_generated(gen, ws, work_root=work)
    assert list(work.iterdir()) == []


def test_multi_edit_same_file_restores(tmp_path):
    ws = _ws(tmp_path)
    p = ws / "mypkg" / "core.py"
    orig = p.read_text(encoding="utf-8")
    originals = it.apply_edits(ws, [
        {"path": "mypkg/core.py", "find": "return a + b", "replace": "return a - b"},
        {"path": "mypkg/core.py", "find": "def add", "replace": "def add2"},
    ])
    assert originals is not None
    assert "return a - b" in p.read_text(encoding="utf-8")
    it.restore_edits(originals)
    assert p.read_text(encoding="utf-8") == orig


def test_http_chat_parses_response():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            ln = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(ln)
            data = json.dumps({
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "timings": {"predicted_n": 3},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.handle_request)
    th.start()
    try:
        out = it.http_chat(port, [{"role": "user", "content": "hi"}], 16)
    finally:
        th.join(timeout=10)
        srv.server_close()
    assert out["content"] == "hello"
    assert out["timings"]["predicted_n"] == 3
    assert out["finish_reason"] == "stop"
    assert out["reasoning"] == ""


def test_http_chat_sends_reasoning_budget_and_reserves_answer(monkeypatch):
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

    def fake_urlopen(req, timeout=600.0):
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp(json.dumps({
            "choices": [{"message": {"content": "{}",
                                     "reasoning_content": "thought"},
                         "finish_reason": "stop"}],
            "timings": {"predicted_n": 9},
        }).encode("utf-8"))

    monkeypatch.setattr(it.urllib.request, "urlopen", fake_urlopen)
    out = it.http_chat(
        8123, [{"role": "user", "content": "hi"}], 77, thinking=True,
        reasoning_budget_tokens=500, reasoning_budget_message="stop now")
    body = seen["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["max_tokens"] == 577
    assert body["reasoning_budget_tokens"] == 500
    assert body["reasoning_budget_message"] == "stop now"
    assert out["content"] == "{}"
    assert out["reasoning"] == "thought"
    assert out["reasoning_budget_tokens"] == 500
    assert out["request_max_tokens"] == 577


def test_http_chat_thinking_off_omits_reasoning_budget(monkeypatch):
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": "{}"},
                             "finish_reason": "stop"}],
                "timings": {},
            }).encode("utf-8")

    def fake_urlopen(req, timeout=600.0):
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setattr(it.urllib.request, "urlopen", fake_urlopen)
    it.http_chat(8123, [{"role": "user", "content": "hi"}], 77,
                 thinking=False, reasoning_budget_tokens=500,
                 reasoning_budget_message="stop now")
    body = seen["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == 77
    assert "reasoning_budget_tokens" not in body
    assert "reasoning_budget_message" not in body


def test_http_chat_reasoning_budget_env_defaults(monkeypatch):
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": "{}"},
                             "finish_reason": "stop"}],
                "timings": {},
            }).encode("utf-8")

    def fake_urlopen(req, timeout=600.0):
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setenv("INVARIANT_THINKING", "1")
    monkeypatch.setenv("INVARIANT_REASONING_BUDGET", "1200")
    monkeypatch.setenv("INVARIANT_REASONING_BUDGET_MESSAGE", "finish now")
    monkeypatch.setattr(it.urllib.request, "urlopen", fake_urlopen)
    it.http_chat(8123, [{"role": "user", "content": "hi"}], 16)
    body = seen["body"]
    assert body["max_tokens"] == 1216
    assert body["reasoning_budget_tokens"] == 1200
    assert body["reasoning_budget_message"] == "finish now"


def test_http_chat_continue_wire_format(monkeypatch):
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "id": "chatcmpl-abc",
                "message_id": "chatcmpl-abc",
                "choices": [{"message": {"content": "continued"},
                             "finish_reason": "stop"}],
                "timings": {"prompt_n": 1, "predicted_n": 2},
            }).encode("utf-8")

    def fake_urlopen(req, timeout=600.0):
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setattr(it.urllib.request, "urlopen", fake_urlopen)
    out = it.http_chat_continue(8123, "chatcmpl-abc", 4000, thinking=False)
    body = seen["body"]
    assert "messages" not in body
    assert body["previous_message_id"] == "chatcmpl-abc"
    assert body["max_tokens"] == 4000
    assert out["content"] == "continued"
    assert out["message_id"] == "chatcmpl-abc"

    monkeypatch.setenv("INVARIANT_REASONING_BUDGET", "600")
    seen.clear()
    out2 = it.http_chat_continue(8123, "chatcmpl-abc", 4000, thinking=True)
    assert seen["body"]["max_tokens"] == 4600
    assert out2["request_max_tokens"] == 4600


def test_chat_with_continuation_falls_back_when_server_state_missing():
    from harness.invariant.support.generation_chat import chat_with_continuation
    seen = []

    def chat(msgs, n):
        seen.append(("chat", [dict(m) for m in msgs], n))
        if len(seen) == 1:
            return {"content": "part1", "finish_reason": "length",
                    "message_id": "chatcmpl-1", "timings": {}}
        return {"content": " part2", "finish_reason": "stop",
                "timings": {}}

    def continue_message(mid, n):
        seen.append(("continue", mid, n))
        return {"content": "", "error": "unknown previous_message_id",
                "finish_reason": None, "timings": {}}

    chat.continue_message = continue_message
    final, meta = chat_with_continuation(
        chat, [{"role": "user", "content": "hi"}], 10,
        max_n_predict=30, extend_step=10)
    assert final["content"] == "part1 part2"
    assert final["finish_reason"] == "stop"
    assert [x[0] for x in seen] == ["chat", "continue", "chat"]
    assert meta["continuation_fallbacks"][0]["from"] == "message_id"
    assert meta["continuation_fallbacks"][0]["to"] == "transcript"
    assert "unknown previous_message_id" in \
        meta["continuation_fallbacks"][0]["error"]


def test_generate_uses_server_message_id_continuation(tmp_path):
    ws = _ws(tmp_path)
    full = json.dumps(GOOD)
    seen = []

    def chat(msgs, n):
        seen.append(("start", [dict(m) for m in msgs], n))
        return {"content": full[:18], "finish_reason": "length",
                "message_id": "chatcmpl-1", "timings": {}}

    def continue_message(message_id, n):
        seen.append(("continue", message_id, n))
        return {"content": full, "finish_reason": "stop",
                "message_id": message_id, "timings": {}}

    chat.continue_message = continue_message
    invs = it.normalize_invariants(["x"])
    out = it.generate_tests(chat, invs, ws, n_predict=1000, max_n_predict=3000)
    rec = out["I1"]
    assert rec["generation"] is not None
    assert len(seen) == 2
    assert seen[1] == ("continue", "chatcmpl-1", 2600)
    assert rec["continuations"][0]["via"] == "message_id"
    assert rec["continuation_turns"] == 1


# --------------------------------------------------------------------------
# Layer 3 additions: adversarial fixtures
# --------------------------------------------------------------------------
FLAKY = {
    "tests": [{"name": "test_flaky", "kind": "positive",
               "code": ("from pathlib import Path\n\n\n"
                        "def test_flaky():\n"
                        "    p = Path('seen.txt')\n"
                        "    assert not p.exists()\n"
                        "    p.write_text('x')\n")}],
    "mutations": [],
}


def test_flaky_test_is_excluded(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["state must not leak between runs"])
    gen = it.generate_tests(_chat(FLAKY), invs, ws)
    results = it.validate_generated(gen, ws)
    r = results[0]
    assert r["tests"][0].get("flaky") is True
    assert r["verdict"] == "invalid"


def test_identical_mutant_scores_zero(tmp_path):
    ws = _ws(tmp_path)
    same = {
        "tests": [{"name": "test_add_sum", "kind": "positive", "code": GOOD_CODE}],
        "mutations": [{"description": "no-op edit",
                       "edits": [{"path": "mypkg/core.py", "find": "return a + b",
                                  "replace": "return a + b"}]}],
    }
    invs = it.normalize_invariants(["add sums"])
    gen = it.generate_tests(_chat(same), invs, ws)
    r = it.validate_generated(gen, ws)[0]
    assert r["valid_mutants"] == 1
    assert r["mutation_score"] == 0.0
    assert r["verdict"] == "weak"


def test_report_is_json_safe(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])
    gen = it.generate_tests(_chat(MULTI), invs, ws)
    report = it.build_report(_chat(MULTI), invs, ws, fanout=2, coverage=True)
    json.dumps(report)  # must not raise
    assert report["summary"]["n"] == 1


# --------------------------------------------------------------------------
# Layer 4: meta-mutation - the suite must catch bugs in the generator
# --------------------------------------------------------------------------
META_MUTATIONS = [
    ("tautology_removed",
     'probs.append("assert on a constant (tautology)")',
     "pass",
     "tautology"),
    ("import_error_counted",
     'else "invalid" if is_import_error(r["tail"]) else "fail")',
     'else "fail")',
     "import_breaking"),
    ("caught_never_set",
     'if kind == "fail":\n                        m["caught"] = True',
     'if kind == "fail":\n                        pass',
     "enforced"),
    ("restore_skipped",
     "finally:\n                restore_edits(originals)",
     "finally:\n                pass",
     "two_mutants"),
]


@pytest.mark.parametrize("name,find,repl,selector", META_MUTATIONS)
def test_meta_suite_catches_generator_bug(tmp_path, name, find, repl, selector):
    tools_dir = Path(__file__).resolve().parent
    repo_root = tools_dir.parent
    pkg_dir = repo_root / "harness" / "invariant"
    candidates = [p for p in pkg_dir.glob("*.py")
                  if find in p.read_text(encoding="utf-8")]
    assert candidates, f"mutation anchor missing for {name}"
    # Run against an isolated copy of the facade + package so the mutation is
    # actually loaded by the copied test process.
    shutil.copy(tools_dir / "invariant_tests.py", tmp_path / "invariant_tests.py")
    (tmp_path / "harness").mkdir(parents=True, exist_ok=True)
    shutil.copy(repo_root / "harness" / "__init__.py",
                tmp_path / "harness" / "__init__.py")
    shutil.copytree(pkg_dir, tmp_path / "harness" / "invariant")
    target = tmp_path / "harness" / "invariant" / candidates[0].name
    mod = target.read_text(encoding="utf-8")
    target.write_text(mod.replace(find, repl, 1), encoding="utf-8")
    shutil.copy(Path(__file__).resolve(), tmp_path / "test_invariant_tests.py")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test_invariant_tests.py",
         "-k", selector, "-p", "no:cacheprovider"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode != 0, (
        f"generator mutation '{name}' was NOT detected by tests matching '{selector}'")

# --------------------------------------------------------------------------
# Layer 2 additions: HTTP error paths against a mock server
# --------------------------------------------------------------------------
def _mock_server(payload: bytes, status: int = 200):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            ln = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(ln)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    return srv, srv.server_address[1]


def _serve_once(fn, port):
    th = threading.Thread(target=fn)
    th.start()
    try:
        return th
    finally:
        pass


def test_http_chat_raises_on_server_error():
    srv, port = _mock_server(b"boom", status=500)
    th = threading.Thread(target=srv.handle_request)
    th.start()
    try:
        with pytest.raises(Exception):
            it.http_chat(port, [{"role": "user", "content": "hi"}], 16)
    finally:
        th.join(timeout=10)
        srv.server_close()


def test_http_chat_raises_on_invalid_json():
    srv, port = _mock_server(b"not json at all")
    th = threading.Thread(target=srv.handle_request)
    th.start()
    try:
        with pytest.raises(Exception):
            it.http_chat(port, [{"role": "user", "content": "hi"}], 16)
    finally:
        th.join(timeout=10)
        srv.server_close()


def test_http_chat_empty_choices_and_length_finish():
    payload = json.dumps({"choices": [], "timings": {}}).encode()
    srv, port = _mock_server(payload)
    th = threading.Thread(target=srv.handle_request)
    th.start()
    try:
        out = it.http_chat(port, [{"role": "user", "content": "hi"}], 16)
    finally:
        th.join(timeout=10)
        srv.server_close()
    assert out["content"] == ""
    assert out["finish_reason"] is None


def test_generate_survives_chat_exception(tmp_path):
    ws = _ws(tmp_path)

    def chat(msgs, n):
        raise ConnectionError("server down")

    invs = it.normalize_invariants(["x"])
    out = it.generate_tests(chat, invs, ws, retries=1)
    assert out["I1"]["generation"] is None
    assert "server down" in (out["I1"]["error"] or "")

def test_generate_extends_on_length_continues_partial_output(tmp_path):
    ws = _ws(tmp_path)
    calls = []
    seen = []
    full = json.dumps(GOOD)
    split = len(full) // 2

    def chat(msgs, n):
        calls.append(n)
        seen.append([dict(m) for m in msgs])
        if len(calls) == 1:
            return {"content": full[:split], "finish_reason": "length",
                    "timings": {"prompt_n": 10, "predicted_n": n}}
        return {"content": full[split:], "finish_reason": "stop",
                "timings": {"prompt_n": 20, "predicted_n": 50}}

    invs = it.normalize_invariants(["x"])
    out = it.generate_tests(chat, invs, ws, n_predict=1000, max_n_predict=3000)
    rec = out["I1"]
    assert calls == [1000, 2600]
    assert rec["generation"] is not None
    assert rec["budget_extensions"] == [{"from": 1000, "to": 2600}]
    assert rec["continuation_turns"] == 1
    assert rec["predicted_n"] == 1050
    assert len(seen) == 2
    assert len(seen[1]) == len(seen[0]) + 2
    assert seen[1][:2] == seen[0]
    assert seen[1][2]["role"] == "assistant"
    assert seen[1][2]["content"] == full[:split]
    assert seen[1][3]["role"] == "user"
    assert "Continue from the exact point" in seen[1][3]["content"]


def test_generate_continuation_dedupes_repeated_prefix(tmp_path):
    ws = _ws(tmp_path)
    full = json.dumps(GOOD)
    split = 20
    calls = []

    def chat(msgs, n):
        calls.append(n)
        if len(calls) == 1:
            return {"content": full[:split], "finish_reason": "length"}
        # Model restarts and returns the full object including the prefix.
        return {"content": full, "finish_reason": "stop"}

    invs = it.normalize_invariants(["x"])
    out = it.generate_tests(chat, invs, ws, n_predict=1000, max_n_predict=3000)
    assert out["I1"]["generation"] is not None
    assert out["I1"]["raw"].startswith(full[:split])
    assert out["I1"]["raw"].count(full[:split]) == 1

def test_hanging_test_times_out_to_invalid(tmp_path):
    ws = _ws(tmp_path)
    slow = {"tests": [{"name": "test_slow", "kind": "positive",
                       "code": ("import time\n\n\n"
                                "def test_slow():\n"
                                "    time.sleep(5)\n"
                                "    assert 1 == 1\n")}],
            "mutations": []}
    invs = it.normalize_invariants(["must not hang"])
    gen = it.generate_tests(_chat(slow), invs, ws)
    r = it.validate_generated(gen, ws, pytest_timeout=0.5)[0]
    assert r["verdict"] == "invalid"
    assert "timeout" in (r["tests"][0]["baseline"]["tail"] or "")

# --------------------------------------------------------------------------
# Gold white-box example: what a *semantically good* invariant test looks like
# --------------------------------------------------------------------------
STORE_SRC = '''\
class Store:
    """Rows carrying a source column; invalidate removes rows by source prefix."""

    def __init__(self):
        self.rows = []

    def add(self, key, source):
        self.rows.append({"key": key, "source": source})

    def sources(self):
        return sorted(r["source"] for r in self.rows)

    def invalidate(self, prefix=None):
        if prefix is None:
            deleted = len(self.rows)
            self.rows = []
            return deleted
        keep = [r for r in self.rows if not r["source"].startswith(prefix)]
        deleted = len(self.rows) - len(keep)
        self.rows = keep
        return deleted
'''

GOLD_INVARIANT = {
    "id": "G1",
    "statement": (
        "invalidate(prefix) deletes only rows whose stored source starts with the "
        "prefix, leaves every other row intact, and returns the number of deleted "
        "rows; prefix None clears all rows; repeated calls are idempotent"
    ),
    "target": "storepkg.store:Store.invalidate",
    "covers": ["R3", "R4"],
}

_GOLD_CODE = '''\
from storepkg.store import Store

DEFAULT_ROWS = [("k1", "arxiv"), ("k2", "arxiv"), ("k3", "zenodo"), ("k4", "huggingface")]


def _fresh(rows=DEFAULT_ROWS):
    s = Store()
    for key, source in rows:
        s.add(key, source)
    return s


def _reference_after(rows, prefix):
    """Independent naive semantics: rows whose source does not match survive."""
    if prefix is None:
        return []
    return [r for r in rows if not r["source"].startswith(prefix)]


def test_prefix_deletes_only_matching_rows():
    s = _fresh()
    assert s.invalidate("arxiv") == 2
    assert s.sources() == ["huggingface", "zenodo"]


def test_no_match_deletes_nothing():
    s = _fresh()
    assert s.invalidate("nope") == 0
    assert s.sources() == ["arxiv", "arxiv", "huggingface", "zenodo"]


def test_none_clears_everything():
    s = _fresh()
    assert s.invalidate() == 4
    assert s.sources() == []


def test_invalidate_is_idempotent():
    s = _fresh()
    assert s.invalidate("arxiv") == 2
    assert s.invalidate("arxiv") == 0


def test_case_sensitive_and_whitespace_sensitive():
    s = _fresh()
    assert s.invalidate("Arxiv") == 0
    assert s.invalidate(" arxiv") == 0
    assert s.invalidate("arxiv ") == 0
    assert s.sources() == ["arxiv", "arxiv", "huggingface", "zenodo"]


def test_return_type_is_plain_int():
    s = _fresh()
    n = s.invalidate("arxiv")
    assert type(n) is int


def test_empty_store():
    s = _fresh([])
    assert s.invalidate("x") == 0
    assert s.invalidate() == 0


def test_overlapping_prefix_sequence():
    s = _fresh()
    assert s.invalidate("a") == 2
    assert s.invalidate("ar") == 0
    assert s.sources() == ["huggingface", "zenodo"]


def test_prefix_matrix_property():
    prefixes = [None, "", "a", "ar", "arxiv", "arXiv", "arxiv ", "z", "zen",
                "hugging", "nope", "dataverse"]
    states = [[], [("k1", "arxiv")], [("k1", "arxiv"), ("k2", "arxiv")],
              [("k1", "arxiv"), ("k2", "zenodo"), ("k3", "huggingface"),
               ("k4", "dataverse")]]
    for rows in states:
        for prefix in prefixes:
            s = _fresh(rows)
            before = [dict(r) for r in s.rows]
            n = s.invalidate(prefix)
            after = [dict(r) for r in s.rows]
            assert type(n) is int, (rows, prefix, n)
            assert n == len(before) - len(after), (rows, prefix, n)
            assert after == _reference_after(before, prefix), (rows, prefix, after)
'''

GOLD_WHITE_BOX_TEST = {
    "tests": [{
        "name": "test_invalidate_white_box",
        "kind": "positive",
        "code": _GOLD_CODE,
    }],
    "mutations": [
        {"description": "delete every row regardless of prefix",
         "edits": [{"path": "storepkg/store.py",
                    "find": "keep = [r for r in self.rows if not r[\"source\"].startswith(prefix)]",
                    "replace": "keep = []"}]},
        {"description": "match on the key instead of the stored source",
         "edits": [{"path": "storepkg/store.py",
                    "find": "r[\"source\"].startswith(prefix)",
                    "replace": "r[\"key\"].startswith(prefix)"}]},
        {"description": "return None instead of the deleted count",
         "edits": [{"path": "storepkg/store.py",
                    "find": "self.rows = keep\n        return deleted",
                    "replace": "self.rows = keep\n        return None"}]},
        {"description": "count the deletions but keep the rows",
         "edits": [{"path": "storepkg/store.py",
                    "find": "self.rows = keep",
                    "replace": "self.rows = self.rows"}]},
        {"description": "exact source equality instead of a prefix match",
         "edits": [{"path": "storepkg/store.py",
                    "find": "r[\"source\"].startswith(prefix)",
                    "replace": "r[\"source\"] == prefix"}]},
        {"description": "case-insensitive match",
         "edits": [{"path": "storepkg/store.py",
                    "find": "r[\"source\"].startswith(prefix)",
                    "replace": "r[\"source\"].lower().startswith(prefix.lower())"}]},
        {"description": "strip whitespace from the prefix",
         "edits": [{"path": "storepkg/store.py",
                    "find": "r[\"source\"].startswith(prefix)",
                    "replace": "r[\"source\"].startswith(prefix.strip())"}]},
        {"description": "sort the surviving rows (order bug)",
         "edits": [{"path": "storepkg/store.py",
                    "find": "self.rows = keep",
                    "replace": "self.rows = sorted(keep, key=lambda r: r[\"source\"])"}]},
        {"description": "return a bool instead of the count",
         "edits": [{"path": "storepkg/store.py",
                    "find": "self.rows = keep\n        return deleted",
                    "replace": "self.rows = keep\n        return bool(deleted)"}]},
        {"description": "off-by-one count (remaining rows instead of deleted)",
         "edits": [{"path": "storepkg/store.py",
                    "find": "deleted = len(self.rows) - len(keep)",
                    "replace": "deleted = len(keep)"}]},
    ],
}


def _store_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "storews"
    (ws / "storepkg").mkdir(parents=True)
    (ws / "storepkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "storepkg" / "store.py").write_text(STORE_SRC, encoding="utf-8")
    return ws


def test_gold_white_box_example_is_enforced(tmp_path):
    ws = _store_ws(tmp_path)
    invs = it.normalize_invariants([GOLD_INVARIANT])
    gen = it.generate_tests(_chat(GOLD_WHITE_BOX_TEST), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, r["mutations"]
    assert r["valid_mutants"] >= 3
    assert all(m["caught"] for m in r["mutations"] if m["valid"])
    assert r["coverage"]["target_reached"] is True
    assert r["coverage"]["files"]["storepkg/store.py"]["ratio"] > 0.8


def test_min_valid_mutants_gate(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["add sums"])
    gen = it.generate_tests(_chat(GOOD), invs, ws)
    r1 = it.validate_generated(gen, ws)[0]
    assert r1["verdict"] == "enforced"
    r2 = it.validate_generated(gen, ws, min_valid_mutants=3)[0]
    assert r2["verdict"] == "weak"
    assert any("valid mutants" in p for p in r2["problems"])

# --------------------------------------------------------------------------
# Repair loop
# --------------------------------------------------------------------------
BAD_BASELINE = {"tests": [{"name": "test_bad", "kind": "positive",
                          "code": ("from mypkg.core import nope\n\n\n"
                                   "def test_bad():\n    assert nope()\n")}],
                "mutations": []}


def test_generate_validated_repairs_baseline_failure(tmp_path):
    ws = _ws(tmp_path)
    seen = {"repair_prompt": False}

    def chat(msgs, n):
        joined = "\n".join(m["content"] for m in msgs)
        if "PYTEST OUTPUT" in joined:
            seen["repair_prompt"] = True
            return {"content": json.dumps(GOOD), "timings": {}}
        return {"content": json.dumps(BAD_BASELINE), "timings": {}}

    invs = it.normalize_invariants(["add sums"])
    out = it.generate_validated(chat, invs, ws, fanout=1, repair_rounds=1)
    rec = out["I1"]
    assert seen["repair_prompt"] is True
    assert rec["repairs"][0]["status"] == "repaired"
    assert rec["generation"]["tests"][0]["code"] == GOOD_CODE


def test_generate_validated_no_repair_when_baseline_passes(tmp_path):
    ws = _ws(tmp_path)
    invs = it.normalize_invariants(["add sums"])
    out = it.generate_validated(_chat(GOOD), invs, ws, fanout=1, repair_rounds=1)
    assert out["I1"]["repairs"] == [{"round": 0, "status": "ok"}]

def test_repair_loop_recovers_gold_fixture(tmp_path):
    ws = tmp_path / "storews"
    (ws / "storepkg").mkdir(parents=True)
    (ws / "storepkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "storepkg" / "store.py").write_text(STORE_SRC, encoding="utf-8")
    inv = it.normalize_invariants([GOLD_INVARIANT])[0]
    broken = {"tests": [{"name": "test_broken", "kind": "positive",
                         "code": ("from storepkg.store import Store\n\n\n"
                                  "def test_broken():\n"
                                  "    s = Store()\n"
                                  "    s.add('k1', 'arxiv')\n"
                                  "    assert s.get('k1') is not None\n")}],
              "mutations": []}
    gold = {"tests": [{"name": "test_gold", "kind": "positive",
                       "code": GOLD_WHITE_BOX_TEST["tests"][0]["code"]}],
            "mutations": []}
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        payload = broken if calls["n"] == 1 else gold
        return {"content": json.dumps(payload), "timings": {}}

    out = it.generate_validated(chat, [inv], ws, fanout=1, repair_rounds=1)
    rec = out["G1"]
    assert rec["repairs"][0]["status"] == "repaired"
    work = tmp_path / "work"
    work.mkdir()
    vr = it.validate_one(
        {"invariant": inv,
         "generation": {"tests": rec["generation"]["tests"],
                        "mutations": GOLD_WHITE_BOX_TEST["mutations"]}},
        ws, work, min_valid_mutants=3)
    assert vr["verdict"] == "enforced", vr
    assert vr["mutation_score"] == 1.0

def test_validate_one_eval_fanout_matches_sequential(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                    "target": "mypkg.core:add"}])[0]
    rec = {"invariant": inv,
           "generation": {"tests": list(MULTI["tests"]),
                          "mutations": list(MULTI["mutations"])}}
    work1 = tmp_path / "work1"
    work4 = tmp_path / "work4"
    work1.mkdir(); work4.mkdir()
    r1 = it.validate_one(rec, ws, work1, min_mutation_score=0.5,
                         min_valid_mutants=1, coverage=True,
                         eval_fanout=1)
    r4 = it.validate_one(rec, ws, work4, min_mutation_score=0.5,
                         min_valid_mutants=1, coverage=True,
                         eval_fanout=4)
    assert (r1["verdict"], r1["mutation_score"], r1["valid_mutants"],
            r1["caught_mutants"], r1["baseline"]) == (
                r4["verdict"], r4["mutation_score"], r4["valid_mutants"],
                r4["caught_mutants"], r4["baseline"])
    assert (r1.get("coverage") or {}).get("ratio") == \
        (r4.get("coverage") or {}).get("ratio")


def test_repair_keeps_best_attempt(tmp_path):
    ws = _ws(tmp_path)
    calls = {"n": 0}

    def chat(msgs, n):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"content": json.dumps(BAD_BASELINE), "timings": {}}
        return {"content": json.dumps(
            {"tests": [{"name": "test_tautology", "kind": "positive",
                        "code": "def test_tautology():\n    assert True\n"}],
             "mutations": []}), "timings": {}}

    invs = it.normalize_invariants(["add sums"])
    out = it.generate_validated(chat, invs, ws, fanout=1, repair_rounds=1)
    rec = out["I1"]
    assert calls["n"] == 2
    assert rec["repairs"][0]["status"] == "repaired"
    # the guard-rejected repair must not replace the original attempt
    assert rec["generation"]["tests"][0]["code"] == BAD_BASELINE["tests"][0]["code"]

def test_generation_prompt_includes_target_source(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                   "target": "mypkg.core:add"}])[0]
    with_src = it.build_generation_prompt(inv, ws, 1, include_source=True)
    without = it.build_generation_prompt(inv, ws, 1, include_source=False)
    assert "SOURCE OF THE TARGET MODULE" in with_src[1]["content"]
    assert "return a + b" in with_src[1]["content"]
    assert "SOURCE OF THE TARGET MODULE" not in without[1]["content"]

# --------------------------------------------------------------------------
# Fixes: exemplar in prompt, guard reasons in repair tails
# --------------------------------------------------------------------------
def test_prompt_exemplar_only_when_enabled(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants([{"id": "I1", "statement": "add sums",
                                   "target": "mypkg.core:add"}])[0]
    without = it.build_generation_prompt(inv, ws, 1, include_exemplar=False)
    with_ex = it.build_generation_prompt(inv, ws, 1, include_exemplar=True)
    assert "EXAMPLE (a similar invariant" not in without[1]["content"]
    assert "EXAMPLE (a similar invariant" in with_ex[1]["content"]
    assert "Write tests of THIS depth" in with_ex[1]["content"]


def test_baseline_guard_reason_is_reported(tmp_path):
    ws = _ws(tmp_path)
    inv = it.normalize_invariants(["add sums"])[0]
    bad = [{"name": "test_no_assert", "code": "def test_no_assert():\n    x = 1\n"}]
    chk = it._baseline_pass(ws, inv, bad, tmp_path)
    assert chk["ok"] == [False]
    assert "guard rejected: no assert statements" in chk["tails"][0]
