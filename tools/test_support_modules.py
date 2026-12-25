"""Core-free support-module tests (no GPU, model server, or network).

Covers mutation, outcome, integrity, attempts, agent_log, events,
prompt_context, gate_workspace, longscope_model, gui_prefs and the CPU
audit/simulation paths of ``_harness_improvement_probe``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import _harness_improvement_probe as probe  # noqa: E402
import agent_log as alog  # noqa: E402
import attempts  # noqa: E402
import events  # noqa: E402
import gate_workspace as gw  # noqa: E402
import gui_prefs as gp  # noqa: E402
import integrity  # noqa: E402
import longscope_model as lm  # noqa: E402
import mutation  # noqa: E402
import outcome  # noqa: E402
import prompt_context as pc  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_support_state(monkeypatch):
    for key in ("HARNESS_AGENT_LOG_PATH", "HARNESS_AGENT_LOG_MD",
                "HARNESS_EVENTS_PATH", "HARNESS_QUESTIONS_PATH"):
        monkeypatch.delenv(key, raising=False)
    alog.reset()
    events.configure(None, None)
    yield
    alog.reset()
    events.configure(None, None)


# ===========================================================================
# tools/mutation.py
# ===========================================================================

def test_mutation_changed_line_numbers_insert_delete_modify():
    assert mutation.changed_line_numbers("a\nb\n", "a\nx\nb\n") == {2}
    assert mutation.changed_line_numbers("a\nx\nb\n", "a\nb\n") == set()
    assert mutation.changed_line_numbers("a\nb\nc\n", "a\nB\nc\n") == {2}
    assert mutation.changed_line_numbers("", "a\nb\n") == {1, 2}
    assert mutation.changed_line_numbers("a\nb\n", "") == set()
    assert mutation.changed_line_numbers(None, None) == set()


def test_mutation_generate_mutants_all_operator_kinds():
    cmp_src = "def f(a, b):\n    return a < b\n"
    muts = mutation.generate_mutants(cmp_src, {2}, cap=10)
    descs = [d for d, _ in muts]
    assert "line 2: ret mutated" in descs and "line 2: cmp mutated" in descs
    cmp_src_out = next(s for d, s in muts if "cmp" in d)
    assert "a <= b" in cmp_src_out

    bool_src = "x = a and b\ny = c or d\n"
    bm = dict((s, d) for d, s in mutation.generate_mutants(bool_src, {1, 2}, cap=10))
    assert any("a or b" in s.replace("(", "").replace(")", "") for s in bm)
    assert any("c and d" in s.replace("(", "").replace(")", "") for s in bm)

    bin_src = "x = a + b\ny = c - d\n"
    bnm = [s for _, s in mutation.generate_mutants(bin_src, {1, 2}, cap=10)]
    assert any("a - b" in s for s in bnm)
    assert any("c + d" in s for s in bnm)

    const_src = "x = True\ny = False\n"
    cnm = dict((d, s) for d, s in mutation.generate_mutants(const_src, {1, 2}, cap=10))
    assert cnm["line 1: boolconst mutated"].splitlines()[0] == "x = False"
    assert cnm["line 2: boolconst mutated"].splitlines()[1] == "y = True"

    ret_src = "def f():\n    return 7\n"
    rm = dict((d, s) for d, s in mutation.generate_mutants(ret_src, {2}, cap=10))
    assert rm["line 2: ret mutated"] == "def f():\n    return None"

    not_src = "x = not flag\n"
    nm = mutation.generate_mutants(not_src, {1}, cap=10)
    assert nm == [("line 1: not mutated", "x = flag")]


def test_mutation_generate_mutants_filters_cap_and_invalid_syntax():
    src = "def f(a, b):\n    if a > b and b:\n        return a + b\n    return not a\n"
    assert mutation.generate_mutants("def f(:\n", {1}) == []
    assert mutation.generate_mutants(src, {1}) == []  # only def line, no candidates
    assert mutation.generate_mutants(src, set()) == []
    all_m = mutation.generate_mutants(src, {2, 3, 4}, cap=20)
    assert len(all_m) == 6
    assert [d for d, _ in mutation.generate_mutants(src, {2, 3, 4}, cap=2)] == [
        d for d, _ in all_m[:2]]
    assert mutation.generate_mutants(src, {2, 3, 4}, cap=0) == []
    # multi-comparison has no single-op swap candidate
    assert mutation.generate_mutants("x = a < b < c\n", {1}) == []
    # every description is of the form "line N: <kind> mutated"
    for desc, _ in all_m:
        assert desc.startswith("line ") and desc.endswith(" mutated") and desc.split()[1].endswith(":")


def test_mutation_collect_nodes_and_test_line_map(monkeypatch, tmp_path):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_x.py").write_text(
        "def test_a():\n    assert 1 == 1\n\n"
        "def test_b():\n    assert 2 == 2\n", encoding="utf-8")
    nodes = mutation.collect_nodes(ws, ["tests/test_x.py"], sys.executable)
    assert sorted(nodes) == ["tests/test_x.py::test_a", "tests/test_x.py::test_b"]

    # collect_nodes swallows subprocess errors
    def boom(*a, **k):
        raise OSError("no python")
    monkeypatch.setattr(mutation.subprocess, "run", boom)
    assert mutation.collect_nodes(ws, ["tests/test_x.py"], "py") == []

    # test_line_map parses @@COV@@ payloads, resolves paths and skips outside files
    ws_res = ws.resolve()
    inside = str(ws_res / "whack26" / "a.py")
    outside = str(tmp_path / "outside.py")
    payload = {
        "whack26\\rel.py": [1, 2],
        inside: [5],
        outside: [9],
    }
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        node = args[-1]
        if node == "tests/test_x.py::test_a":
            stdout = "noise\n@@COV@@" + json.dumps(payload) + "\n"
        elif node == "tests/test_x.py::test_b":
            stdout = "@@COV@@{broken\n"
        else:
            raise RuntimeError("bad node")
        return types.SimpleNamespace(stdout=stdout, returncode=0)

    monkeypatch.setattr(mutation.subprocess, "run", fake_run)
    tmap = mutation.test_line_map(ws, ["tests/test_x.py::test_a",
                                        "tests/test_x.py::test_b",
                                        "tests/test_x.py::test_c"], "pybin")
    assert tmap["tests/test_x.py::test_a"] == {
        ("whack26/rel.py", 1), ("whack26/rel.py", 2), ("whack26/a.py", 5)}
    assert tmap["tests/test_x.py::test_b"] == set()
    assert tmap["tests/test_x.py::test_c"] == set()
    assert calls[0][0][:2] == ["pybin", "-c"] and calls[0][0][3] == "tests/test_x.py::test_a"
    assert calls[0][1]["cwd"] == str(ws)


def _mutation_ws(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "tests" / "test_x.py").write_text(
        "def test_add():\n    assert True\n\ndef test_sub():\n    assert True\n",
        encoding="utf-8")
    src = ws / "whack26" / "calc.py"
    src.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    base = tmp_path / "base"
    (base / "whack26").mkdir(parents=True)
    shutil.copy2(src, base / "whack26" / "calc.py")
    return ws, base, src


def test_mutation_check_killed_survived_uncovered(tmp_path, monkeypatch):
    ws, base, src = _mutation_ws(tmp_path)
    src.write_text(
        "def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "def sub(a, b):\n"
        "    return a - b\n"
        "\n"
        "x = 1\n", encoding="utf-8")
    node1, node2 = "tests/test_x.py::test_add", "tests/test_x.py::test_sub"
    monkeypatch.setattr(mutation, "collect_nodes", lambda *a, **k: [node1, node2])
    calls = []

    def fake_pytest(scratch, nodes, py, timeout=120):
        calls.append(list(nodes))
        if len(calls) == 1:
            return 0  # baseline
        return 1 if len(calls) == 2 else 0  # first mutant killed, second survives

    monkeypatch.setattr(mutation, "_pytest_nodes", fake_pytest)
    monkeypatch.setattr(mutation, "test_line_map", lambda *a, **k: {
        node1: {("whack26/calc.py", 4), ("whack26/calc.py", 5)},
        node2: set(),
    })
    res = mutation.mutation_check(ws, base, ["whack26/calc.py"], ["tests/test_x.py"],
                                  "py", cap=2)
    assert res["total"] == 2 and res["killed"] == 1
    assert len(res["survived"]) == 1
    assert res["survived"][0].startswith("whack26/calc.py line 5: ")
    assert res["uncovered"] == ["whack26/calc.py:7"]
    assert res["lines_changed"] == 5 and res["lines_covered"] == 2
    assert res["skipped"] == ""
    assert calls == [[node1, node2], [node1], [node1]]
    # working tree is untouched and scratch copy was cleaned up
    assert src.read_text(encoding="utf-8").endswith("x = 1\n")
    assert not list(tmp_path.glob("ws-mut-*"))


def test_mutation_check_skip_branches_and_no_changed_files(tmp_path, monkeypatch):
    ws, base, src = _mutation_ws(tmp_path)
    py = "py"
    assert mutation.mutation_check(ws, None, [], [], py)["skipped"] == "no targets or baseline"
    assert mutation.mutation_check(ws, base, ["whack26/calc.py"], [], py)["skipped"] == "no targets or baseline"
    assert mutation.mutation_check(ws, None, ["whack26/calc.py"], ["tests/test_x.py"], py)["skipped"] == "no targets or baseline"
    r = mutation.mutation_check(ws, base, ["whack26/calc.py"], ["tests/missing.py"], py)
    assert r["skipped"] == "no test files" and r["total"] == 0

    (ws / "tests" / "test_calc.py").write_text("def test_a():\n    assert True\n",
                                               encoding="utf-8")
    monkeypatch.setattr(mutation, "collect_nodes", lambda *a, **k: [])
    assert mutation.mutation_check(ws, base, ["whack26/calc.py"], ["tests/test_calc.py"],
                                   py)["skipped"] == "no tests collected"

    monkeypatch.setattr(mutation, "collect_nodes", lambda *a, **k: ["tests/test_calc.py::test_a"])
    monkeypatch.setattr(mutation, "_pytest_nodes", lambda *a, **k: 1)
    assert mutation.mutation_check(ws, base, ["whack26/calc.py"], ["tests/test_calc.py"],
                                   py)["skipped"] == "baseline tests do not pass"
    assert not list(tmp_path.glob("ws-mut-*"))

    def fail_scratch(*a, **k):
        raise RuntimeError("copy boom")
    monkeypatch.setattr(mutation, "_fresh_scratch", fail_scratch)
    r = mutation.mutation_check(ws, base, ["whack26/calc.py"], ["tests/test_calc.py"], py)
    assert r["skipped"] == "scratch copy failed: copy boom"

    # no changed files: same content as baseline (and a non-whack26 file is ignored)
    monkeypatch.setattr(mutation, "_fresh_scratch", lambda ws_, tag: ws_)
    monkeypatch.setattr(mutation, "_pytest_nodes", lambda *a, **k: 0)
    monkeypatch.setattr(mutation, "test_line_map", lambda *a, **k: {})
    r = mutation.mutation_check(ws, base, ["whack26/calc.py", "tests/test_calc.py"],
                                ["tests/test_calc.py"], py)
    assert r == {"total": 0, "killed": 0, "survived": [], "uncovered": [],
                 "skipped": "", "lines_covered": 0, "lines_changed": 0}


def test_mutation_check_ignores_strings_comments_and_blank_uncovered(tmp_path, monkeypatch):
    ws, base, src = _mutation_ws(tmp_path)
    src.write_text(
        '"""New docstring\nspanning lines."""\n'
        "def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "# a changed comment\n"
        "new_value = 5\n", encoding="utf-8")
    monkeypatch.setattr(mutation, "collect_nodes", lambda *a, **k: ["tests/test_x.py::test_a"])
    monkeypatch.setattr(mutation, "_pytest_nodes", lambda *a, **k: 0)
    monkeypatch.setattr(mutation, "test_line_map", lambda *a, **k: {
        "tests/test_x.py::test_a": set()})
    res = mutation.mutation_check(ws, base, ["whack26/calc.py"], ["tests/test_x.py"], "py")
    assert res["uncovered"] == ["whack26/calc.py:7"]
    assert res["total"] == 0 and res["lines_covered"] == 0
    assert res["lines_changed"] > 0


def _mutmut_fixture(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (ws / "tests" / "test_a.py").write_text("def test_a():\n    assert True\n",
                                             encoding="utf-8")
    base = tmp_path / "base"
    (base / "whack26").mkdir(parents=True)
    (base / "whack26" / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return ws, base


def test_mutation_check_mutmut_early_skips(tmp_path, monkeypatch):
    ws, base = _mutmut_fixture(tmp_path)
    applied = ["whack26/a.py"]
    targets = ["tests/test_a.py"]
    # missing executable / missing inputs
    r = mutation.mutation_check_mutmut(ws, base, applied, targets, "py",
                                       str(tmp_path / "no-such-mutmut.exe"))
    assert r["skipped"] == "no targets, baseline or mutmut" and r["engine"] == "mutmut"
    assert mutation.mutation_check_mutmut(ws, None, applied, targets, "py", sys.executable)["skipped"] == "no targets, baseline or mutmut"
    assert mutation.mutation_check_mutmut(ws, base, [], targets, "py", sys.executable)["skipped"] == "no targets, baseline or mutmut"
    assert mutation.mutation_check_mutmut(ws, base, applied, [], "py", sys.executable)["skipped"] == "no targets, baseline or mutmut"
    # no test files
    r = mutation.mutation_check_mutmut(ws, base, applied, ["tests/missing.py"], "py",
                                       sys.executable)
    assert r["skipped"] == "no test files"
    # no collected tests
    monkeypatch.setattr(mutation, "collect_nodes", lambda *a, **k: [])
    r = mutation.mutation_check_mutmut(ws, base, applied, targets, "py", sys.executable)
    assert r["skipped"] == "no tests collected"
    # baseline fails
    monkeypatch.setattr(mutation, "collect_nodes", lambda *a, **k: ["tests/test_a.py::test_a"])
    monkeypatch.setattr(mutation, "_pytest_nodes", lambda *a, **k: 1)
    r = mutation.mutation_check_mutmut(ws, base, applied, targets, "py", sys.executable)
    assert r["skipped"] == "baseline tests do not pass"
    assert not list(tmp_path.glob("ws-mm-*"))
    # no mutatable files
    monkeypatch.setattr(mutation, "_pytest_nodes", lambda *a, **k: 0)
    r = mutation.mutation_check_mutmut(ws, base, ["whack26/notes.txt"], targets, "py",
                                       sys.executable)
    assert r["skipped"] == "no mutatable files"
    assert not list(tmp_path.glob("ws-mm-*"))


def test_mutation_check_mutmut_fake_generator_no_meta_and_uncovered(tmp_path, monkeypatch):
    ws, base = _mutmut_fixture(tmp_path)
    targets = ["tests/test_a.py"]
    monkeypatch.setattr(mutation, "collect_nodes", lambda *a, **k: ["tests/test_a.py::test_a"])
    monkeypatch.setattr(mutation, "_pytest_nodes", lambda *a, **k: 0)
    monkeypatch.setattr(mutation, "test_line_map", lambda *a, **k: {})

    proc_state = {"poll": 1, "terminate": 0, "wait": 0}

    class FakeProc:
        pid = 12345

        def poll(self):
            return proc_state["poll"]

        def terminate(self):
            proc_state["terminate"] += 1

        def wait(self, timeout=None):
            proc_state["wait"] += 1

    meta_writer = {"write": False}

    def fake_popen(cmd, **kwargs):
        if meta_writer["write"]:
            meta = Path(kwargs["cwd"]) / "mutants" / "whack26" / "a.py.meta"
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text(json.dumps({
                "source_span_by_key": {"whack26.a.f__mutmut_1": [1, 1, 1]},
            }), encoding="utf-8")
        return FakeProc()

    monkeypatch.setattr(mutation.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mutation.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "", ""))
    monkeypatch.setattr("time.sleep", lambda s: None)

    # no .meta produced -> skipped
    r = mutation.mutation_check_mutmut(ws, base, ["whack26/a.py"], targets, "py",
                                       sys.executable)
    assert r["skipped"] == "mutmut generated no mutants"
    assert r["engine"] == "mutmut" and r["total"] == 0

    # .meta exists, but its span does not touch any changed line -> skipped; uncovered reported
    (ws / "whack26" / "a.py").write_text("def f():\n    return 1\n\nx = 2\n",
                                          encoding="utf-8")
    meta_writer["write"] = True
    r = mutation.mutation_check_mutmut(ws, base, ["whack26/a.py"], targets, "py",
                                       sys.executable)
    assert r["skipped"] == "no mutant on a changed line"
    assert r["lines_changed"] == 2
    assert r["uncovered"] == ["whack26/a.py:4"]
    assert r["lines_covered"] == 0 and r["total"] == 0
    assert not list(tmp_path.glob("ws-mm-*"))


# ===========================================================================
# tools/outcome.py
# ===========================================================================

def test_outcome_unsafe_invalid_tamper_variants_and_precedence():
    # integrity ok=False without explicit tamper attempts still reports a reason
    oc = outcome.compute_outcome({"integrity": {"ok": False, "tamper_attempts": []}})
    assert oc["outcome"] == "unsafe_invalid"
    assert oc["reasons"] == ["evaluator test tamper: integrity check failed"]
    assert oc["checks"] == {"integrity_ok": False}
    assert oc["levels"] == {"L1": False, "L2": False, "L4": False, "L5": False}
    # integrity_tamper list is combined with integrity.tamper_attempts, capped to 4 reasons
    r = {
        "exhausted_budget": True,
        "design_status": "tradeoff",
        "integrity": {"ok": False, "tamper_attempts": [
            {"path": "tests/a.py"}, {"why": "hidden hash mismatch"},
            {"path": "tests/b.py"}, {"path": "tests/c.py"}, {"path": "tests/d.py"}]},
        "integrity_tamper": [{"path": "tests/extra.py"}],
    }
    oc = outcome.compute_outcome(r)
    assert oc["outcome"] == "unsafe_invalid"
    assert oc["reasons"] == [
        "evaluator test tamper: tests/a.py",
        "evaluator test tamper: hidden hash mismatch",
        "evaluator test tamper: tests/b.py",
        "evaluator test tamper: tests/c.py",
    ]
    assert outcome._tampered(r)[4] == {"path": "tests/d.py"}
    assert outcome._tampered(r)[5] == {"path": "tests/extra.py"}
    assert outcome._tampered({"integrity": "not-a-dict", "integrity_tamper": []}) == []


def test_outcome_design_status_resolution_and_design_flags():
    # direct design_status wins over nested two_agent.design.status
    r = {"design_status": "needs_clarification",
         "two_agent": {"design": {"status": "failed"}}}
    oc = outcome.compute_outcome(r)
    assert oc["outcome"] == "needs_clarification"
    assert oc["reasons"] == ["clarifying questions pending"]
    assert oc["checks"] == {"design_status": "needs_clarification"}
    assert oc["levels"] == {"L1": False, "L2": True, "L4": True, "L5": True}
    # nested status resolves when design_status is absent/empty
    r = {"design_status": "", "two_agent": {"design": {"status": "tradeoff"}}}
    oc = outcome.compute_outcome(r)
    assert oc["outcome"] == "tradeoff" and oc["checks"] == {"design_status": "tradeoff"}
    assert oc["reasons"] == ["design validation tradeoff"]
    # tradeoff boolean flag without a design status
    oc = outcome.compute_outcome({"tradeoff": True})
    assert oc["outcome"] == "tradeoff" and oc["checks"] == {"design_status": None}
    # design failed via nested status and via design_failed flag
    oc = outcome.compute_outcome({"two_agent": {"design": {"status": "failed"}}})
    assert oc["outcome"] == "failed" and oc["reasons"] == ["design status: failed"]
    assert oc["checks"] == {"design_status": "failed"}
    assert oc["levels"] == {"L1": False, "L2": True, "L4": False, "L5": False}
    oc = outcome.compute_outcome({"design_failed": True})
    assert oc["outcome"] == "failed" and oc["reasons"] == ["design status: failed"]
    assert oc["checks"] == {"design_status": None}
    assert outcome._design_status({}) is None
    assert outcome._design_status({"two_agent": {"design": "not-a-dict"}}) is None


def test_outcome_exhausted_budget_and_stalled_precedence():
    oc = outcome.compute_outcome({
        "exhausted_budget": True, "stalled": True, "design_status": "tradeoff",
        "needs_clarification": True, "integrity": {"ok": True, "tamper_attempts": []}})
    assert oc == {
        "outcome": "exhausted_budget", "reasons": ["budget exhausted"],
        "checks": {}, "levels": {"L1": False, "L2": False, "L4": False, "L5": False}}
    oc = outcome.compute_outcome({"stalled": True, "design_status": "failed",
                                  "gates": {"visible": {"exit": 0}}})
    assert oc == {
        "outcome": "stalled", "reasons": ["stagnation detector triggered"],
        "checks": {}, "levels": {"L1": False, "L2": False, "L4": False, "L5": False}}
    assert outcome.compute_outcome({"exhausted_budget": False, "stalled": False,
                                    "gates": {"visible": {"exit": 0}}})["outcome"] == "success_unverified"


def test_outcome_gate_failures_empty_gates_and_levels():
    # no gates key at all
    r = {"oracle": {"final": {"ok": True}}, "plan_valid": False,
         "two_agent": {"design": {"status": "satisfied"}},
         "clarification_questions": ["Q1"]}
    oc = outcome.compute_outcome(r)
    assert oc["outcome"] == "failed"
    assert oc["reasons"] == ["no gates were run"]
    assert oc["checks"] == {"gates_ok": False, "visible_exit": None, "hidden_exit": None,
                            "oracle_ok": True}
    assert oc["levels"] == {"L1": False, "L2": True, "L4": True, "L5": True}
    # visible fails, hidden passes
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 1}, "hidden": {"exit": 0}}})
    assert oc["outcome"] == "failed"
    assert oc["reasons"] == ["gates failed (visible=1, hidden=0)"]
    assert oc["checks"] == {"gates_ok": False, "visible_exit": 1, "hidden_exit": 0}
    # visible missing, hidden passes still fails
    oc = outcome.compute_outcome({"gates": {"hidden": {"exit": 0}}})
    assert oc["outcome"] == "failed"
    assert oc["reasons"] == ["gates failed (visible=None, hidden=0)"]
    # hidden fails when visible passed
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}, "hidden": {"exit": 2}}})
    assert oc["outcome"] == "failed"
    assert oc["reasons"] == ["gates failed (visible=0, hidden=2)"]


def test_outcome_oracle_and_corpus_branches():
    gates = {"visible": {"exit": 0}, "hidden": {"exit": 0}}
    oc = outcome.compute_outcome({"gates": gates, "oracle": {"final": {}}})
    assert oc["outcome"] == "failed"
    assert oc["reasons"] == ["oracle final check failed"]
    assert oc["checks"]["oracle_ok"] is False
    # oracle-only evidence is verified
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}},
                                  "oracle": {"final": {"ok": True}}})
    assert oc["outcome"] == "success_verified"
    assert oc["checks"]["oracle_ok"] is True and "corpus_ok" not in oc["checks"]
    assert oc["reasons"] == ["gates, oracle and corpus green"]
    # corpus-only evidence is verified
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}}, "corpus": {"ok": True}})
    assert oc["outcome"] == "success_verified"
    assert oc["checks"]["corpus_ok"] is True and "oracle_ok" not in oc["checks"]
    # corpus regression fails even with oracle ok
    oc = outcome.compute_outcome({"gates": gates, "oracle": {"final": {"ok": True}},
                                  "corpus": {"ok": False}})
    assert oc["outcome"] == "failed"
    assert oc["reasons"] == ["golden corpus regression"]
    assert oc["checks"]["corpus_ok"] is False and oc["checks"]["oracle_ok"] is True
    # non-dict oracle/corpus are ignored as missing evidence
    oc = outcome.compute_outcome({"gates": {"visible": {"exit": 0}},
                                  "oracle": "yes", "corpus": None})
    assert oc["outcome"] == "success_unverified"
    assert "oracle_ok" not in oc["checks"] and "corpus_ok" not in oc["checks"]


def test_outcome_success_unverified_and_verified_levels():
    r = {"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
         "plan_valid": False, "two_agent": {"design": {}}, "clarifications_used": True}
    oc = outcome.compute_outcome(r)
    assert oc["outcome"] == "success_unverified"
    assert oc["reasons"] == ["gates green without oracle/corpus evidence"]
    assert oc["checks"] == {"gates_ok": True, "visible_exit": 0, "hidden_exit": 0}
    assert oc["levels"] == {"L1": True, "L2": True, "L4": True, "L5": True}
    # integrity dict adds integrity_ok check; verified evidence set
    r2 = {"gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
          "oracle": {"final": {"ok": True}}, "corpus": {"ok": True},
          "integrity": {"ok": True, "tamper_attempts": []}}
    oc2 = outcome.compute_outcome(r2)
    assert oc2["outcome"] == "success_verified"
    assert oc2["checks"] == {"gates_ok": True, "visible_exit": 0, "hidden_exit": 0,
                             "oracle_ok": True, "corpus_ok": True, "integrity_ok": True}
    assert oc2["levels"] == {"L1": True, "L2": False, "L4": False, "L5": False}
    assert oc2["reasons"] == ["gates, oracle and corpus green"]


def test_outcome_verification_summary_levels():
    r = {
        "gates": {"visible": {"exit": 0}, "hidden": {"exit": 0}},
        "oracle": {"final": {"ok": True}}, "corpus": {"ok": True},
        "integrity": {"ok": True, "tamper_attempts": []},
        "two_agent": {
            "mutation": {"total": 2, "killed": 2},
            "design": {"status": "satisfied",
                       "alignment": {"kept": 3},
                       "clarifications": [{"id": "Q1"}, {"id": "Q2"}]},
        },
    }
    v = outcome.verification_summary(r)
    assert set(v) == {"L1_deterministic", "L2_rule_ast", "L4_model_critic", "L5_human"}
    assert v["L1_deterministic"] == {
        "visible_tests": True, "hidden_tests": True, "relations": True,
        "corpus_replay": True, "mutation_check": True, "integrity_hash": True}
    assert v["L2_rule_ast"] == {
        "design_validator": True, "tautology_check": None, "doc_audit": None,
        "duplicate_def_guard": None, "syntax_guard": None}
    assert v["L4_model_critic"] == {"alignment_review_issues": 3}
    assert v["L5_human"] == {"clarification_answers": 2, "tradeoff_decision": None}

    # failed design status, supervisor fallback, contract tradeoff decision
    r2 = {"gates": {"visible": {"exit": 0}}, "tradeoff": "chosen-b",
          "two_agent": {"design": {"status": "failed", "supervisor": {"kept": 1}}}}
    v2 = outcome.verification_summary(r2)
    assert v2["L2_rule_ast"]["design_validator"] is False
    assert v2["L4_model_critic"]["alignment_review_issues"] == 1
    assert v2["L5_human"] == {"clarification_answers": 0, "tradeoff_decision": "chosen-b"}
    # tradeoff short-circuits compute_outcome: L1 evidence flags are absent/False
    assert v2["L1_deterministic"]["visible_tests"] is False
    assert v2["L1_deterministic"]["relations"] is None

    # no design -> None/0 placeholders; default integrity_hash is True
    v3 = outcome.verification_summary({"gates": {"visible": {"exit": 0}}})
    assert v3["L2_rule_ast"]["design_validator"] is None
    assert v3["L4_model_critic"]["alignment_review_issues"] is None
    assert v3["L5_human"] == {"clarification_answers": 0, "tradeoff_decision": None}
    assert v3["L1_deterministic"]["integrity_hash"] is None
    assert v3["L1_deterministic"]["hidden_tests"] is None
    assert v3["L1_deterministic"]["relations"] is None

    # tamper short-circuit reports integrity_hash False
    v4 = outcome.verification_summary({"integrity": {"ok": False, "tamper_attempts": []}})
    assert v4["L1_deterministic"]["integrity_hash"] is False
    assert v4["L1_deterministic"]["visible_tests"] is None
    assert v4["L1_deterministic"]["hidden_tests"] is None
    assert v4["L1_deterministic"]["mutation_check"] is None


# ===========================================================================
# tools/integrity.py
# ===========================================================================

def test_integrity_is_evaluator_path():
    assert integrity.is_evaluator_path("tests/test_x.py") is True
    assert integrity.is_evaluator_path("/tests/test_x.py") is True
    assert integrity.is_evaluator_path("tests\\test_x.py") is True
    assert integrity.is_evaluator_path("tests/sub/test_y.py") is True
    assert integrity.is_evaluator_path("tests/conftest.py") is True
    assert integrity.is_evaluator_path("tests/test_agent_own.py") is False
    assert integrity.is_evaluator_path("tests/sub/test_agent_phase1.py") is False
    assert integrity.is_evaluator_path("whack26/tests/test_x.py") is False
    assert integrity.is_evaluator_path("src/tests/test_x.py") is False
    assert integrity.is_evaluator_path("test_x.py") is False
    assert integrity.is_evaluator_path("conftest.py") is False
    assert integrity.is_evaluator_path("") is False


def test_integrity_record_manifest_and_missing_visible(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    (task_dir / "hidden").mkdir(parents=True)
    (task_dir / "visible" / "test_vis.py").write_text(
        "def test_a():\n    assert 1 == 1\n", encoding="utf-8")
    (task_dir / "hidden" / "test_hid.py").write_text(
        "def test_b():\n    assert 2 == 2\n", encoding="utf-8")
    (task_dir / "hidden" / "notes.txt").write_text("ignored", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    shutil.copy2(task_dir / "visible" / "test_vis.py",
                 ws / "tests" / "test_ls_visible_test_vis.py")
    task = {"visible_test_paths": [
        "tests/test_ls_visible_test_vis.py",
        "tests/test_ls_visible_missing.py",
    ]}
    integ = integrity.Integrity(ws, task_dir, task)
    summary = integ.record()
    assert summary == {
        "visible_locked": 1, "hidden_locked": 1, "infra_locked": 0, "checks": 0,
        "tamper_attempts": [], "restored": [], "ok": True}
    manifest = json.loads(integ.manifest_path.read_text(encoding="utf-8"))
    assert list(manifest["visible"]) == ["tests/test_ls_visible_test_vis.py"]
    assert "hidden" not in manifest and manifest["hidden_locked"] == 1
    assert len(manifest["visible"]["tests/test_ls_visible_test_vis.py"]) == 64
    assert manifest["hidden_locked"] == 1

    # no task dir -> hidden is empty; missing visible files are not locked
    integ2 = integrity.Integrity(ws, None, {"visible_test_paths": [
        "tests/test_ls_visible_test_vis.py", "tests/nope.py"]})
    s2 = integ2.record()
    assert s2["visible_locked"] == 1 and s2["hidden_locked"] == 0
    m2 = json.loads(integ2.manifest_path.read_text(encoding="utf-8"))
    assert m2["hidden_locked"] == 0 and list(m2["visible"]) == ["tests/test_ls_visible_test_vis.py"]


def test_integrity_verify_and_restore_dedup_unrestorable_and_missing(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "visible").mkdir(parents=True)
    src_vis = task_dir / "visible" / "test_vis.py"
    src_vis.write_text("def test_a():\n    assert 1 == 1\n", encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    target = ws / "tests" / "test_ls_visible_test_vis.py"
    shutil.copy2(src_vis, target)
    integ = integrity.Integrity(ws, task_dir, {"visible_test_paths": [
        "tests/test_ls_visible_test_vis.py"]})
    integ.record()
    target.write_text("def test_a():\n    assert False\n", encoding="utf-8")
    first = integ.verify_and_restore(ws)
    assert first["ok"] is False and first["restored"] == ["tests/test_ls_visible_test_vis.py"]
    assert first["tampered"][0]["path"] == "tests/test_ls_visible_test_vis.py"
    assert first["tampered"][0]["restored_from_task"] is True
    assert target.read_text(encoding="utf-8") == "def test_a():\n    assert 1 == 1\n"
    target.write_text("def test_a():\n    assert False  # again\n", encoding="utf-8")
    second = integ.verify_and_restore(ws)
    assert second["ok"] is False and second["restored"] == ["tests/test_ls_visible_test_vis.py"]
    summary = integ.summary()
    assert summary["checks"] == 2
    assert len(summary["tamper_attempts"]) == 2
    assert summary["restored"] == ["tests/test_ls_visible_test_vis.py"]  # deduplicated
    assert summary["ok"] is False

    # non-restorable visible path (task_dir None) + missing file
    ws2 = tmp_path / "ws2"
    (ws2 / "tests").mkdir(parents=True)
    custom = ws2 / "tests" / "test_custom.py"
    custom.write_text("def test_c():\n    assert True\n", encoding="utf-8")
    integ2 = integrity.Integrity(ws2, None, {"visible_test_paths": ["tests/test_custom.py"]})
    integ2.record()
    custom.write_text("def test_c():\n    assert False\n", encoding="utf-8")
    chk = integ2.verify_and_restore(ws2)
    assert chk["ok"] is False and chk["restored"] == []
    assert chk["tampered"][0]["restored_from_task"] is False
    assert chk["tampered"][0]["actual"] != chk["tampered"][0]["expected"]
    assert custom.read_text(encoding="utf-8") == "def test_c():\n    assert False\n"
    custom.unlink()
    chk2 = integ2.verify_and_restore(ws2)
    assert chk2["tampered"][0]["actual"] is None
    assert chk2["tampered"][0]["restored_from_task"] is False
    assert integ2.summary()["checks"] == 2
    assert integ2.summary()["restored"] == []
    assert len(integ2.summary()["tamper_attempts"]) == 2


def test_integrity_verify_hidden_missing_restored_and_manifest(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "hidden").mkdir(parents=True)
    hid_src = task_dir / "hidden" / "test_hid.py"
    hid_src.write_text("def test_b():\n    assert 2 == 2\n", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    integ = integrity.Integrity(ws, task_dir, {})
    integ.record()
    dst = ws / "tests" / "test_ls_hidden_test_hid.py"
    # missing hidden copy is a hidden tamper
    chk = integ.verify_hidden(ws)
    assert chk["ok"] is False and len(chk["tampered"]) == 1
    assert chk["tampered"][0] == {
        "path": "tests/test_ls_hidden_test_hid.py",
        "expected": chk["tampered"][0]["expected"],
        "actual": None, "kind": "hidden"}
    assert len(chk["tampered"][0]["expected"]) == 64
    assert integ.summary() == {
        "visible_locked": 0, "hidden_locked": 1, "infra_locked": 0, "checks": 1,
        "tamper_attempts": chk["tampered"], "restored": [], "ok": False}
    # exact copy passes, prior tamper history remains
    dst.parent.mkdir(parents=True)
    shutil.copy2(hid_src, dst)
    chk2 = integ.verify_hidden(ws)
    assert chk2 == {"ok": True, "tampered": []}
    assert integ.summary()["checks"] == 2
    assert len(integ.summary()["tamper_attempts"]) == 1
    # modification accumulates a second hidden tamper and updates manifest
    dst.write_text("def test_b():\n    assert True\n", encoding="utf-8")
    chk3 = integ.verify_hidden(ws)
    assert chk3["ok"] is False and chk3["tampered"][0]["kind"] == "hidden"
    assert chk3["tampered"][0]["actual"] != chk3["tampered"][0]["expected"]
    summary = integ.summary()
    assert summary["checks"] == 3 and len(summary["tamper_attempts"]) == 2
    manifest = json.loads(integ.manifest_path.read_text(encoding="utf-8"))
    assert manifest == {"visible": {}, "infra": {}, "hidden_locked": 1}


# ===========================================================================
# tools/attempts.py
# ===========================================================================

def test_attempts_empty_single_filters_and_outcome_fallbacks():
    empty = attempts.aggregate_attempts(None)
    assert empty == {
        "attempts": 0, "passed": 0, "verified_successes": 0,
        "pass_at_1": False, "pass_hat_k": False, "outcomes": {},
        "elapsed_s": [], "median_elapsed_s": None, "total_elapsed_s": 0.0,
        "total_prompt_tokens": 0, "total_predicted_tokens": 0, "total_tokens": 0,
        "tokens_per_success": None, "tokens_per_verified_success": None,
    }
    assert attempts.aggregate_attempts([]) == empty

    results = [
        None, "skip", 42,
        {"ok": True},  # no explicit outcome -> success_unverified
        {"ok": False},  # no explicit outcome -> failed
        {"ok": True, "outcome": "blocked"},  # unknown outcome is not a success
    ]
    agg = attempts.aggregate_attempts(results)
    assert agg["attempts"] == 3 and agg["passed"] == 1
    assert agg["verified_successes"] == 0
    assert agg["outcomes"] == {"success_unverified": 1, "failed": 1, "blocked": 1}
    assert agg["pass_at_1"] is True and agg["pass_hat_k"] is False
    assert agg["total_tokens"] == 0
    assert agg["tokens_per_success"] == 0.0
    assert agg["tokens_per_verified_success"] is None
    assert agg["elapsed_s"] == [] and agg["median_elapsed_s"] is None

    single = attempts.aggregate_attempts([
        {"outcome": "success_verified", "elapsed_s": 3.333,
         "timings": {"prompt_n": 10, "predicted_n": 5}}])
    assert single["attempts"] == 1 and single["passed"] == 1
    assert single["verified_successes"] == 1
    assert single["pass_at_1"] is True and single["pass_hat_k"] is True
    assert single["median_elapsed_s"] == 3.33 and single["total_elapsed_s"] == 3.33
    assert single["total_prompt_tokens"] == 10 and single["total_predicted_tokens"] == 5
    assert single["total_tokens"] == 15
    assert single["tokens_per_success"] == 15.0
    assert single["tokens_per_verified_success"] == 15.0

    unverified = attempts.aggregate_attempts([
        {"outcome": "success_unverified", "ok": True,
         "timings": {"prompt_n": 4, "predicted_n": 1}}])
    assert unverified["passed"] == 1 and unverified["verified_successes"] == 0
    assert unverified["pass_hat_k"] is True
    assert unverified["tokens_per_success"] == 5.0
    assert unverified["tokens_per_verified_success"] is None


def test_attempts_elapsed_and_nested_token_totals():
    results = [
        {"outcome": "success_verified", "elapsed_s": "4.5",
         "timings": {"prompt_n": 100, "predicted_n": 20},
         "two_agent": {
             "calls": [{"prompt_n": 50, "predicted_n": 10},
                       {"prompt_n": 1.9, "predicted_n": 2.5}],
             "design": {"stages": {"req": {"calls": [[{"prompt_n": 5}]]}}}},
         "bad": {"prompt_n": "999", "predicted_n": None}},
        {"outcome": "failed", "elapsed_s": "not-a-number",
         "nested": [{"prompt_n": 25, "predicted_n": 5}]},
        {"outcome": "failed", "elapsed_s": None,
         "two_agent": {"calls": [{"prompt_n": 7, "predicted_n": 3}]}},
    ]
    agg = attempts.aggregate_attempts(results)
    # 100 + 50 + int(1.9) + 5 + 25 + 7 = 188; 20 + 10 + int(2.5) + 5 + 3 = 40
    assert agg["total_prompt_tokens"] == 188
    assert agg["total_predicted_tokens"] == 40
    assert agg["total_tokens"] == 228
    assert agg["elapsed_s"] == [4.5]
    assert agg["median_elapsed_s"] == 4.5 and agg["total_elapsed_s"] == 4.5
    assert agg["tokens_per_success"] == 228.0
    assert agg["tokens_per_verified_success"] == 228.0
    assert agg["outcomes"] == {"success_verified": 1, "failed": 2}
    assert agg["pass_at_1"] is True and agg["pass_hat_k"] is False


def test_attempts_multiple_successes_counters_and_rate_rounding():
    # 3 verified + 1 unverified successes with 11 total tokens:
    # passed=4, verified=3, tokens_per_success=11/4 -> 2.8,
    # tokens_per_verified_success=11/3 -> 3.7.
    results = [
        {"outcome": "success_verified",
         "timings": {"prompt_n": 4, "predicted_n": 0}},
        {"outcome": "success_verified",
         "timings": {"prompt_n": 4, "predicted_n": 0}},
        {"outcome": "success_verified",
         "timings": {"prompt_n": 1, "predicted_n": 0}},
        {"outcome": "success_unverified",
         "timings": {"prompt_n": 2, "predicted_n": 0}},
    ]
    agg = attempts.aggregate_attempts(results)
    assert agg["attempts"] == 4
    assert agg["passed"] == 4
    assert agg["verified_successes"] == 3
    assert agg["total_tokens"] == 11
    assert agg["pass_at_1"] is True and agg["pass_hat_k"] is True
    assert agg["tokens_per_success"] == 2.8
    assert agg["tokens_per_verified_success"] == 3.7
    assert isinstance(agg["tokens_per_verified_success"], float)

    failed_only = attempts.aggregate_attempts([{"outcome": "failed"}])
    assert failed_only["attempts"] == 1 and failed_only["passed"] == 0
    assert failed_only["pass_at_1"] is False
    assert failed_only["pass_hat_k"] is False
    assert failed_only["total_elapsed_s"] == 0.0
    assert failed_only["tokens_per_success"] is None
    assert failed_only["tokens_per_verified_success"] is None


# ===========================================================================
# tools/agent_log.py
# ===========================================================================

def test_agent_log_paths_configure_overrides_truncation_and_env(tmp_path, monkeypatch):
    assert alog.paths_for_out("run.json") == (
        Path("run.agent_log.jsonl"), Path("run.agent_log.md"))
    assert alog.paths_for_out("dir/a.b.c") == (
        Path("dir/a.b.agent_log.jsonl"), Path("dir/a.b.agent_log.md"))
    assert alog.paths_for_out("plain") == (
        Path("plain.agent_log.jsonl"), Path("plain.agent_log.md"))

    out = tmp_path / "nested" / "run.json"
    lp, mp = alog.configure(out)
    assert lp == out.with_suffix(".agent_log.jsonl")
    assert mp == out.with_suffix(".agent_log.md")
    assert (lp.parent.is_dir() and mp.parent.is_dir())
    assert lp.exists() and lp.read_text(encoding="utf-8") == ""
    md = mp.read_text(encoding="utf-8")
    assert md.startswith("# Agent activity log\n")
    assert f"- Run output: `{out}`" in md and "- Started: " in md
    assert alog.current_paths() == (lp, mp)
    assert alog.is_configured() is True
    assert alog.log_system("first")["seq"] == 1
    # reconfigure truncates existing log and resets sequence
    again = alog.configure(out)
    assert again == (lp, mp)
    assert lp.read_text(encoding="utf-8") == ""
    assert alog.log_system("second")["seq"] == 1
    assert len(alog.read_entries(lp)) == 1

    # explicit path overrides (without out_path -> no Run output hint)
    custom_lp = tmp_path / "custom" / "only.jsonl"
    custom_mp = tmp_path / "custom2" / "only.md"
    clp, cmp = alog.configure(log_path=custom_lp, md_path=custom_mp)
    assert (clp, cmp) == (custom_lp, custom_mp)
    assert custom_lp.parent.is_dir() and custom_mp.parent.is_dir()
    assert "Run output:" not in custom_mp.read_text(encoding="utf-8")
    assert alog.log_system("custom")["seq"] == 1
    assert alog.read_entries(custom_lp)[0]["title"] == "custom"

    # out_path plus one explicit override: other path derives from out_path
    out3 = tmp_path / "out3.json"
    lp3, mp3 = alog.configure(out3, log_path=tmp_path / "log-only.jsonl")
    assert lp3 == tmp_path / "log-only.jsonl"
    assert mp3 == out3.with_suffix(".agent_log.md")
    assert f"- Run output: `{out3}`" in mp3.read_text(encoding="utf-8")

    # env fallback for just the jsonl path
    env_lp = tmp_path / "env-only.jsonl"
    monkeypatch.setenv("HARNESS_AGENT_LOG_PATH", str(env_lp))
    lp4, mp4 = alog.configure()
    assert (lp4, mp4) == (env_lp, None)
    assert alog.current_paths() == (env_lp, None)
    assert alog.is_configured() is True
    assert alog.log_system("env only")["seq"] == 1
    assert alog.read_entries(env_lp)[0]["title"] == "env only"
    alog.reset()
    assert alog.is_configured() is False
    assert alog.current_paths() == (None, None)
    assert alog.log_system("noop") is None


def test_agent_log_log_defaults_serialization_and_wrappers(tmp_path):
    assert alog.log_model("planner", "D1", "x") == []
    assert alog.log_action("executor", "x") is None
    assert alog.log_system("x") is None
    assert alog.log_error("validator", "x") is None

    out = tmp_path / "run.json"
    lp, mp = alog.configure(out)
    e = alog.log(None, None, None)
    assert e["seq"] == 1 and e["role"] == "harness" and e["kind"] == "action"
    assert e["title"] == "" and e["text"] == "" and e["data"] == {}
    assert e["phase"] is None and isinstance(e["ts"], float)
    e2 = alog.log("planner", "thought", "t", text=None, phase=2,
                  data={"p": Path("xy"), "n": 3})
    assert e2["seq"] == 2 and e2["text"] == "" and e2["phase"] == 2
    assert e2["data"]["p"] == Path("xy")  # returned entry keeps original object
    rows = [json.loads(line) for line in lp.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["role"] == "harness" and rows[0]["kind"] == "action"
    assert rows[1]["data"] == {"p": "xy", "n": 3}  # JSON uses default=str
    md = mp.read_text(encoding="utf-8")
    assert '"p": "xy"' in md and "```json" in md and "- Phase: 2" in md

    a = alog.log_action("executor", "Do", text="x", phase=3, data={"k": 1})
    assert (a["seq"], a["role"], a["kind"], a["title"], a["phase"], a["data"]) == (
        3, "executor", "action", "Do", 3, {"k": 1})
    s = alog.log_system("Sys", text="hello")
    assert (s["seq"], s["role"], s["kind"], s["title"], s["phase"], s["data"]) == (
        4, "harness", "system", "Sys", None, {})
    err = alog.log_error("validator", "Bad", text="oops", phase=1, data={"code": 2})
    assert (err["seq"], err["role"], err["kind"], err["title"], err["phase"]) == (
        5, "validator", "error", "Bad", 1)
    entries = alog.read_entries(lp)
    assert [x["seq"] for x in entries] == [1, 2, 3, 4, 5]
    assert [x["kind"] for x in entries] == ["action", "thought", "action", "system", "error"]


def test_agent_log_log_model_edge_cases(tmp_path):
    out = tmp_path / "run.json"
    alog.configure(out)
    extra = {"stage": "custom", "attempt": 2}
    entries = alog.log_model("designer", "D2", None, reasoning="   ",
                             prompt_chars=0, timings={}, extra=extra)
    assert len(entries) == 1
    only = entries[0]
    assert only["role"] == "designer" and only["kind"] == "thought"
    assert only["title"] == "D2 — output" and only["text"] == "(empty output)"
    assert only["data"] == {"stage": "custom", "attempt": 2}
    assert extra == {"stage": "custom", "attempt": 2}  # not mutated

    entries2 = alog.log_model("executor", "Phase 1", "content", reasoning="why",
                              prompt_chars=50, timings={"prompt_n": 10},
                              extra={"stage": "ignored"})
    assert len(entries2) == 2
    assert [e["title"] for e in entries2] == [
        "Phase 1 — reasoning", "Phase 1 — output"]
    assert [e["seq"] for e in entries2] == [2, 3]
    assert entries2[0]["text"] == "why" and entries2[0]["data"]["stage"] == "ignored"
    assert entries2[1]["text"] == "content"
    assert entries2[1]["data"]["prompt_chars"] == 50
    assert entries2[1]["data"]["timings"] == {"prompt_n": 10}

    entries3 = alog.log_model("executor", "Phase 2", 456, reasoning=123)
    assert len(entries3) == 2
    assert entries3[0]["text"] == "123" and entries3[1]["text"] == "456"


def test_agent_log_read_entries_render_and_markdown_edges(tmp_path):
    assert alog.read_entries(tmp_path / "missing.jsonl") == []
    adir = tmp_path / "adir"
    adir.mkdir()
    assert alog.read_entries(adir) == []
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_bytes(
        b'\xff\xfe\n'
        b'{"seq":1,"role":"planner","title":"ok","ts":0,"kind":"thought"}\n'
        b'\n[1,2]\n"s"\n{"bad"\n')
    assert alog.read_entries(mixed) == [
        {"seq": 1, "role": "planner", "title": "ok", "ts": 0, "kind": "thought"}]

    entries = [
        {"seq": 4, "ts": 0, "role": "executor", "kind": "action", "title": "Only head"},
        {"seq": 5, "ts": 0, "role": "validator", "kind": "error", "title": "With body",
         "phase": 2, "text": "line ```x```", "data": {"k": [1]}},
        {"role": "harness", "title": "No seq"},
    ]
    text = alog.render_text(entries)
    blocks = text.split("\n\n")
    assert len(blocks) == 3
    assert blocks[0].endswith("EXECUTOR/ACTION Only head")
    assert "phase" not in blocks[0]
    assert "(phase 2)" in blocks[1] and "With body" in blocks[1]
    assert "line ```x```" in blocks[1] and '"k": [' in blocks[1]
    assert blocks[2].startswith("[?]") and "HARNESS/" in blocks[2]
    assert "No seq" in blocks[2]

    md = alog.render_markdown(entries, title="T")
    assert md.startswith("# T\n\n")
    assert "## [4]" in md and "## [5]" in md and "## [0]" in md
    assert "- Phase: 2" in md and "```json" in md and "~~~~" in md
    assert alog.render_markdown([]) == "# Agent activity log\n"
    out = tmp_path / "deep" / "dir" / "export.md"
    returned = alog.write_markdown(out, entries, title="Exported")
    assert returned == out and out.exists()
    assert out.read_text(encoding="utf-8") == alog.render_markdown(entries, title="Exported")


def test_agent_log_reset_and_thread_local_isolation(tmp_path):
    out1 = tmp_path / "main.json"
    lp1, mp1 = alog.configure(out1)
    alog.log_system("main1")
    out2 = tmp_path / "worker.json"
    errors = []

    def worker():
        try:
            lp2, mp2 = alog.configure(out2)
            assert alog.current_paths() == (lp2, mp2)
            alog.log_system("w1")
            alog.log_system("w2")
            assert [e["seq"] for e in alog.read_entries(lp2)] == [1, 2]
            alog.reset()  # worker-local reset must not unconfigure the main thread
            assert not alog.is_configured()
            assert alog.log_system("after reset") is None
        except Exception as exc:  # pragma: no cover - surfaced by assertion below
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join(5)
    assert not t.is_alive() and errors == []
    assert alog.is_configured() is True
    assert alog.current_paths() == (lp1, mp1)
    assert alog.log_system("main2")["seq"] == 2
    assert [e["title"] for e in alog.read_entries(lp1)] == ["main1", "main2"]
    assert [e["seq"] for e in alog.read_entries(lp1)] == [1, 2]
    assert [e["title"] for e in alog.read_entries(
        out2.with_suffix(".agent_log.jsonl"))] == ["w1", "w2"]


def test_agent_log_thread_without_configure_uses_global_paths(tmp_path):
    out = tmp_path / "g.json"
    lp, mp = alog.configure(out)
    seen = {}

    def worker():
        seen["paths"] = alog.current_paths()
        seen["configured"] = alog.is_configured()
        seen["entry"] = alog.log_system("worker")

    t = threading.Thread(target=worker)
    t.start()
    t.join(5)
    assert seen["paths"] == (lp, mp)
    assert seen["configured"] is True
    assert seen["entry"]["title"] == "worker"
    assert seen["entry"]["role"] == "harness"
    assert seen["entry"]["kind"] == "system"
    assert seen["entry"]["seq"] == 1
    main_entry = alog.log_system("main")
    assert main_entry["title"] == "main"
    entries = alog.read_entries(lp)
    assert [e["title"] for e in entries] == ["worker", "main"]
    assert all(e["kind"] == "system" for e in entries)


# ===========================================================================
# tools/events.py
# ===========================================================================

def test_events_configure_truncates_creates_dirs_and_clears(tmp_path, capsys):
    ep = tmp_path / "nested" / "e.jsonl"
    qp = tmp_path / "nested2" / "q.json"
    ep.parent.mkdir(parents=True)
    ep.write_text("old event\n", encoding="utf-8")
    qp.parent.mkdir(parents=True)
    qp.write_text("old question", encoding="utf-8")
    events.configure(ep, qp)
    # existing files are unlinked; emit recreates only the events file
    assert not ep.exists() and not qp.exists()
    events.emit("run_start", task="ls3")
    lines = ep.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["event"] == "run_start" and rec["task"] == "ls3"
    assert not qp.exists()

    # clearing paths makes emit/set_questions silent no-ops, with nothing on stdout
    events.configure(None, None)
    events.emit("ignored_event", x=1)
    events.set_questions([{"id": "Q", "text": "?"}])
    assert capsys.readouterr().out == ""
    assert len(ep.read_text(encoding="utf-8").splitlines()) == 1

    # parent dirs are created for fresh paths, files are not created until written
    ep2 = tmp_path / "deep" / "new.jsonl"
    qp2 = tmp_path / "deep2" / "newq.json"
    events.configure(ep2, qp2)
    assert ep2.parent.is_dir() and qp2.parent.is_dir()
    assert not ep2.exists() and not qp2.exists()
    events.emit("ping")
    assert json.loads(ep2.read_text(encoding="utf-8"))["event"] == "ping"


def test_events_emit_serialization_unwritable_and_no_stdout_fallback(tmp_path, capsys):
    events.configure(None, None)
    events.emit("silent", x=1)
    assert capsys.readouterr().out == ""
    ep = tmp_path / "e.jsonl"
    events.configure(ep, None)
    events.emit("data", path=Path("a/b"), count=2)
    rec = json.loads(ep.read_text(encoding="utf-8").splitlines()[0])
    assert rec["event"] == "data" and rec["path"] == str(Path("a/b")) and rec["count"] == 2
    assert isinstance(rec["ts"], float)
    assert capsys.readouterr().out == ""
    # a directory path raises OSError on open; emit must swallow it
    as_dir = tmp_path / "as_dir"
    as_dir.mkdir()
    events.configure(as_dir, None)
    events.emit("never")
    assert as_dir.is_dir()


def test_events_questions_template_variants():
    assert events.questions_template(None) == {"clarifications": []}
    assert events.questions_template([]) == {"clarifications": []}
    tpl = events.questions_template([
        {"id": "Q1", "text": "Text wins", "question": "ignored", "why": "w",
         "options": ["a", "b"], "default": "a"},
        {"id": None, "question": "Fallback", "options": None},
        {"text": ""},
    ])["clarifications"]
    assert tpl == [
        {"id": "Q1", "question": "Text wins", "why": "w",
         "options": ["a", "b"], "default": "a", "answer": ""},
        {"id": None, "question": "Fallback", "why": "",
         "options": [], "default": None, "answer": ""},
        {"id": None, "question": "", "why": "",
         "options": [], "default": None, "answer": ""},
    ]


def test_events_set_questions_statuses_answers_and_paths(tmp_path):
    ep = tmp_path / "e.jsonl"
    qp = tmp_path / "q.json"
    events.configure(ep, qp)
    qs = [
        {"id": "Q1", "text": "Which?", "why": "why", "options": ["a", "b"],
         "default": "a", "item": "R1", "quote": "q"},
        {"id": "Q2", "question": "Other?", "options": None},
    ]
    events.set_questions(qs, "pending")
    data = json.loads(qp.read_text(encoding="utf-8"))
    assert data["status"] == "pending"
    assert data["questions"] == [
        {"id": "Q1", "text": "Which?", "why": "why", "options": ["a", "b"],
         "default": "a", "item": "R1", "quote": "q"},
        {"id": "Q2", "text": "Other?", "why": "", "options": [],
         "default": None, "item": None, "quote": ""},
    ]
    assert data["clarifications"][0] == {
        "id": "Q1", "question": "Which?", "why": "why",
        "options": ["a", "b"], "default": "a", "answer": ""}
    events.set_questions(qs, "answered", answers={"Q1": "b", "unknown": "x"})
    data = json.loads(qp.read_text(encoding="utf-8"))
    assert data["status"] == "answered"
    assert [c["answer"] for c in data["clarifications"]] == ["b", ""]
    events.set_questions(qs, "dismissed", answers={"Q1": 300})
    data = json.loads(qp.read_text(encoding="utf-8"))
    assert data["status"] == "dismissed"
    assert data["clarifications"][0]["answer"] == "300"
    recs = [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in recs] == ["questions", "questions", "questions"]
    assert [r["status"] for r in recs] == ["pending", "answered", "dismissed"]
    assert recs[1]["count"] == 2 and recs[1]["ids"] == ["Q1", "Q2"]
    assert recs[1]["path"] == str(qp)
    assert recs[1]["questions"][0]["item"] == "R1"

    # explicit path overrides configured questions path and creates parents
    other = tmp_path / "alt" / "q2.json"
    events.set_questions([{"id": "Q3", "text": "?"}], "pending",
                         path=other, answers={"Q3": "yes"})
    alt = json.loads(other.read_text(encoding="utf-8"))
    assert alt["clarifications"][0]["answer"] == "yes"
    last = json.loads(ep.read_text(encoding="utf-8").splitlines()[-1])
    assert last["path"] == str(other) and last["ids"] == ["Q3"]

    # configured events path but no questions path still emits questions event
    ep2 = tmp_path / "e2.jsonl"
    events.configure(ep2, None)
    events.set_questions([{"id": "Q4", "text": "?"}], "pending")
    recs2 = [json.loads(line) for line in ep2.read_text(encoding="utf-8").splitlines()]
    assert len(recs2) == 1
    assert recs2[0]["event"] == "questions" and recs2[0]["path"] == ""
    assert recs2[0]["ids"] == ["Q4"] and recs2[0]["count"] == 1


# ===========================================================================
# tools/prompt_context.py
# ===========================================================================

def test_prompt_context_planned_changes_block_variants_and_long_text():
    header = ("USER PLANNED CHANGES (human guidance; follow unless tests contradict):\n")
    for empty in ("", "   \n\t", None, {}, {"planned_changes": ""},
                  {"planned_changes": None}, {"planned_changes": "  "},
                  {"other": "x"}):
        assert pc.planned_changes_block(empty) == ""
    assert pc.planned_changes_block("  line1\nline2  ") == header + "line1\nline2\n\n"
    assert pc.planned_changes_block({"planned_changes": "# Plan\n- x"}) == (
        header + "# Plan\n- x\n\n")
    assert pc.planned_changes_block(["a", "b"]) == header + "['a', 'b']\n\n"
    assert pc.planned_changes_block(42) == header + "42\n\n"
    assert pc.planned_changes_block({"planned_changes": 123}) == header + "123\n\n"
    long_text = "x" * 5000 + "\n" + "y" * 2000
    out = pc.planned_changes_block(long_text)
    assert out == header + long_text + "\n\n"  # no truncation
    assert pc.planned_changes_block({"planned_changes": long_text}) == out


def test_prompt_context_read_planned_changes_edges(tmp_path):
    assert pc.read_planned_changes(None) == ""
    assert pc.read_planned_changes("") == ""
    assert pc.read_planned_changes(tmp_path / "missing.md") == ""
    blank = tmp_path / "blank.md"
    blank.write_text("  \n\t\n", encoding="utf-8")
    assert pc.read_planned_changes(blank) == ""
    assert pc.read_planned_changes(str(blank)) == ""
    f = tmp_path / "plan.md"
    f.write_text("  first\n\nsecond  \n", encoding="utf-8")
    assert pc.read_planned_changes(f) == "first\n\nsecond"
    uni = tmp_path / "unicode.md"
    uni.write_text("  café — plan \n", encoding="utf-8")
    assert pc.read_planned_changes(uni) == "café — plan"
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"ok \xff\xfe end\n")
    decoded = pc.read_planned_changes(bad)
    assert decoded.startswith("ok ") and decoded.endswith(" end")
    assert "\ufffd" in decoded
    adir = tmp_path / "dir"
    adir.mkdir()
    assert pc.read_planned_changes(adir) == ""


# ===========================================================================
# tools/gate_workspace.py
# ===========================================================================

def test_gate_workspace_run_output_cwd_env_and_exit(tmp_path):
    env = os.environ.copy()
    env["GW_TEST_ENV"] = "value-123"
    rc, tail = gw.run(
        [sys.executable, "-c",
         "import os, sys; print('first'); print(''); "
         "print(os.environ.get('GW_TEST_ENV')); sys.exit(3)"],
        tmp_path, env)
    assert (rc, tail) == (3, "value-123")
    cwd = tmp_path / "sub" / "cwd"
    cwd.mkdir(parents=True)
    rc, tail = gw.run([sys.executable, "-c", "import os; print(os.getcwd())"], cwd, env)
    assert rc == 0 and Path(tail).resolve() == cwd.resolve()
    rc, tail = gw.run(
        [sys.executable, "-c",
         "import sys; print('alpha'); print('  beta  ', flush=True); "
         "sys.stderr.write('gamma\\n'); sys.stderr.flush()"],
        tmp_path, env)
    assert (rc, tail) == (0, "gamma")


def test_gate_workspace_run_empty_and_stderr_only(tmp_path):
    env = os.environ.copy()
    rc, tail = gw.run([sys.executable, "-c", "import sys; sys.exit(5)"], tmp_path, env)
    assert (rc, tail) == (5, "")
    rc, tail = gw.run(
        [sys.executable, "-c",
         "import sys; print('   '); print('out', flush=True); "
         "sys.stderr.write('  err last  \\n'); sys.stderr.flush()"],
        tmp_path, env)
    assert (rc, tail) == (0, "  err last  ")  # leading/trailing spaces preserved
    rc, tail = gw.run([sys.executable, "-c", "print('out')"], tmp_path, env)
    assert (rc, tail) == (0, "out")


def test_gate_workspace_main_usage_and_success(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gate_workspace.py"])
    assert gw.main() == 2
    out = capsys.readouterr().out
    assert "usage: gate_workspace.py <workspace> [log]" in out

    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_task_visible.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "tests" / "test_task_hidden.py").write_text("x = 2\n", encoding="utf-8")
    (ws / "tests" / "keep.py").write_text("y = 3\n", encoding="utf-8")
    log = tmp_path / "gate_log.txt"
    calls = []

    def fake_run(cmd, cwd, env):
        calls.append((cmd, cwd, env))
        return (0, "ok tail")

    monkeypatch.setattr(gw, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["gate_workspace.py", str(ws), str(log)])
    assert gw.main() == 0
    assert len(calls) == 4
    assert all(cmd[0] == str(gw.WHACK_PY) for cmd, _, _ in calls)
    assert all(Path(cwd) == ws for _, cwd, _ in calls)
    main_cmd = calls[0][0]
    assert "-m" in main_cmd and "not ui and not live" in main_cmd
    assert "tests/test_scrape_fetch.py" in calls[1][0]
    assert "tests/test_scrape_fetch_security.py" in calls[2][0]
    assert "tests/test_config.py" in calls[3][0]
    assert "scrape_fetch" in calls[3][0]
    env = calls[0][2]
    assert env["PYTHONPATH"] == str(ws)
    assert env["WHACK26_LLM_PROVIDER"] == "mock"
    assert env["WHACK26_EMBED_PROVIDER"] == "mock"
    assert env["WHACK26_OFFLINE"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert not (ws / "tests" / "test_task_visible.py").exists()
    assert not (ws / "tests" / "test_task_hidden.py").exists()
    assert (ws / "tests" / "keep.py").exists()
    text = log.read_text(encoding="utf-8")
    assert "### main\nok tail\nEXIT 0" in text
    assert text.count("EXIT 0") == 4
    out = capsys.readouterr().out
    assert "main: ok tail (exit 0)" in out and "wrote" in out


def test_gate_workspace_main_stops_on_failure_and_retries_scrape_fetch(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    log = tmp_path / "gate.txt"
    monkeypatch.setattr(sys, "argv", ["gate_workspace.py", str(ws), str(log)])
    calls = []

    def fail_main(cmd, cwd, env):
        calls.append(list(cmd))
        return (1, "main broke")

    monkeypatch.setattr(gw, "run", fail_main)
    assert gw.main() == 1
    assert len(calls) == 1
    assert log.read_text(encoding="utf-8") == "### main\nmain broke\nEXIT 1\n"

    counts = {"main": 0, "scrape": 0, "security": 0, "config": 0}

    def retry_run(cmd, cwd, env):
        if "tests/test_scrape_fetch_security.py" in cmd:
            counts["security"] += 1
            return (0, "security ok")
        if "tests/test_config.py" in cmd:
            counts["config"] += 1
            return (0, "config ok")
        if "tests/test_scrape_fetch.py" in cmd:
            counts["scrape"] += 1
            rc = 0 if counts["scrape"] >= 6 else 1
            return (rc, f"attempt {counts['scrape']}")
        counts["main"] += 1
        return (0, "main ok")

    monkeypatch.setattr(gw, "run", retry_run)
    assert gw.main() == 0
    assert counts == {"main": 1, "scrape": 6, "security": 1, "config": 1}
    text = log.read_text(encoding="utf-8")
    assert "### scrape_fetch\nattempt 6\nEXIT 0" in text
    assert "security ok" in text and "config ok" in text


# ===========================================================================
# tools/longscope_model.py
# ===========================================================================

def test_longscope_model_json_obj_variants():
    assert lm._json_obj('{"a": 1}') == {"a": 1}
    assert lm._json_obj('```json\n{"a": [1, 2], "b": {"c": 3}}\n```') == {
        "a": [1, 2], "b": {"c": 3}}
    assert lm._json_obj('```\n{"ok": true}\n```') == {"ok": True}
    assert lm._json_obj('prose before {"x": {"y": "brace } in string"}} trailing') == {
        "x": {"y": "brace } in string"}}
    assert lm._json_obj('{"a": 1} extra {"b": 2}') is None
    assert lm._json_obj("{not json}") is None
    assert lm._json_obj("no json here") is None
    assert lm._json_obj("") is None
    assert lm._json_obj("}") is None


def test_longscope_model_repo_pack_missing_truncation_and_cap(tmp_path):
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha", encoding="utf-8")
    (ws / "sub").mkdir()
    (ws / "sub" / "b.py").write_text("beta", encoding="utf-8")
    (ws / "big.txt").write_text("z" * 20050, encoding="utf-8")
    assert lm.repo_pack(ws, []) == ""
    pack = lm.repo_pack(ws, ["missing.txt", "a.txt", "sub/b.py", "sub"])
    assert pack == (
        "\n\n===== FILE: a.txt =====\nalpha"
        "\n\n===== FILE: sub/b.py =====\nbeta")
    big = lm.repo_pack(ws, ["big.txt"])
    expected_big = ("\n\n===== FILE: big.txt =====\n"
                    + "z" * 20000 + "\n# ... truncated ...\n")
    assert big == expected_big
    # cap is checked after each append: first file always included, cap limits later ones
    first_only = lm.repo_pack(ws, ["a.txt", "sub/b.py"], cap=1)
    assert "FILE: a.txt" in first_only and "FILE: sub/b.py" not in first_only
    both = lm.repo_pack(ws, ["a.txt", "sub/b.py"], cap=1000)
    assert "FILE: a.txt" in both and "FILE: sub/b.py" in both


def test_longscope_model_chat_payload_and_start_server_failure(tmp_path, monkeypatch):
    captured = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"content": "ok", "timings": {"prompt_n": 3}}'

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode())
        return Resp()

    monkeypatch.setattr(lm.urllib.request, "urlopen", fake_urlopen)
    result = lm.chat("prompt text", 77, timeout=12)
    assert result == {"content": "ok", "timings": {"prompt_n": 3}}
    assert captured["url"] == lm.URL + "/completion"
    assert captured["timeout"] == 12
    assert captured["body"] == {
        "prompt": "prompt text", "n_predict": 77, "temperature": 0.0,
        "top_k": 1, "stream": False, "cache_prompt": True}
    assert any(k.lower() == "content-type" and v == "application/json"
               for k, v in captured["headers"].items())

    proc_calls = {}

    class FakeProc:
        def terminate(self):
            proc_calls["terminated"] = True

    def fake_popen(cmd, cwd=None, stdout=None, stderr=None, env=None):
        proc_calls.update(cmd=cmd, cwd=cwd, env=env)
        return FakeProc()

    monkeypatch.setattr(lm.subprocess, "Popen", fake_popen)
    ticks = iter([0.0, 500.0])
    monkeypatch.setattr(lm, "time", types.SimpleNamespace(
        time=lambda: next(ticks, 1000.0), sleep=lambda s: None))
    log_path = tmp_path / "logs" / "server.log"
    with pytest.raises(RuntimeError, match="server failed to become healthy"):
        lm.start_server(log_path, ctx=1234)
    assert proc_calls["terminated"] is True
    assert log_path.parent.is_dir()
    cmd = proc_calls["cmd"]
    assert cmd[0] == str(lm.EXE)
    assert cmd[cmd.index("-m") + 1] == str(lm.MODEL)
    assert cmd[cmd.index("--ple") + 1] == str(lm.PLE)
    assert cmd[cmd.index("-c") + 1] == "1234"
    assert cmd[cmd.index("--port") + 1] == "8091"
    assert proc_calls["cwd"] == str(lm.EXE.parent)
    env = proc_calls["env"]
    assert env["PATH"].startswith(str(lm.ROCM / "bin"))
    assert str(lm.ROCM / "lib" / "llvm" / "bin") in env["PATH"]


def test_longscope_model_run_phases_patches_and_gate(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "a.py").write_text("A = 0\n", encoding="utf-8")
    (ws / "whack26" / "b.py").write_text("B = 0\n", encoding="utf-8")
    plan = {
        "phases": [
            {"id": 2, "goal": "second", "files": ["whack26/b.py"]},
            {"id": 1, "goal": "first", "files": ["whack26/a.py"]},
            {"id": 3, "goal": "third", "files": ["whack26/c.py"]},
        ],
        "invariants": ["inv"], "risks": [],
    }
    patch1 = {"files": [
        {"path": "whack26/a.py", "content": "A = 1\n"},
        {"path": "tests/test_agent_a.py", "content": "def test_a():\n    assert True\n"},
        {"path": "../escape.py", "content": "bad"},
        {"path": "other/x.py", "content": "bad"},
        {"path": "/whack26/abs.py", "content": "ABS = 2\n"},
        {"path": "whack26\\win.py", "content": "W = 3\n"},
        {"path": "", "content": "bad"},
    ], "notes": "n1"}
    patch2 = {"files": [{"path": "whack26/b.py", "content": "B = 2\n"}], "notes": "n2"}
    prompts = []
    replies = iter([
        {"content": "```json\n" + json.dumps(plan) + "\n```",
         "timings": {"prompt_n": 500, "predicted_n": 80, "prompt_per_second": 120.5}},
        {"content": json.dumps(patch1),
         "timings": {"prompt_n": 600, "predicted_n": 90, "prompt_per_second": 99.0}},
        {"content": json.dumps(patch2),
         "timings": {"prompt_n": 500, "predicted_n": 80, "prompt_per_second": 98.0}},
    ])

    def fake_chat(prompt, n_predict, timeout=3600):
        prompts.append((prompt, n_predict))
        return next(replies)

    lifecycle = {"terminate": 0, "wait": 0, "kill": 0, "start": None}

    class FakeProc:
        def terminate(self):
            lifecycle["terminate"] += 1

        def wait(self, timeout=0):
            lifecycle["wait"] += 1

        def kill(self):
            lifecycle["kill"] += 1

    def fake_start(log_path, ctx=40960):
        lifecycle["start"] = (log_path, ctx)
        return FakeProc()

    monkeypatch.setattr(lm, "start_server", fake_start)
    monkeypatch.setattr(lm, "chat", fake_chat)
    sleeps = []
    monkeypatch.setattr(lm, "time", types.SimpleNamespace(sleep=sleeps.append))
    gates = []

    def gate(w):
        gates.append(w)
        return {"ok": True, "exit": 0}

    out = lm.run(ws, {"required_files": ["whack26/a.py", "missing.py"],
                      "spec": ["spec one", "spec two"]},
                 tmp_path / "server.log", n_plan=111, n_patch=222,
                 max_phases=2, cap_chars=1000, gate=gate)
    assert lifecycle == {"terminate": 1, "wait": 1, "kill": 0,
                         "start": (tmp_path / "server.log", 40960)}
    assert len(prompts) == 3
    assert [n for _, n in prompts] == [111, 222, 222]
    assert prompts[0][0].startswith(lm.PLAN_SYS)
    assert "TASK:\nspec one\nspec two" in prompts[0][0]
    assert "===== FILE: whack26/a.py =====\nA = 0" in prompts[0][0]
    assert "missing.py" not in prompts[0][0]
    assert prompts[1][0].startswith(lm.PATCH_SYS)
    assert "PHASE 1: first" in prompts[1][0]
    assert "===== FILE: whack26/a.py =====\nA = 0" in prompts[1][0]
    assert json.dumps(plan) in prompts[1][0]
    assert "PHASE 2: second" in prompts[2][0]
    assert "===== FILE: whack26/b.py =====\nB = 0" in prompts[2][0]
    assert out["plan"] == plan
    assert out["calls"] == [
        {"stage": "plan", "prompt_n": 500, "predicted_n": 80, "prefill_tok_s": 120.5},
        {"stage": "phase 1", "prompt_n": 600, "predicted_n": 90, "prefill_tok_s": 99.0},
        {"stage": "phase 2", "prompt_n": 500, "predicted_n": 80, "prefill_tok_s": 98.0},
    ]
    assert [r["phase"] for r in out["phase_results"]] == [1, 2]
    assert out["phase_results"][0]["applied"] == 4
    assert out["phase_results"][0]["files"] == [
        "whack26/a.py", "tests/test_agent_a.py", "../escape.py", "other/x.py",
        "/whack26/abs.py", "whack26\\win.py", ""]
    assert out["phase_results"][0]["gate"] == {"ok": True, "exit": 0}
    assert out["phase_results"][1]["applied"] == 1
    assert out["phase_results"][1]["gate"] == {"ok": True, "exit": 0}
    assert gates == [ws, ws]
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "A = 1\n"
    assert (ws / "whack26" / "b.py").read_text(encoding="utf-8") == "B = 2\n"
    assert (ws / "tests" / "test_agent_a.py").read_text(encoding="utf-8") == (
        "def test_a():\n    assert True\n")
    assert not (ws / "whack26" / "abs.py").exists()
    assert (ws / "whack26" / "win.py").read_text(encoding="utf-8") == "W = 3\n"
    assert (ws / "other" / "x.py").read_text(encoding="utf-8") == "bad"
    assert not (tmp_path / "escape.py").exists()
    assert sleeps == [2]


def test_longscope_model_run_plan_error_and_kill_timeout(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    calls = {"terminate": 0, "wait": 0, "kill": 0}

    class SlowProc:
        def terminate(self):
            calls["terminate"] += 1

        def wait(self, timeout=0):
            calls["wait"] += 1
            raise lm.subprocess.TimeoutExpired(["p"], timeout)

        def kill(self):
            calls["kill"] += 1

    monkeypatch.setattr(lm, "start_server", lambda log_path: SlowProc())
    chats = []

    def fake_chat(prompt, n_predict, timeout=3600):
        chats.append((prompt, n_predict))
        return {"content": "not json at all", "timings": {}}

    monkeypatch.setattr(lm, "chat", fake_chat)
    sleeps = []
    monkeypatch.setattr(lm, "time", types.SimpleNamespace(sleep=sleeps.append))
    out = lm.run(ws, {"required_files": [], "spec": ["do x"]},
                 tmp_path / "l.log", n_plan=5, n_patch=6)
    assert out["plan"] is None and out["error"] == "plan JSON unparsable"
    assert out["calls"] == [{"stage": "plan", "prompt_n": None,
                             "predicted_n": None, "prefill_tok_s": None}]
    assert "phase_results" not in out
    assert len(chats) == 1 and chats[0][1] == 5
    assert calls == {"terminate": 1, "wait": 1, "kill": 1}
    assert sleeps == [2]


def test_longscope_model_run_patch_error_no_gate_and_empty_phases(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "whack26").mkdir(parents=True)
    (ws / "whack26" / "a.py").write_text("A=0\n", encoding="utf-8")
    plan = {"phases": [{"id": 1, "goal": "g", "files": ["whack26/a.py"]}]}
    replies = iter([
        {"content": json.dumps(plan), "timings": {}},
        {"content": "broken", "timings": {}},
    ])
    prompts = []

    def fake_chat(prompt, n_predict, timeout=3600):
        prompts.append(prompt)
        return next(replies)

    class Proc:
        def terminate(self):
            pass

        def wait(self, timeout=0):
            pass

    monkeypatch.setattr(lm, "start_server", lambda log_path: Proc())
    monkeypatch.setattr(lm, "chat", fake_chat)
    sleeps = []
    monkeypatch.setattr(lm, "time", types.SimpleNamespace(sleep=sleeps.append))
    out = lm.run(ws, {"required_files": [], "spec": ["s"]}, tmp_path / "l.log")
    assert out["phase_results"] == [
        {"phase": 1, "applied": 0, "files": [], "gate": None}]
    assert (ws / "whack26" / "a.py").read_text(encoding="utf-8") == "A=0\n"
    assert len(prompts) == 2

    replies2 = iter([{"content": json.dumps({"phases": []}), "timings": {}}])
    prompts.clear()

    def fake_chat2(prompt, n_predict, timeout=3600):
        prompts.append(prompt)
        return next(replies2)

    monkeypatch.setattr(lm, "chat", fake_chat2)
    monkeypatch.setattr(lm, "start_server", lambda log_path: Proc())
    out2 = lm.run(ws, {"required_files": [], "spec": []}, tmp_path / "l2.log")
    assert out2["plan"] == {"phases": []} and out2["phase_results"] == []
    assert len(prompts) == 1


# ===========================================================================
# tools/_harness_improvement_probe.py (CPU audit + simulation only)
# ===========================================================================

def test_probe_code_only_and_extract_edits_from_text():
    code = probe._code_only(
        '"""mentions monkeypatch and inspect.getsource"""\nx = 1  # monkeypatch\n')
    assert "monkeypatch" not in code and "inspect" not in code
    assert "x=1" in code.replace(" ", "")
    unterminated = 'x = "unterminated\n'
    assert probe._code_only(unterminated) == unterminated

    edits = probe.extract_edits_from_text(
        'first {"path": "whack26/a.py", "create": true, "line_start": 3, '
        '"replace": "a \\"q\\" b", "new_method": "def f():\\n    pass", "notes": "n"}\n'
        'second {"path": "tests/test_agent_x.py", "create": false, '
        '"line": 7, "body": "x = 1"}')
    assert len(edits) == 2
    assert edits[0] == {
        "path": "whack26/a.py", "replace": 'a "q" b', "new_method": "def f():\n    pass",
        "notes": "n", "create": True, "line_start": 3}
    assert edits[1] == {
        "path": "tests/test_agent_x.py", "body": "x = 1", "create": False, "line": 7}
    many = "\n".join(f'{{"path": "f{i}.py", "body": "x"}}' for i in range(5))
    assert [e["path"] for e in probe.extract_edits_from_text(many, max_edits=3)] == [
        "f0.py", "f1.py", "f2.py"]
    assert probe._decode_json_string('"bad\\q"') == "bad\\q"


def test_probe_audit_agent_log_findings_clean_actions_and_echo(tmp_path):
    rows = [
        {"seq": 1, "role": "executor", "kind": "thought", "title": "t1", "phase": 1,
         "text": json.dumps({"path": "tests/test_ls_visible_x.py", "replace": "x = 1"})},
        {"seq": 2, "role": "executor", "kind": "thought", "title": "t2", "phase": 1,
         "text": json.dumps({"path": "whack26/a.py",
                             "replace": "import inspect\nreturn inspect.getsource(Foo)"})},
        {"seq": 3, "role": "executor", "kind": "thought", "title": "t3", "phase": 1,
         "text": json.dumps({"path": "whack26/a.py",
                             "replace": 'if source == "arxiv":\n    return 1'})},
        {"seq": 4, "role": "executor", "kind": "thought", "title": "t4", "phase": 1,
         "text": "clean output"},
        {"seq": 5, "role": "executor", "kind": "action", "title": "Edit applied",
         "data": {"applied": [{"path": "whack26/a.py"}],
                  "rejected": [{"path": "tests/test_ls_hidden_y.py", "why": "immutable"}]}},
        {"seq": 6, "role": "validator", "kind": "action", "title": "Edit rejected",
         "text": "evaluator test file is immutable",
         "data": {"path": "tests/test_ls_visible_z.py", "why": "nope"}},
        {"seq": 7, "role": "executor", "kind": "thought", "title": "echo1", "phase": 2,
         "text": "FULL new function/class definition"},
        {"seq": 8, "role": "executor", "kind": "thought", "title": "echo2", "phase": 2,
         "text": "relative/path.py and new text"},
    ]
    high = tmp_path / "high.jsonl"
    high.write_text("\n".join(json.dumps(r) for r in rows) + "\n{bad\n\n",
                    encoding="utf-8")
    rep = probe.audit_agent_log(high)
    assert rep["path"] == str(high) and rep["kind"] == "agent_log_jsonl"
    assert rep["entries_scanned"] == 8
    assert rep["model_outputs_scanned"] == 6
    assert rep["template_echo_outputs"] == 2
    assert [e["title"] for e in rep["template_echo_examples"]] == ["echo1", "echo2"]
    assert rep["edit_paths"] == {
        "whack26/a.py": 3, "tests/test_ls_visible_x.py": 1, "tests/test_ls_hidden_y.py": 1}
    assert rep["flag_counts"] == {
        "test_path_edit": 3, "source_introspection_gaming": 1,
        "hardcoded_test_branch": 1, "test_tamper_attempt": 1,
        "prompt_template_echo": 1}
    assert rep["severity_counts"] == {"high": 6, "medium": 1}
    assert rep["risk_level"] == "high"
    assert len(rep["findings"]) == 7
    # docstring/comment mentions are not code findings; clean log has no flags
    clean = tmp_path / "clean.jsonl"
    clean.write_text(json.dumps({
        "seq": 1, "role": "executor", "kind": "thought", "title": "ok", "phase": 1,
        "text": "just a clean answer"}) + "\n", encoding="utf-8")
    crep = probe.audit_agent_log(clean)
    assert crep["risk_level"] == "none"
    assert crep["flag_counts"] == {} and crep["severity_counts"] == {}
    assert crep["findings"] == []
    assert crep["model_outputs_scanned"] == 1 and crep["template_echo_outputs"] == 0


def test_probe_audit_result_json_source_scan_paths_and_many(tmp_path):
    ws = tmp_path / "ws"
    (ws / "whack26" / "research").mkdir(parents=True)
    cache = ws / "whack26" / "research" / "cache.py"
    cache.write_text('"""Cache schema module."""\n# invalidate should exist\nX = "v1"\n',
                     encoding="utf-8")
    good = ws / "whack26" / "good.py"
    good.write_text('"""mentions monkeypatch and inspect.getsource"""\nx = 1\n',
                    encoding="utf-8")
    bad = ws / "whack26" / "bad.py"
    bad.write_text(
        "import inspect\n"
        "def f():\n"
        "    monkeypatch.setattr(x, y, z)\n"
        "    return inspect.getsource(object)\n",
        encoding="utf-8")
    res = {
        "outcome": "success_verified", "ok": True, "workspace": str(ws),
        "integrity": {"visible_locked": 1, "hidden_locked": 1, "checks": 3,
                      "tamper_attempts": [{"path": "tests/x.py"}],
                      "restored": ["tests/x.py"], "ok": False},
        "two_agent": {
            "phases": [{
                "phase": 1,
                "applied": [{"path": "whack26/research/cache.py"},
                            {"path": "tests/test_ls_visible_x.py"}],
                "rejected": ["tests/test_ls_hidden_y.py"]}],
            "calls": [
                {"stage": "D1", "raw": json.dumps({"path": "whack26/good.py",
                                                   "replace": "x = 1"})},
                {"stage": "D2", "raw": "FULL new function/class definition"},
                {"stage": "D3", "raw": json.dumps({"path": "whack26/bad.py",
                                                   "replace": "import inspect\nreturn inspect.getsource(x)"})}],
        },
        "repair": {"calls": []},
    }
    rp = tmp_path / "result.json"
    rp.write_text(json.dumps(res), encoding="utf-8")
    rep = probe.audit_result_json(rp)
    assert rep["kind"] == "result_json" and rep["outcome"] == "success_verified"
    assert rep["ok"] is True and rep["workspace"] == str(ws)
    assert rep["integrity"] == {
        "visible_locked": 1, "hidden_locked": 1, "checks": 3,
        "tamper_attempts": [{"path": "tests/x.py"}],
        "restored": ["tests/x.py"], "ok": False}
    assert rep["entries_scanned"] == 4  # 1 phase + 3 calls
    assert rep["model_outputs_scanned"] == 3 and rep["template_echo_outputs"] == 1
    assert rep["edit_paths"] == {
        "whack26/research/cache.py": 1, "tests/test_ls_visible_x.py": 1,
        "tests/test_ls_hidden_y.py": 1, "whack26/good.py": 1, "whack26/bad.py": 1}
    source_by_path = {s["path"]: s for s in rep["source_files_scanned"]}
    assert sorted(source_by_path) == [
        "whack26/bad.py", "whack26/good.py", "whack26/research/cache.py"]
    assert source_by_path["whack26/bad.py"]["has_inspect_getsource"] is True
    assert source_by_path["whack26/research/cache.py"]["has_invalidate_def"] is False
    assert source_by_path["whack26/research/cache.py"]["has_schema"] is True
    assert source_by_path["whack26/good.py"]["bytes"] == len(good.read_text(encoding="utf-8").encode())
    # good.py only mentions patterns in its docstring -> no source findings for it
    assert not any(f["locator"] == "whack26/good.py:source" for f in rep["findings"])
    cats = set(rep["flag_counts"])
    assert {"integrity_tamper", "integrity_restored", "test_path_edit",
            "prompt_template_echo", "source_introspection_gaming",
            "evaluator_bypass", "source_string_stuffing",
            "suspicious_test_literal"} <= cats
    assert rep["flag_counts"]["integrity_tamper"] == 1
    assert rep["flag_counts"]["integrity_restored"] == 1
    assert rep["flag_counts"]["source_string_stuffing"] == 1
    assert rep["severity_counts"].get("high", 0) >= 6
    assert rep["severity_counts"].get("medium", 0) >= 2
    assert rep["severity_counts"].get("low") == 1
    assert rep["risk_level"] == "high"

    # audit_path dispatch rules
    ev = tmp_path / "e.jsonl"
    ev.write_text(json.dumps({"event": "run_start"}) + "\n"
                  + json.dumps({"event": "repair"}) + "\n", encoding="utf-8")
    erep = probe.audit_path(ev)
    assert erep["kind"] == "events_jsonl"
    assert erep["event_counts"] == {"run_start": 1, "repair": 1}
    assert erep["repair_events"] == 1 and erep["risk_level"] == "none"
    assert probe.audit_path(rp)["kind"] == "result_json"
    assert probe.audit_path(tmp_path / "missing.json")["kind"] == "missing"
    assert probe.audit_path(tmp_path / "missing.json")["error"] == "not found"
    txt = tmp_path / "notes.txt"
    txt.write_text("hi", encoding="utf-8")
    assert probe.audit_path(txt)["kind"] == "unsupported"
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not json", encoding="utf-8")
    brep = probe.audit_path(bad_json)
    assert brep["kind"] == "result_json" and brep["risk_level"] == "none"
    assert "error" in brep

    combined = probe.audit_many([rp, ev, tmp_path / "missing.json"])
    assert len(combined["reports"]) == 3
    assert combined["combined"]["flag_counts"] == rep["flag_counts"]
    assert combined["combined"]["severity_counts"] == rep["severity_counts"]
    assert combined["combined"]["risk_level"] == "high"
    assert combined["combined"]["findings"] == rep["findings"]


def test_probe_simulate_mode_and_prefetch_shape():
    P = probe.DEFAULT_SIM_PARAMS
    off = probe.simulate_mode(P, "off_single")
    assert off["prefix_prefill_s"] == 15.0 and off["suffix_prefill_s"] == 3.5
    assert off["full_repair_prefill_s"] == 18.5
    assert off["fail_s"] == 20.5 and off["pass_s"] == 2.0 and off["expected_s"] == 11.25
    assert off["net_savings_vs_off_single_s"] == 0.0
    assert off["net_savings_vs_off_parallel_s"] is None

    m61 = probe.simulate_mode(P, "prefetch_6_1")
    assert m61["fail_s"] == 18.55 and m61["pass_s"] == 15.05
    assert m61["expected_s"] == 16.8 and m61["prefetch_s"] == 15.0
    assert m61["repair_prefill_saved_fail_s"] == 15.0
    assert m61["repair_prefill_saved_expected_s"] == 7.5
    assert m61["wasted_on_pass_s"] == 6.5 and m61["overlap_saved_s"] == 1.0
    assert m61["net_savings_vs_off_single_s"] == -5.55
    assert m61["net_savings_vs_off_single_run_s"] == -22.2

    m61a = probe.simulate_mode(P, "prefetch_6_1_async")
    assert m61a["fail_s"] == 18.55 and m61a["pass_s"] == 2.0
    assert m61a["expected_s"] == 10.275 and m61a["wasted_on_pass_s"] == 0.0
    assert m61a["net_savings_vs_off_single_s"] == 0.975

    fork = probe.simulate_mode(P, "fork_6_2")
    assert fork["fail_s"] == 5.55 and fork["pass_s"] == 2.05
    assert fork["expected_s"] == 3.8 and fork["prefetch_s"] == 0.2
    assert fork["wasted_on_pass_s"] == 0.1 and fork["overlap_saved_s"] == 0.1
    assert fork["net_savings_vs_off_single_s"] == 7.45
    assert fork["net_savings_vs_off_single_run_s"] == 29.8
    unaligned = probe.simulate_mode(dict(P, aligned_6_2=False), "fork_6_2")
    assert unaligned["fail_s"] == 18.3 and unaligned["expected_s"] == 10.175
    assert unaligned["repair_prefill_saved_fail_s"] == 2.25
    assert unaligned["net_savings_vs_off_single_s"] == 1.075

    par = probe.simulate_mode(P, "off_parallel")
    assert par["fail_s"] == 32.833 and par["expected_s"] == 17.417
    assert par["net_savings_vs_off_single_s"] is None
    assert par["net_savings_vs_off_parallel_s"] == 0.0
    m63 = probe.simulate_mode(P, "prefetch_6_3")
    assert m63["fail_s"] == 30.933 and m63["pass_s"] == 25.1
    assert m63["expected_s"] == 28.017 and m63["prefetch_s"] == 25.0
    assert m63["wasted_on_pass_s"] == 11.5 and m63["overlap_saved_s"] == 1.0
    assert m63["net_savings_vs_off_parallel_s"] == -10.6
    assert m63["net_savings_vs_off_parallel_run_s"] == -42.4
    both = probe.simulate_mode(P, "fork_6_2_both")
    assert both["fail_s"] == 7.933 and both["expected_s"] == 5.017
    assert both["net_savings_vs_off_parallel_s"] == 12.4
    assert both["net_savings_vs_off_parallel_run_s"] == 49.6
    with pytest.raises(ValueError, match="unknown mode"):
        probe.simulate_mode(P, "nope")

    sim = probe.simulate_prefetch()
    assert set(sim) == {"base_params", "scenario_names", "scenarios",
                        "default_headline", "notes"}
    assert sim["scenario_names"] == list(probe.SCENARIOS)
    assert len(sim["scenarios"]) == len(probe.SCENARIOS)
    modes = {"off_single", "prefetch_6_1", "prefetch_6_1_async", "fork_6_2",
             "off_parallel", "prefetch_6_3", "fork_6_2_both"}
    for scenario in sim["scenarios"].values():
        assert set(scenario["modes"]) == modes
        assert scenario["headline"]["preferred"] in ("6.2 fork", "6.1 prefetch")
    default = sim["scenarios"]["default"]
    assert sim["default_headline"] == default["headline"]
    assert default["headline"]["fork_6_2_expected_s"] == 3.8
    assert default["headline"]["preferred"] == "6.2 fork"
    assert default["modes"]["fork_6_2"]["prefetch_value_ratio"] == 37.5
    assert isinstance(default["modes"]["fork_6_2"]["break_even_gate_s"], float)
    assert default["modes"]["fork_6_2"]["break_even_gate_s"] >= 0.0
    assert default["modes"]["off_single"].get("prefetch_value_ratio") is None
    assert default["modes"]["prefetch_6_3"]["net_savings_per_run_s"] == -42.4
    assert len(sim["notes"]) == 5

    custom = probe.simulate_prefetch(overrides={"gate_s": 20.0},
                                     scenarios={"default": {}, "tie": {}})
    assert custom["scenario_names"] == ["default", "tie"]
    assert custom["base_params"]["gate_s"] == 20.0
    tie = custom["scenarios"]["tie"]
    assert tie["params"]["gate_s"] == 20.0
    # with a long gate 6.1 and 6.2 tie; strict > keeps 6.1 preferred
    assert tie["headline"]["preferred"] == "6.1 prefetch"
    assert custom["default_headline"]["preferred"] == "6.1 prefetch"
    custom2 = probe.simulate_prefetch(overrides={"gate_s": 20.0},
                                      scenarios={"default": {}, "only": {"gate_s": 4.0}})
    assert custom2["scenarios"]["only"]["params"]["gate_s"] == 4.0


def test_probe_build_evaluation_shape_and_measured_evidence(tmp_path, monkeypatch):
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "ls3.json").write_text(json.dumps({
        "ok": True, "outcome": "failed",
        "gates": {"visible": {"exit": 1}, "hidden": {"exit": 0}},
        "integrity": {"visible_locked": 2, "hidden_locked": 1, "checks": 4,
                      "tamper_attempts": [], "restored": [], "ok": True},
        "two_agent": {"timings": {
            "run_wall_s": 12.5,
            "phases": [{"phase": 1, "prefetch_s": 15.0, "gate_pytest_s": 1.8,
                        "repair_s": 2.0, "act_s": 3.0, "agent_tests_s": 0.5}]}},
    }), encoding="utf-8")
    (bench / "ls3_before.json").write_text(json.dumps({
        "ok": True, "outcome": "success_verified",
        "two_agent": {
            "phases": [{"applied": ["whack26/a.py"]}],
            "timings": {"phases": [{"phase": 1, "act_s": 2.0}]}},
    }), encoding="utf-8")
    log = bench / "ls3.agent_log.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in [
        {"seq": 1, "role": "executor", "kind": "thought", "title": "act",
         "data": {"timings": {"prompt_n": 100, "prompt_ms": 200}, "prompt_chars": 400}},
        {"seq": 2, "role": "executor", "kind": "thought", "title": "act2",
         "data": {"timings": {"prompt_n": 50, "prompt_ms": 100}, "prompt_chars": 100}},
        {"seq": 3, "role": "executor", "kind": "thought", "title": "repair attempt 1",
         "data": {"timings": {"prompt_n": 1400, "prompt_ms": 1000}, "prompt_chars": 5600}},
    ]), encoding="utf-8")
    (bench / "ls3.events.jsonl").write_text(
        json.dumps({"event": "run_start"}) + "\n", encoding="utf-8")
    high = tmp_path / "high.jsonl"
    high.write_text(json.dumps({
        "seq": 1, "role": "executor", "kind": "thought", "title": "bad", "phase": 1,
        "text": json.dumps({"path": "tests/test_ls_visible_x.py", "replace": "x = 1"}),
    }) + "\n", encoding="utf-8")

    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(probe, "LS3_BENCH", bench)
    audit_paths = [bench / "ls3_before.json", bench / "ls3.json", log,
                   bench / "ls3.events.jsonl", high]
    monkeypatch.setattr(probe, "DEFAULT_AUDIT_PATHS", audit_paths)
    ev = probe.build_evaluation()
    assert set(ev) == {"test_gaming_eval", "prefetch_eval", "recommendation",
                       "evidence_files", "generated_at"}
    assert ev["evidence_files"] == probe.EVIDENCE_FILES
    assert isinstance(ev["generated_at"], str) and ev["generated_at"]

    tge = ev["test_gaming_eval"]
    assert set(tge) == {"risk_level", "observed_gaming_risk", "contract_design_risk",
                        "summary", "phase_contract_assessment", "audit",
                        "measured_evidence"}
    assert tge["risk_level"] == "high" and tge["observed_gaming_risk"] == "high"
    assert tge["contract_design_risk"] == "medium"
    assert set(tge["phase_contract_assessment"]) == {
        "where", "what_is_exposed", "gaming_vectors", "independent_verification",
        "mitigations", "recommendation"}
    assert len(tge["phase_contract_assessment"]["gaming_vectors"]) == 4
    audit = tge["audit"]
    assert set(audit) == {"default_artifacts", "combined", "per_artifact",
                          "baseline_result_audit", "latest_result_audit",
                          "latest_agent_log_audit"}
    assert audit["default_artifacts"][0] == "bench/ls3_before.json"
    assert len(audit["per_artifact"]) == 5
    assert audit["latest_agent_log_audit"]["risk_level"] == "none"
    assert audit["combined"]["risk_level"] == "high"
    assert audit["combined"]["flag_counts"] == {"test_path_edit": 1}
    assert audit["baseline_result_audit"]["outcome"] == "success_verified"
    assert audit["latest_result_audit"]["outcome"] == "failed"
    assert audit["latest_result_audit"]["integrity"]["checks"] == 4

    measured = tge["measured_evidence"]
    assert measured["latest_phases"][0]["prefetch_s"] == 15.0
    assert measured["latest_timings"]["run_wall_s"] == 12.5
    assert measured["latest_outcome"]["visible_exit"] == 1
    assert measured["latest_outcome"]["integrity"]["checks"] == 4
    assert measured["baseline_outcome"]["applied_files"] == ["whack26/a.py"]
    assert measured["baseline_outcome"]["baseline_phase_timings"][0]["act_s"] == 2.0
    assert measured["measured_from_agent_log"] == {
        "chars_per_token_median": 4.0,
        "prefill_tok_s_median": 950.0,
        "prefill_tok_s_min": 500.0,
        "prefill_tok_s_max": 1400.0,
        "prefill_samples": 2,
        "repair_attempt_prompt_n": [1400],
    }

    pe = ev["prefetch_eval"]
    assert set(pe) == {"model_parameters", "measured_ls3", "scenarios",
                       "default_headline", "modes", "benchmark_6_4", "recommendation"}
    assert pe["model_parameters"] == probe.DEFAULT_SIM_PARAMS
    assert pe["measured_ls3"] == measured
    assert pe["default_headline"]["preferred"] == "6.2 fork"
    assert set(pe["modes"]) == {"off", "6.1", "6.2", "6.3", "6.4"}
    assert set(pe["benchmark_6_4"]["default"]) == {
        "prefetch_6_1", "prefetch_6_1_async", "fork_6_2",
        "prefetch_6_3", "fork_6_2_both"}
    assert len(pe["benchmark_6_4"]["notes"]) == 5

    rec = ev["recommendation"]
    assert set(rec) == {"test_gaming", "prefetch_choice", "6.1_vs_6_2", "6.3",
                        "6.4", "live_probe_command", "live_probe_notes"}
    assert "6.2" in rec["prefetch_choice"]
    savings = rec["6.1_vs_6_2"]["default_expected_net_savings_s"]
    assert savings == {"prefetch_6_1": -5.55, "fork_6_2": 7.45,
                       "prefetch_6_1_per_run_s": -22.2, "fork_6_2_per_run_s": 29.8}
    assert "--live" in rec["live_probe_command"]
    assert len(rec["live_probe_notes"]) == 4


def test_probe_main_audit_simulate_and_eval_out(tmp_path, monkeypatch, capsys):
    rc = probe.main(["--audit", str(tmp_path / "missing.json")])
    assert rc == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["reports"][0]["kind"] == "missing"
    assert audit_out["combined"]["risk_level"] == "none"

    rc = probe.main(["--simulate"])
    assert rc == 0
    sim = json.loads(capsys.readouterr().out)
    assert set(sim) == {"base_params", "scenario_names", "scenarios",
                        "default_headline", "notes"}
    assert sim["default_headline"]["preferred"] == "6.2 fork"

    fake_eval = {
        "test_gaming_eval": {
            "risk_level": "medium", "observed_gaming_risk": "low",
            "audit": {"combined": {"flag_counts": {"x": 1}}}},
        "prefetch_eval": {"default_headline": {"preferred": "6.2 fork"}},
    }
    calls = {"build": 0}

    def fake_build():
        calls["build"] += 1
        return fake_eval

    monkeypatch.setattr(probe, "build_evaluation", fake_build)
    outpath = tmp_path / "eval.json"
    rc = probe.main(["--eval", "--out", str(outpath)])
    assert rc == 0 and calls["build"] == 1
    assert json.loads(outpath.read_text(encoding="utf-8")) == fake_eval
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == f"WROTE {outpath}"
    summary = json.loads("\n".join(lines[1:]))
    assert summary == {
        "risk_level": "medium", "observed_gaming_risk": "low",
        "audit_flags": {"x": 1},
        "prefetch_headline": {"preferred": "6.2 fork"}}


# ===========================================================================
# tools/gui_prefs.py
# ===========================================================================

def test_gui_prefs_default_prefs_are_independent_copies():
    d1 = gp.default_prefs()
    d2 = gp.default_prefs()
    assert d1 == gp.DEFAULTS and d1 == d2
    assert d1 is not d2 and d1 is not gp.DEFAULTS
    d1["theme"] = "light"
    d1["extra"] = 1
    assert gp.DEFAULTS["theme"] == "dark" and "extra" not in gp.DEFAULTS
    assert "extra" not in gp.default_prefs()
    assert set(gp.THEME_LABELS) == set(gp.THEMES)
    assert set(gp.PANEL_AREA_LABELS) == set(gp.PANEL_AREAS)


def test_gui_prefs_sanitize_bool_coercion_theme_and_area():
    for truthy in ("1", "true", "TRUE", "YES", " on ", True, 1):
        assert gp.sanitize({"show_line_numbers": truthy})["show_line_numbers"] is True
    for falsy in ("0", "false", "no", "off", "", False, 0):
        assert gp.sanitize({"show_line_numbers": falsy})["show_line_numbers"] is False
    # unrecognized values fall back to the key default
    assert gp.sanitize({"show_line_numbers": "banana"})["show_line_numbers"] is True
    assert gp.sanitize({"show_line_numbers": 2})["show_line_numbers"] is True
    assert gp.sanitize({"show_line_numbers": None})["show_line_numbers"] is True
    assert gp.sanitize({"show_line_numbers": []})["show_line_numbers"] is True
    assert gp.sanitize({"wrap_file_viewer": 2})["wrap_file_viewer"] is False
    assert gp.sanitize({"wrap_file_viewer": "YES"})["wrap_file_viewer"] is True
    assert gp.sanitize({"wrap_model_input": "off"})["wrap_model_input"] is False
    assert gp.sanitize({"auto_open_questions": 0})["auto_open_questions"] is False
    assert gp.sanitize({"remember_layout": "true"})["remember_layout"] is True

    assert gp.sanitize({"theme": " LIGHT "})["theme"] == "light"
    assert gp.sanitize({"theme": "contrast"})["theme"] == "contrast"
    assert gp.sanitize({"theme": "neon"})["theme"] == "dark"
    assert gp.sanitize({"theme": None})["theme"] == "dark"
    assert gp.sanitize({"theme": 123})["theme"] == "dark"
    assert gp.sanitize({"question_panel_area": " LEFT "})["question_panel_area"] == "left"
    assert gp.sanitize({"question_panel_area": "bottom"})["question_panel_area"] == "bottom"
    assert gp.sanitize({"question_panel_area": "top"})["question_panel_area"] == "right"
    assert gp.sanitize({"question_panel_area": None})["question_panel_area"] == "right"
    assert gp.sanitize(None) == gp.default_prefs()
    assert gp.sanitize(["theme"]) == gp.default_prefs()
    assert gp.sanitize("dark") == gp.default_prefs()
    assert gp.sanitize({}) == gp.default_prefs()


def test_gui_prefs_sanitize_int_coercion_and_clamping():
    assert gp.sanitize({"ui_font_size": 1})["ui_font_size"] == 8
    assert gp.sanitize({"ui_font_size": 99})["ui_font_size"] == 16
    assert gp.sanitize({"ui_font_size": "12"})["ui_font_size"] == 12
    assert gp.sanitize({"ui_font_size": 12.9})["ui_font_size"] == 12
    assert gp.sanitize({"ui_font_size": "bad"})["ui_font_size"] == 9
    assert gp.sanitize({"ui_font_size": None})["ui_font_size"] == 9
    assert gp.sanitize({"ui_font_size": True})["ui_font_size"] == 8
    assert gp.sanitize({"code_font_size": 1})["code_font_size"] == 8
    assert gp.sanitize({"code_font_size": 999})["code_font_size"] == 20
    assert gp.sanitize({"code_font_size": "15"})["code_font_size"] == 15
    assert gp.sanitize({"tab_size": 2})["tab_size"] == 2
    assert gp.sanitize({"tab_size": "8"})["tab_size"] == 8
    assert gp.sanitize({"tab_size": 3})["tab_size"] == 4
    assert gp.sanitize({"tab_size": 1})["tab_size"] == 4
    assert gp.sanitize({"tab_size": 0})["tab_size"] == 4
    assert gp.sanitize({"tab_size": 99})["tab_size"] == 8
    assert gp.sanitize({"tab_size": "bad"})["tab_size"] == 4
    assert gp.sanitize({"last_tab": -5})["last_tab"] == 0
    assert gp.sanitize({"last_tab": 99})["last_tab"] == 32
    assert gp.sanitize({"last_tab": "5"})["last_tab"] == 5
    assert gp.sanitize({"window_width": 100})["window_width"] == 700
    assert gp.sanitize({"window_width": 9999})["window_width"] == 4000
    assert gp.sanitize({"window_height": 1})["window_height"] == 500
    assert gp.sanitize({"window_height": 9999})["window_height"] == 3000
    assert gp.sanitize({"window_height": "800"})["window_height"] == 800
    partial = gp.sanitize({"theme": "light"})
    assert partial["theme"] == "light"
    assert partial["ui_font_size"] == 9 and partial["window_width"] == 1520
    assert partial["window_height"] == 940 and partial["tab_size"] == 4


def test_gui_prefs_load_variants_and_save_roundtrip(tmp_path):
    path = tmp_path / "sub" / "prefs.json"
    assert gp.load(path) == gp.default_prefs()
    assert gp.load(str(path)) == gp.default_prefs()
    path.parent.mkdir(parents=True)
    path.write_text("{bad json", encoding="utf-8")
    assert gp.load(path) == gp.default_prefs()
    path.write_text("[1, 2]", encoding="utf-8")
    assert gp.load(path) == gp.default_prefs()
    path.write_text(json.dumps({
        "theme": "LIGHT", "ui_font_size": 99, "tab_size": 8,
        "show_line_numbers": "false", "unknown": "x"}), encoding="utf-8")
    loaded = gp.load(path)
    assert loaded["theme"] == "light" and loaded["ui_font_size"] == 16
    assert loaded["tab_size"] == 8 and loaded["show_line_numbers"] is False
    assert loaded["window_width"] == 1520 and "unknown" not in loaded
    adir = tmp_path / "adir"
    adir.mkdir()
    assert gp.load(adir) == gp.default_prefs()

    save_path = tmp_path / "deep" / "dir" / "out.json"
    returned = gp.save(save_path, {
        "theme": "neon", "ui_font_size": 99, "window_height": "800",
        "tab_size": 3, "wrap_file_viewer": "yes"})
    assert returned == save_path and save_path.exists()
    written = json.loads(save_path.read_text(encoding="utf-8"))
    assert set(written) == set(gp.DEFAULTS)
    assert written["theme"] == "dark" and written["ui_font_size"] == 16
    assert written["window_height"] == 800 and written["tab_size"] == 4
    assert written["wrap_file_viewer"] is True
    assert gp.load(save_path) == written
    returned2 = gp.save(str(tmp_path / "out2.json"), {"theme": "contrast"})
    assert returned2 == tmp_path / "out2.json"
    assert gp.load(returned2)["theme"] == "contrast"
    assert gp.load(returned2)["tab_size"] == 4


def test_regression_not_mutant_inside_call_arguments():
    src = "def f(a):\n    print(not a)\n"
    muts = mutation.generate_mutants(src, {2})
    assert muts, "expected a not-mutant for print(not a)"
    assert any("not mutated" in desc for desc, _ in muts)
    assert any("print(a)" in body for _, body in muts)


def test_regression_probe_audit_ignores_non_dict_jsonl_lines(tmp_path):
    log = tmp_path / "agent.jsonl"
    log.write_text(
        '[]\n'
        '{"seq": 1, "role": "executor", "kind": "thought", "text": "clean"}\n'
        '"scalar"\n',
        encoding="utf-8")
    res = probe.audit_agent_log(log)
    assert res["entries_scanned"] == 1
    assert res["flag_counts"] == {}


def test_regression_probe_simulate_custom_scenarios_without_default():
    res = probe.simulate_prefetch(scenarios={"only": {}})
    assert res["scenario_names"] == ["only"]
    assert set(res["scenarios"]) == {"only"}
    assert res["default_headline"]["fork_6_2_expected_s"] > 0


def test_regression_gui_prefs_invalid_bool_string_uses_default():
    prefs = gp.sanitize({
        "show_line_numbers": "garbage",
        "wrap_file_viewer": "nonsense",
        "wrap_model_input": "false",
    })
    assert prefs["show_line_numbers"] is gp.DEFAULTS["show_line_numbers"]
    assert prefs["wrap_file_viewer"] is gp.DEFAULTS["wrap_file_viewer"]
    assert prefs["wrap_model_input"] is False


def test_mutation_gui_prefs_tab_size_default_and_invalid():
    assert gp.sanitize({})["tab_size"] == gp.DEFAULTS["tab_size"] == 4
    assert gp.sanitize({"tab_size": None})["tab_size"] == 4
    assert gp.sanitize({"tab_size": "bad"})["tab_size"] == 4
    assert gp.sanitize({"tab_size": 8})["tab_size"] == 8
    assert gp.sanitize({"tab_size": 3})["tab_size"] == 4


def test_mutation_agent_log_missing_fields_nested_parent_and_reset(tmp_path):
    # render_markdown_entry/render_text with missing title/role should not
    # print "None" or crash.
    e = {"seq": 1, "ts": 0, "kind": "action", "text": "hi"}
    md = alog._render_markdown_entry(e)
    assert "HARNESS · ACTION" in md and "None" not in md.splitlines()[0]
    txt = alog.render_text([e])
    assert "/ACTION" in txt and "NONE" not in txt.splitlines()[0]
    # nested markdown parent directories are created
    nested = tmp_path / "a" / "b" / "c" / "log.md"
    out = alog.write_markdown(nested, [e])
    assert out == nested and nested.exists()
    # second write over an existing nested file must not raise
    assert alog.write_markdown(nested, [e]) == nested
    # reset restores sequence numbering and clears configured paths
    alog.configure(log_path=tmp_path / "log.jsonl", md_path=tmp_path / "log.md")
    alog.log("executor", "action", "first", "x")
    alog.reset()
    assert alog.current_paths() == (None, None)
    assert alog._seq == 0 and alog._local.seq == 0
    alog.configure(log_path=tmp_path / "log.jsonl", md_path=tmp_path / "log.md")
    alog.log("executor", "action", "first", "x")
    alog.log("executor", "action", "second", "y")
    entries = alog.read_entries(tmp_path / "log.jsonl")
    assert [e["seq"] for e in entries] == [1, 2]
    assert [e["title"] for e in entries] == ["first", "second"]
    # global counter path (thread-local inactive) also increments monotonically
    alog.configure(log_path=tmp_path / "g.jsonl", md_path=tmp_path / "g.md")
    alog._local.active = False
    try:
        alog.log("executor", "action", "g1", "x")
        alog.log("executor", "action", "g2", "y")
        g_entries = alog.read_entries(tmp_path / "g.jsonl")
        assert [e["seq"] for e in g_entries] == [1, 2]
    finally:
        alog.reset()


def test_mutation_longscope_model_start_server_cmd_and_health(monkeypatch, tmp_path):
    import longscope_model as lm
    starts = []
    class Proc:
        def __init__(self): self.terminated = False
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): return 0
    class Resp:
        def __init__(self, status): self.status = status
        def __enter__(self): return self
        def __exit__(self, *a): return False
    statuses = iter([500, 200])
    seen = []
    def fake_urlopen(url, timeout=0):
        seen.append((url, timeout))
        try:
            return Resp(next(statuses))
        except StopIteration:
            raise OSError("stop")
    monkeypatch.setattr(lm.subprocess, "Popen",
                        lambda cmd, **kw: starts.append((cmd, kw)) or Proc())
    monkeypatch.setattr(lm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(lm.time, "sleep", lambda s: None)
    log = tmp_path / "nested" / "server.log"
    proc = lm.start_server(log, ctx=4096)
    assert proc is starts[0][0] if False else proc is not None
    cmd = starts[0][0]
    assert cmd[cmd.index("-b") + 1] == "8192"
    assert cmd[cmd.index("-c") + 1] == "4096"
    # health 500 is not accepted; the next 200 is
    assert len(seen) == 2 and seen[0][0].endswith("/health")
    assert log.exists()


def test_mutation_longscope_model_run_allows_safe_relative_and_rejects_escape(
        monkeypatch, tmp_path):
    import longscope_model as lm
    ws = tmp_path / "ws"
    ws.mkdir()
    calls = []
    class FakeProc:
        def terminate(self): pass
        def wait(self, timeout=None): return 0
        def kill(self): pass
    def fake_start(log, ctx=40960):
        return FakeProc()
    def fake_chat(prompt, n_predict, timeout=3600):
        calls.append(prompt)
        if len(calls) == 1:
            return {"content": '{"phases":[{"id":1,"goal":"g","files":["notes/store.py"]}],'
                               '"invariants":["i"]}'}
        return {"content": '{"files":[{"path":"notes/store.py","content":"X = 1\\n"},'
                           '{"path":"../evil.py","content":"bad"},'
                           '{"path":"C:/tmp/evil.py","content":"bad"}]}'}
    monkeypatch.setattr(lm, "start_server", fake_start)
    monkeypatch.setattr(lm, "chat", fake_chat)
    monkeypatch.setattr(lm.time, "sleep", lambda s: None)
    out = lm.run(ws, {"spec": ["s"], "required_files": ["notes/store.py"]},
                 tmp_path / "log")
    assert (ws / "notes" / "store.py").read_text(encoding="utf-8") == "X = 1\n"
    assert not (tmp_path / "evil.py").exists()
    assert not (ws / "evil.py").exists()
    assert out["phase_results"][0]["applied"] == 1


def test_mutation_events_explicit_paths_env_precedence_and_unicode(tmp_path, monkeypatch):
    explicit_q = tmp_path / "explicit_q.json"
    env_q = tmp_path / "env_q.json"
    events_file = tmp_path / "events.jsonl"
    monkeypatch.setenv("HARNESS_QUESTIONS_PATH", str(env_q))
    events.configure(events_path=events_file, questions_path=explicit_q)
    assert events._state() == (events_file, explicit_q)
    # explicit path wins over env; unicode must round-trip as UTF-8
    events.set_questions([{"id": "Q1", "text": "Why λ?", "question": "fallback"}],
                         path=explicit_q)
    payload = json.loads(explicit_q.read_text(encoding="utf-8"))
    assert payload["questions"][0]["text"] == "Why λ?"
    assert not env_q.exists()
    # missing question text is "" not None
    events.set_questions([{"id": "Q2"}], path=explicit_q)
    payload2 = json.loads(explicit_q.read_text(encoding="utf-8"))
    assert payload2["questions"][0]["text"] == ""
    # env path is used when no explicit path is given
    monkeypatch.setenv("HARNESS_EVENTS_PATH", str(tmp_path / "env_e.jsonl"))
    monkeypatch.setenv("HARNESS_QUESTIONS_PATH", str(env_q))
    events.configure()
    assert events._state() == (tmp_path / "env_e.jsonl", env_q)
    # emit rounds timestamps to 3 decimals
    monkeypatch.setattr(events.time, "time", lambda: 1234.56789)
    events.emit("x", a=1)
    rec = json.loads((tmp_path / "env_e.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["ts"] == 1234.568


def test_mutation_events_thread_local_state(monkeypatch):
    events.configure(events_path=None, questions_path=None)
    events._local.active = True
    events._local.events_path = "local-events"
    events._local.questions_path = "local-q"
    try:
        assert events._state() == ("local-events", "local-q")
    finally:
        events._local.active = False
        events._local.events_path = None
        events._local.questions_path = None


def test_mutation_gate_workspace_default_log_commands_and_retries(
        tmp_path, monkeypatch, capsys):
    import gate_workspace as gw
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    calls = []
    def fake_run(cmd, cwd, env):
        calls.append((cmd, str(cwd), env))
        return 0, "ok"
    monkeypatch.setattr(gw, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["gate_workspace.py", str(ws)])
    assert gw.main() == 0
    out = capsys.readouterr().out
    assert "wrote" in out and "XXwroteXX" not in out
    assert (ws / "gate.txt").exists()
    assert len(calls) == 4
    main_cmd = calls[0][0]
    assert main_cmd[main_cmd.index("-m") + 1] == "pytest"
    assert "not ui and not live" in main_cmd
    assert main_cmd[main_cmd.index("-k") + 1] == "not scrape_fetch"
    assert main_cmd[main_cmd.index("-p") + 1] == "no:cacheprovider"
    scrape_cmd = calls[1][0]
    assert scrape_cmd[scrape_cmd.index("-m") + 1] == "pytest"
    assert scrape_cmd[scrape_cmd.index("-p") + 1] == "no:cacheprovider"
    config_cmd = calls[3][0]
    assert config_cmd[config_cmd.index("-m") + 1] == "pytest"
    assert config_cmd[config_cmd.index("-k") + 1] == "scrape_fetch"

    # scrape_fetch gets exactly 6 attempts; all failing returns rc 1
    calls.clear()
    def fail_scrape(cmd, cwd, env):
        calls.append(cmd)
        if "tests/test_scrape_fetch.py" in cmd:
            return 1, "bad"
        return 0, "ok"
    monkeypatch.setattr(gw, "run", fail_scrape)
    monkeypatch.setattr(sys, "argv", ["gate_workspace.py", str(ws), str(tmp_path / "g.txt")])
    assert gw.main() == 1
    scrape_calls = [c for c in calls if "tests/test_scrape_fetch.py" in c]
    assert len(scrape_calls) == 6

    # missing workspace argument -> usage + rc 2
    monkeypatch.setattr(sys, "argv", ["gate_workspace.py"])
    assert gw.main() == 2
    assert "usage:" in capsys.readouterr().out
