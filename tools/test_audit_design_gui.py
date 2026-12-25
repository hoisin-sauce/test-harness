"""Regression tests for audit findings in design.py / gui_config.py / model_policy.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import design  # noqa: E402
import gui_config as gc  # noqa: E402
import model_policy as mp  # noqa: E402


# ---------------------------------------------------------------------------
# model_policy.py
# ---------------------------------------------------------------------------

def _policy_profiles(tmp_path: Path) -> dict:
    small = tmp_path / "UD-IQ2_S"
    large = tmp_path / "UD-IQ2_XXS"
    small.mkdir()
    large.mkdir()
    sm = small / "small-00001.gguf"
    sp = small / "small-00002.gguf"
    lm = large / "large-00001.gguf"
    lp = large / "large-00002.gguf"
    for p in (sm, sp, lm, lp):
        p.write_bytes(b"x")
    return {
        "small": {"model": str(sm), "ple": str(sp), "ctx": 65536},
        "large": {"model": str(lm), "ple": str(lp), "ctx": 131072},
    }


def _policy_ws_task(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "whack26" / "pkg").mkdir(parents=True)
    (ws / "whack26" / "pkg" / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    task = {
        "id": "audit",
        "spec": ["Change module a."],
        "required_files": ["whack26/pkg/mod.py"],
        "phases": [{"id": 1, "goal": "first"}, {"id": 2, "goal": "second"}],
    }
    return ws, task


def test_model_policy_zero_max_tokens_uses_fraction(tmp_path, monkeypatch):
    profs = _policy_profiles(tmp_path)
    ws, task = _policy_ws_task(tmp_path)
    monkeypatch.setattr(mp, "estimate_task_peak",
                        lambda *a, **k: {"estimated_peak_tokens": 40000})
    for raw in ("0", "", "  "):
        info = mp.resolve_policy(
            ws, task, env={"HARNESS_POLICY_SMALL_MAX_TOKENS": raw}, profiles=profs)
        assert info["small_threshold"] == int(65536 * mp.DEFAULT_SMALL_MAX_FRACTION)
        assert info["profile"] == "small"


def test_model_policy_nonfinite_and_invalid_numeric_env(tmp_path, monkeypatch):
    profs = _policy_profiles(tmp_path)
    ws, task = _policy_ws_task(tmp_path)
    for bad in ("nan", "inf", "-inf", "1e309", "nope", "0"):
        est = mp.estimate_task_peak(ws, task, chars_per_token=bad)
        assert est["initial_prompt_tokens"] > 0
        assert 1.0 <= est["chars_per_token"] <= 1000.0
    est_inf = mp.estimate_task_peak(ws, task, chars_per_token=float("inf"))
    assert est_inf["chars_per_token"] == mp.DEFAULT_CHARS_PER_TOKEN
    est_nan = mp.estimate_task_peak(ws, task, chars_per_token=float("nan"))
    assert est_nan["chars_per_token"] == mp.DEFAULT_CHARS_PER_TOKEN
    monkeypatch.setattr(mp, "estimate_task_peak",
                        lambda *a, **k: {"estimated_peak_tokens": 1000})

    env = {
        "HARNESS_POLICY_SMALL_MAX_FRACTION": "nan",
        "HARNESS_POLICY_SMALL_MAX_TOKENS": "1e309",
        "HARNESS_POLICY_SMALL_CTX": "bad",
        "HARNESS_POLICY_RESERVE_BASE": "inf",
        "HARNESS_POLICY_RESERVE_PER_PHASE": "nope",
    }
    info = mp.resolve_policy(ws, task, env=env, profiles=profs)
    assert info["profile"] == "small"
    assert info["small_threshold"] == int(65536 * mp.DEFAULT_SMALL_MAX_FRACTION)
    assert info["ctx"] == 65536

    # Unbounded fraction clamps to [0, 1].
    info_hi = mp.resolve_policy(
        ws, task, env={"HARNESS_POLICY_SMALL_MAX_FRACTION": "5.0"}, profiles=profs)
    assert info_hi["small_threshold"] == 65536
    info_lo = mp.resolve_policy(
        ws, task, env={"HARNESS_POLICY_SMALL_MAX_FRACTION": "-2"}, profiles=profs)
    assert info_lo["small_threshold"] == 0

    # Explicit model with invalid ctx falls back to the chosen profile ctx.
    custom = tmp_path / "custom-IQ2_S.gguf"
    custom.write_bytes(b"x")
    info_ctx = mp.resolve_policy(
        ws, task,
        env={"HARNESS_MODEL": str(custom), "HARNESS_CTX": "1e309"}, profiles=profs)
    assert info_ctx["model"] == str(custom)
    assert info_ctx["ctx"] == 65536


def test_gui_auto_policy_env_does_not_force_default_model_or_ctx(tmp_path, monkeypatch):
    profs = _policy_profiles(tmp_path)
    ws, task = _policy_ws_task(tmp_path)
    cfg = gc.default_config()
    cfg["HARNESS_MODEL_POLICY"] = "auto"
    env = gc.env_for(cfg)
    assert env["HARNESS_MODEL_POLICY"] == "auto"
    assert "HARNESS_MODEL" not in env
    assert "HARNESS_PLE" not in env
    assert "HARNESS_CTX" not in env
    monkeypatch.setattr(mp, "estimate_task_peak",
                        lambda *a, **k: {"estimated_peak_tokens": 1000})
    info = mp.resolve_policy(ws, task, env=env, profiles=profs)
    assert info["profile"] == "small" and info["ctx"] == 65536

    # Explicit non-default GUI values remain overrides under auto policy.
    explicit = dict(cfg, HARNESS_CTX=32768, HARNESS_MODEL=str(profs["large"]["model"]))
    env_explicit = gc.env_for(explicit)
    assert env_explicit["HARNESS_CTX"] == "32768"
    assert env_explicit["HARNESS_MODEL"] == str(profs["large"]["model"])
    assert "HARNESS_PLE" not in env_explicit
    info2 = mp.resolve_policy(ws, task, env=env_explicit, profiles=profs)
    assert info2["model"] == str(profs["large"]["model"])
    assert info2["ctx"] == 32768


# ---------------------------------------------------------------------------
# gui_config.py
# ---------------------------------------------------------------------------

def test_gui_coerce_config_overflow_nonfinite_clamp_and_bool_trim():
    cfg = gc.coerce_config({
        "HARNESS_GATE_TIMEOUT_S": "1e309",
        "HARNESS_MAX_WALL_S": "inf",
        "HARNESS_CTX": "nan",
        "HARNESS_SPS": "-5",
        "HARNESS_LRU_HIGH_WATER": "1e309",
        "HARNESS_LRU_LOW_WATER": "9.0",
        "HARNESS_NP": "0",
        "HARNESS_REPAIR_ATTEMPTS": "999",
        "HARNESS_SELF_REVIEW": "  YES  ",
        "HARNESS_MUTATION": " Off ",
        "HARNESS_SKELETON_MAX_CHARS": "9e9",
    })
    assert cfg["HARNESS_GATE_TIMEOUT_S"] == 600
    assert cfg["HARNESS_MAX_WALL_S"] == 0
    assert cfg["HARNESS_CTX"] == 131072
    assert cfg["HARNESS_SPS"] == 0.0
    assert cfg["HARNESS_LRU_HIGH_WATER"] == 0.8
    assert cfg["HARNESS_LRU_LOW_WATER"] == 1.0
    assert cfg["HARNESS_NP"] == 1
    assert cfg["HARNESS_REPAIR_ATTEMPTS"] == 12
    assert cfg["HARNESS_SELF_REVIEW"] is True
    assert cfg["HARNESS_MUTATION"] is False
    assert cfg["HARNESS_SKELETON_MAX_CHARS"] == 2000000  # clamped to max
    # non-dict input is treated like missing config
    assert gc.coerce_config("nope") == gc.default_config()  # type: ignore[arg-type]


def test_gui_preview_command_quotes_metacharacters_and_keeps_one_line_per_env():
    cfg = gc.default_config()
    prev = gc.preview_command(cfg)
    lines = prev.splitlines()
    stop_lines = [ln for ln in lines if ln.startswith("set HARNESS_STOP_SEQS=")]
    assert len(stop_lines) == 1
    assert "```" in stop_lines[0] and "\\n" in stop_lines[0]
    assert not any(ln.startswith("```") or ln.startswith("## File:") for ln in lines)
    assert "set HARNESS_CTX=131072" in prev

    cfg2 = gc.default_config()
    cfg2.update({
        "HARNESS_STOP_SEQS": "a&b|c<d>e%f!g",
        "HARNESS_SERVER_ARGS": "a&b|c<d>e%f!g",
        "job_name": "x&y",
    })
    prev2 = gc.preview_command(cfg2)
    assert "setlocal DisableDelayedExpansion" in prev2.splitlines()
    val_lines = [ln for ln in prev2.splitlines() if ln.startswith("set HARNESS_STOP_SEQS=")]
    assert len(val_lines) == 1
    assert "a^&b^|c^<d^>e%%f!g" in val_lines[0]
    assert '"x&y"' in prev2
    assert len(prev2.splitlines()) >= len(lines)


def test_gui_summarize_run_result_survives_malformed_nested_shapes(tmp_path):
    p = tmp_path / "bad_shapes.json"
    p.write_text(json.dumps({
        "task": "x", "mode": "agent", "outcome": "gates_failed",
        "outcome_detail": ["not", "a", "dict"],
        "gates": ["bad"],
        "oracle": {"final": "bad"},
        "oracle_gate": {"counts": "bad"},
        "corpus": "bad",
        "integrity": {"ok": False, "tamper_attempts": "bad"},
        "two_agent": {
            "protocol": "design",
            "design": {"status": "x", "questions": "bad",
                       "clarifications": {"a": 1},
                       "design": {"requirements": "bad", "tests": 5, "phases": None}},
            "phases": ["bad", {"phase": 1, "gate": "bad", "oracle": None,
                               "applied": "abc", "rejected": 5}],
            "agent_tests": ["bad", {"written": True, "discarded": False,
                                    "vacuous": False}],
            "mutation": ["bad", {"total": "bad", "killed": "nan",
                                 "survived": 5, "uncovered": "x"}],
            "calls": ["bad", {"stage": "phase-repair",
                              "applied": 5, "rejected": "x"}],
        },
    }), encoding="utf-8")
    s = gc.summarize_run_result(p)
    assert s is not None
    assert s["visible_exit"] is None and s["oracle_counts"] == "bad"
    assert s["reasons"] == []
    assert s["design_requirements"] == 0 and s["design_tests"] == 0
    assert s["questions"] == [] and s["clarifications"] == []
    assert s["phases"] == [{"phase": 1, "gate_exit": None, "oracle_ok": None,
                            "applied": 0, "rejected": 0}]
    assert s["mutation"] == {"total": 0, "killed": 0, "survived": 0, "uncovered": 0}
    assert s["agent_tests"] == 2 and s["agent_tests_kept"] == 1
    assert s["repair_calls"] == 1 and s["repair_applied"] == 0
    bad_top = tmp_path / "list.json"
    bad_top.write_text("[1, 2, 3]", encoding="utf-8")
    assert gc.summarize_run_result(bad_top) is None


def test_gui_build_preview_rejects_escaping_paths_and_missing_task(tmp_path):
    repo = tmp_path / "repo"
    (repo / "whack26").mkdir(parents=True)
    (repo / "whack26" / "a.py").write_text("SECRET_SAFE = 1\n", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_OUTSIDE_WORKSPACE\n", encoding="utf-8")
    dir_file = repo / "whack26" / "adir"
    dir_file.mkdir()

    task_dir = tmp_path / "task"
    (task_dir / "visible" / "sub").mkdir(parents=True)
    (task_dir / "visible" / "sub" / "test_nested.py").write_text(
        "def test_nested():\n    assert True\n", encoding="utf-8")
    (task_dir / "task.json").write_text(json.dumps({
        "spec": ["Spec line."],
        "required_files": ["whack26/a.py", "../secret.txt",
                           str(secret), "whack26/adir"],
        "phases": [{"id": 1, "goal": "g", "files": ["whack26/a.py"]}],
    }), encoding="utf-8")
    cfg = gc.default_config()
    cfg.update({
        "task": "demo", "protocol": "design",
        "extra_context": ["../secret.txt", str(secret), "whack26/a.py"],
    })
    info = gc.build_input_preview(cfg, view="design", repo=repo, task_dir=task_dir)
    assert "TOP_SECRET_OUTSIDE_WORKSPACE" not in info["text"]
    assert "whack26/a.py" in [f["path"] for f in info["files"]]
    assert any("secret.txt" in r for r in info["rejected"])
    assert info["required_files"] == ["whack26/a.py", "whack26/adir"]
    assert info["unreadable"] == ["whack26/adir"]
    assert any("Rejected unsafe paths" in w for w in info["warnings"])
    mapped = gc._mapped_visible_sources(task_dir)
    assert [rel for rel, _ in mapped] == ["tests/test_ls_visible_sub_test_nested.py"]
    assert any(f["path"] == "tests/test_ls_visible_sub_test_nested.py"
               for f in info["files"])

    # Missing / invalid task.json must not crash.
    missing_dir = tmp_path / "missing_task"
    missing_dir.mkdir()
    info2 = gc.build_input_preview(cfg, view="executor", repo=repo,
                                   task_dir=missing_dir)
    assert any("task.json" in w for w in info2["warnings"])
    assert info2["spec_lines"] == 0 and info2["required_files"] == []
    (missing_dir / "task.json").write_text("{not json", encoding="utf-8")
    info3 = gc.build_input_preview(cfg, view="files", repo=repo,
                                   task_dir=missing_dir)
    assert any("task.json" in w for w in info3["warnings"])


# ---------------------------------------------------------------------------
# design.py
# ---------------------------------------------------------------------------

def _mini_workspace(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "whack26" / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "whack26" / "pkg" / "mod.py").write_text(
        "class Box:\n    def run(self):\n        return 1\n\n"
        "def helper(x):\n    return x\n", encoding="utf-8")
    (ws / "tests" / "test_ls_visible_demo.py").write_text(
        "def test_one():\n    assert True\n\n"
        "class TestGroup:\n    def test_method(self):\n        assert True\n\n"
        "    async def test_async_method(self):\n        assert True\n",
        encoding="utf-8")
    task = {
        "spec": ["The cache must honour TTL on read and expire stale rows.",
                 "Invalidate removes only rows matching the stored source."],
        "required_files": ["whack26/pkg/mod.py"],
        "visible_test_paths": ["tests/test_ls_visible_demo.py"],
    }
    return ws, task


def _good_mini() -> dict:
    return {
        "requirements": [
            {"id": "R1", "text": "ttl", "source": "spec:0", "oracle": "relation"},
            {"id": "R2", "text": "inv", "source": "spec:1", "oracle": "contract"},
        ],
        "tests": [
            {"id": "W1", "kind": "white", "requirement": "R1",
             "target": "whack26.pkg.mod:helper", "oracle": "naive",
             "assertion": "helper returns x", "covers": []},
            {"id": "B1", "kind": "black", "requirement": "R2",
             "target": "whack26.pkg.mod:Box.run", "oracle": "relation",
             "assertion": "run works", "covers": ["test_one", "TestGroup.test_method",
                                                   "TestGroup.test_async_method"]},
        ],
        "phases": [
            {"id": 1, "goal": "g1", "files": ["whack26/pkg/mod.py"],
             "clauses": ["R1"], "tests": ["W1"], "depends_on": []},
            {"id": 2, "goal": "g2", "files": ["whack26/pkg/mod.py"],
             "clauses": ["R2"], "tests": ["B1"], "depends_on": [1]},
            {"id": 3, "goal": "g3", "files": ["whack26/pkg/mod.py"],
             "clauses": ["R2"], "tests": ["B1"], "depends_on": [1]},
        ],
        "invariants": ["helper(x) returns x", "Box.run returns 1"],
        "api_contract": {
            "exports": [
                {"module": "whack26.pkg.mod", "symbol": "helper",
                 "kind": "function", "signature": "helper(x)",
                 "parameters": {"x": "value returned unchanged"},
                 "returns": "x", "raises": [],
                 "behavior": ["returns its argument unchanged"],
                 "contract_refs": ["R1"],
                 "testability": "pure in-memory call"},
                {"module": "whack26.pkg.mod", "symbol": "Box.run",
                 "kind": "method", "signature": "run(self)",
                 "parameters": {}, "returns": "1", "raises": [],
                 "behavior": ["returns 1"],
                 "contract_refs": ["R2"],
                 "testability": "pure in-memory object"},
            ],
            "testability": ["pure in-memory objects; no I/O"],
        },
    }


def test_design_visible_test_names_class_methods_and_directory_or_unreadable(tmp_path):
    ws, task = _mini_workspace(tmp_path)
    task = dict(task)
    (ws / "tests" / "test_ls_visible_dir.py").mkdir()
    task["visible_test_paths"] = list(task["visible_test_paths"]) + [
        "tests/test_ls_visible_dir.py", "tests/test_ls_visible_missing.py"]
    assert design.visible_test_names(ws, task) == {
        "tests/test_ls_visible_demo.py": [
            "test_one", "TestGroup.test_method", "TestGroup.test_async_method"],
    }
    assert "class TestGroup" in design._visible_source(ws, task)


def test_design_source_spec_bounds_and_unicode_digits():
    visible = {"test_one"}
    assert design._source_problem("spec:0", 2, visible) == ""
    assert design._source_problem("spec:1", 2, visible) == ""
    # Prompts show spec lines 1-based, so spec:2 (the last of 2 lines) is valid.
    assert design._source_problem("spec:2", 2, visible) == ""
    assert design._source_problem("spec:3", 2, visible) != ""
    assert design._source_problem("spec:²", 2, visible) != ""
    assert design._source_problem("spec:١", 2, visible) != ""
    assert design._source_problem("spec:-1", 2, visible) != ""
    assert design._source_problem("spec:0", 0, visible) != ""


def test_filter_questions_answered_punctuation_and_existing_id_collision():
    spec = "The cache must honour TTL on read and expire stale rows."
    clar = [{"id": "Q1", "question": "Which TTL boundary should apply?", "answer": "300"}]
    raw = [
        {"text": "  which -- TTL boundary should apply  "},  # answered modulo punctuation/case
        {"text": "A genuinely new ambiguity about scope?", "quote": "honour TTL"},
    ]
    kept, dropped = design.filter_questions(raw, spec, "", clar)
    assert len(kept) == 1
    assert kept[0]["text"].startswith("A genuinely new")
    assert kept[0]["id"] == "Q2"  # does not collide with existing clarification Q1
    assert dropped[0]["reason"] == "already answered"


def test_merge_clarifications_preserves_question_and_avoids_id_collisions():
    existing = [{"id": "Q1", "question": "Which TTL?", "answer": "60"},
                {"id": "Q2", "question": "Which schema?", "answer": "a"}]
    merged = design.merge_clarifications(existing, {"Q1": "300", "Q2": "b"})
    by_id = {c["id"]: c for c in merged}
    assert by_id["Q1"] == {"id": "Q1", "question": "Which TTL?", "answer": "300"}
    assert by_id["Q2"] == {"id": "Q2", "question": "Which schema?", "answer": "b"}
    # Missing ids never overwrite an existing clarification entry.
    merged2 = design.merge_clarifications(
        [{"id": "Q2", "question": "Which schema?", "answer": "a"}],
        [{"answer": "new answer"}])
    assert len(merged2) == 2
    assert len({c["id"] for c in merged2}) == 2
    assert any(c["question"] == "Which schema?" and c["answer"] == "a" for c in merged2)


def test_design_check_rejects_unsafe_phase_files_invariants_duplicate_bool_ids(tmp_path):
    ws, task = _mini_workspace(tmp_path)
    assert design.design_check(_good_mini(), task, ws) == [{"id": "design_checks", "ok": True}]
    outside = tmp_path / "outside.py"
    outside.write_text("X = 1\n", encoding="utf-8")

    d = _good_mini()
    d["phases"][0]["files"] = ["../outside.py"]
    fails = [f for f in design.design_check(d, task, ws) if not f.get("ok", True)]
    assert any(f["id"] == "phases_files" and "outside" in f["evidence"] for f in fails)

    d = _good_mini()
    d["phases"][0]["files"] = ["conftest.py"]
    fails = [f for f in design.design_check(d, task, ws) if not f.get("ok", True)]
    assert any(f["id"] == "phases_files" and "locked" in f["evidence"] for f in fails)

    d = _good_mini()
    d["phases"][0]["files"] = ["tests/test_ls_hidden_secret.py"]
    fails = [f for f in design.design_check(d, task, ws) if not f.get("ok", True)]
    assert any(f["id"] == "phases_files" for f in fails)

    d = _good_mini()
    d["invariants"] = ["ok", 123]
    fails = [f for f in design.design_check(d, task, ws) if not f.get("ok", True)]
    assert any(f["id"] == "plan_invariants" for f in fails)

    d = _good_mini()
    d["phases"][0]["id"] = True
    d["phases"][1]["id"] = 1
    fails = [f for f in design.design_check(d, task, ws) if not f.get("ok", True)]
    assert any(f["id"] == "phases_schema" and "duplicate phase ids" in f["evidence"]
               for f in fails)

    targets, req_mods = design.collect_symbols(ws, task)
    for bad in ("whack26.pkg.mod:Bad Symbol", "whack26.pkg.mod:Box..run",
                "whack26.pkg.mod:Box.", "whack26.pkg.mod:Box/run"):
        assert "invalid" in design._target_problem(bad, targets, req_mods)
    assert design._target_problem("whack26.pkg.mod:Anything", targets, req_mods) == ""


def test_wait_for_live_answers_rejects_stale_ids_and_nonfinite_timeout(tmp_path, monkeypatch):
    qs = [{"id": "Q1", "text": "Which TTL should apply?", "options": ["60", "300"]}]
    ans = tmp_path / "live.json"
    ans.write_text(json.dumps({"clarifications": [
        {"id": "Q1", "question": "An old stale question?", "answer": "stale"}]}),
        encoding="utf-8")
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_FILE", str(ans))
    for bad_timeout in ("nan", "inf", "-inf"):
        monkeypatch.setenv("HARNESS_ALIGN_WAIT_SEC", bad_timeout)
        assert design._wait_for_live_answers(qs, []) is None
    # Stale answer for the same id but a different question must not be accepted.
    monkeypatch.setenv("HARNESS_ALIGN_WAIT_SEC", "0.02")
    assert design._wait_for_live_answers(qs, []) is None
    # Matching question (punctuation/case-insensitive) is accepted.
    ans.write_text(json.dumps({"clarifications": [
        {"id": "Q1", "question": "which ttl should apply", "answer": "300"}]}),
        encoding="utf-8")
    merged = design._wait_for_live_answers(qs, [])
    assert merged and merged[0]["id"] == "Q1" and merged[0]["answer"] == "300"


def test_design_alignment_questions_verdict_with_issue_and_empty_questions_repairs(tmp_path):
    ws, task = _mini_workspace(tmp_path)
    good = _good_mini()
    state = {"align": 0, "repair": 0}

    def fake(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": good["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({"api_contract": good["api_contract"],
                                            "invariants": good["invariants"]}),
                    "timings": {}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": good["tests"]}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": good["phases"],
                                            "invariants": good["invariants"]}),
                    "timings": {}}
        if "reviewing a design" in system:
            state["align"] += 1
            if state["align"] == 1:
                return {"content": json.dumps({
                    "verdict": "questions",
                    "issues": [{"item": "R1",
                                "quote": "The cache must honour TTL on read and expire stale rows.",
                                "why": "ttl wording is under-specified"}],
                    "questions": []}), "timings": {}}
            return {"content": json.dumps({"verdict": "aligned", "issues": [],
                                           "questions": []}), "timings": {}}
        if "repairing a design" in system:
            state["repair"] += 1
            return {"content": json.dumps({"invariants": [
                "helper(x) returns x after alignment repair applied",
                "Box.run returns 1"]}), "timings": {}}
        return {"content": "{}", "timings": {}}

    res = design.run_design_stage(ws, task, fake)
    assert res["status"] == "satisfied", res
    assert state["repair"] >= 1 and state["align"] >= 2
    assert any("alignment repair applied" in x for x in res["design"]["invariants"])


def test_design_live_clarification_recursion_is_capped(tmp_path, monkeypatch):
    ws, task = _mini_workspace(tmp_path)
    good = _good_mini()
    counter = {"align": 0, "wait": 0}

    def fake(messages, n):
        system = messages[0]["content"]
        if "Extract the requirements" in system:
            return {"content": json.dumps({"requirements": good["requirements"]}), "timings": {}}
        if "co-designing the PUBLIC API CONTRACT" in system:
            return {"content": json.dumps({"api_contract": good["api_contract"],
                                            "invariants": good["invariants"]}),
                    "timings": {}}
        if "white-box and black-box" in system:
            return {"content": json.dumps({"tests": good["tests"]}), "timings": {}}
        if "planning the phases" in system:
            return {"content": json.dumps({"phases": good["phases"],
                                            "invariants": good["invariants"]}),
                    "timings": {}}
        if "reviewing a design" in system:
            counter["align"] += 1
            return {"content": json.dumps({
                "verdict": "questions", "issues": [],
                "questions": [{"text": f"Distinct ambiguity number {counter['align']}?",
                               "quote": "honour TTL"}]}), "timings": {}}
        return {"content": "{}", "timings": {}}

    def fake_wait(questions, clarifications):
        counter["wait"] += 1
        answers = [{"id": q["id"], "answer": f"answer-{counter['wait']}"} for q in questions]
        return design.merge_clarifications(clarifications, answers, questions)

    monkeypatch.setattr(design, "_wait_for_live_answers", fake_wait)
    res = design.run_design_stage(ws, task, fake)
    assert res["status"] == "needs_clarification", res
    assert counter["align"] <= 3
    assert counter["wait"] <= 2
    assert len(res.get("clarification_rounds") or []) <= 2
