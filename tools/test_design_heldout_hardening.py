"""Held-out benchmark secondary hardening regressions: targets, selection,
fixture consistency, runner config, structural supervisor metadata."""
from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
BUILDCHAIN = TOOLS.parent / "buildchain"
for p in (str(TOOLS), str(BUILDCHAIN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import design  # noqa: E402
import design_heldout_bench as dh  # noqa: E402
import design_heldout_cases as hc  # noqa: E402
import design_heldout_live_run as lr  # noqa: E402
from harness.design import stage as stage_mod  # noqa: E402


def _case(cid: str) -> dict:
    return next(c for c in dh.discover_cases() if c["id"] == cid)


def test_missing_target_recovery_is_recorded_and_fails_planner_grading(
        tmp_path):
    case = _case("H2_discount_cents")
    base = dh.make_fake_planner(case)

    def planner_without_target(ws, task, clarifications=None):
        res = base(ws, task, clarifications)
        if isinstance(res.get("design"), dict):
            for inv in res["design"].get("invariants") or []:
                if isinstance(inv, dict):
                    inv["target"] = ""
        return res

    report = dh.run_case(
        case, planner_fn=planner_without_target,
        test_chat_fn=dh.gold_test_chat(case),
        run_root=tmp_path / "missing_target")
    assert report["pass"] is False
    assert report["strict_pass"] is False
    assert report["target_recovery"]["count"] == 1
    assert report["target_recovery"]["ok"] is False
    assert report["target_recovery"]["items"][0]["source"] == \
        "planner_contract_export"
    assert report["invariants"]["targets_ok"] is False
    assert report["invariants"]["target_problems"]
    assert case["target"] not in (report.get("planner_reason") or "")


def test_malformed_target_is_not_silently_repaired_by_case_target(tmp_path):
    case = _case("H2_discount_cents")
    base = dh.make_fake_planner(case)

    def planner_bad_target(ws, task, clarifications=None):
        res = base(ws, task, clarifications)
        if isinstance(res.get("design"), dict):
            for inv in res["design"].get("invariants") or []:
                if isinstance(inv, dict):
                    inv["target"] = "not-a-valid-target"
        return res

    report = dh.run_case(
        case, planner_fn=planner_bad_target,
        test_chat_fn=dh.gold_test_chat(case),
        run_root=tmp_path / "bad_target")
    assert report["pass"] is False
    assert report["target_recovery"]["count"] == 0
    assert report["invariants"]["targets_ok"] is False
    assert any(p["invariant"] == "H2-I1"
               for p in report["invariants"]["target_problems"])
    # The held-out case target must never be injected as fallback.
    assert report["planner_result_file"]


def test_select_cases_requires_exact_glob_or_unambiguous_prefix():
    cases = dh.discover_cases()
    assert [c["id"] for c in dh._select_cases(cases, "H2_discount_cents")] == [
        "H2_discount_cents"]
    assert [c["id"] for c in dh._select_cases(cases, "H8")] == [
        "H8_run_length_encode"]
    assert [c["id"] for c in dh._select_cases(cases, "H6*")] == [
        "H6_interval_merge"]
    assert [c["id"] for c in dh._select_cases(
        cases, "H1_recent_window,H6_interval_merge")] == [
            "H1_recent_window", "H6_interval_merge"]
    with pytest.raises(ValueError, match="ambiguous"):
        dh._select_cases(cases, "H")
    with pytest.raises(ValueError, match="no held-out case"):
        dh._select_cases(cases, "ZZ")
    with pytest.raises(ValueError, match="matched no held-out"):
        dh._select_cases(cases, "H99*")


def _top_level_names(src: str) -> tuple[set[str], set[str]]:
    tree = ast.parse(src)
    pub: set[str] = set()
    priv: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            (priv if node.name.startswith("_") else pub).add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    (priv if target.id.startswith("_") else pub).add(target.id)
    return pub, priv


def test_gold_source_public_surface_matches_contract_exports():
    for case in dh.discover_cases():
        module_publics: dict[str, set[str]] = {}
        helpers: set[str] = set()
        for rel, src in case["gold_files"].items():
            if rel.endswith("__init__.py"):
                continue
            mod = rel[:-3].replace("/", ".")
            pub, priv = _top_level_names(src)
            module_publics[mod] = pub
            helpers.update(priv)
        declared_top: set[str] = set()
        declared_methods: set[tuple[str, str]] = set()
        for exp in case["gold_contract"]["exports"]:
            kind = str(exp.get("kind") or "")
            sym = str(exp.get("symbol") or "")
            mod = str(exp.get("module") or "")
            if kind == "protocol" or mod not in module_publics:
                continue
            if "." in sym:
                cls, meth = sym.split(".", 1)
                declared_methods.add((cls, meth))
            else:
                declared_top.add(sym)
        assert set().union(*module_publics.values()) == declared_top, case["id"]
        # No undeclared public helper class like a leaked test fake.
        assert "FakeResp" not in set().union(*module_publics.values())
        # Declared method exports correspond to real public methods on classes.
        for cls_name, meth in declared_methods:
            found = False
            for rel, src in case["gold_files"].items():
                tree = ast.parse(src)
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == cls_name:
                        found = any(isinstance(m, ast.FunctionDef)
                                    and m.name == meth for m in node.body)
            assert found, (case["id"], cls_name, meth)


def test_gold_test_imports_stay_within_declared_surface_or_private_helpers():
    for case in dh.discover_cases():
        src_by_mod_src = {}
        module_publics: dict[str, set[str]] = {}
        helpers: set[str] = set()
        for rel, src in case["gold_files"].items():
            if rel.endswith("__init__.py"):
                continue
            mod = rel[:-3].replace("/", ".")
            pub, priv = _top_level_names(src)
            module_publics[mod] = pub
            helpers.update(priv)
            src_by_mod_src[mod] = src
        for test in case.get("gold_tests") or []:
            tree = ast.parse(test["code"])
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in module_publics:
                    for alias in node.names:
                        name = alias.name
                        if name.startswith("_"):
                            assert name in helpers, (case["id"], name)
                        else:
                            assert name in module_publics[node.module], (
                                case["id"], node.module, name)


def test_live_runner_env_config_is_portable_and_env_overridable(monkeypatch):
    parser = lr.build_parser()
    args = parser.parse_args(["--profile", "custom", "--exe", "/tmp/server",
                              "--ctx", "8192", "--np", "3"])
    monkeypatch.delenv("HARNESS_PROFILE", raising=False)
    monkeypatch.delenv("HARNESS_CTX", raising=False)
    monkeypatch.delenv("HARNESS_NP", raising=False)
    monkeypatch.delenv("HARNESS_KV_UNIFIED", raising=False)
    env = lr.build_harness_env(args)
    assert env["HARNESS_PROFILE"] == "custom"
    assert env["HARNESS_EXE"] == "/tmp/server"
    assert env["HARNESS_CTX"] == "8192"
    assert env["HARNESS_NP"] == "3"
    assert env["HARNESS_KV_UNIFIED"] == "1"
    assert env["DESIGN_HELDOUT_INVARIANT_FEATURES"] == "all"
    assert env["DESIGN_HELDOUT_INVARIANT_RECOVERY"] == "none"
    assert env["INVARIANT_THINKING"] == "0"
    assert env["INVARIANT_RESUME"] == "1"
    assert env["INVARIANT_REASONING_BUDGET"] == "1600"
    assert env["DESIGN_HELDOUT_TEST_AUDIT"] == "selective"
    monkeypatch.setenv("INVARIANT_THINKING", "1")
    assert lr.build_harness_env(args)["INVARIANT_THINKING"] == "1"
    monkeypatch.delenv("INVARIANT_THINKING", raising=False)
    feature_args = parser.parse_args(["--features", "fix1,fix3"])
    assert lr.build_harness_env(feature_args)[
        "DESIGN_HELDOUT_INVARIANT_FEATURES"] == "fix1,fix3"
    recovery_args = parser.parse_args(["--invariant-recovery", "static"])
    assert lr.build_harness_env(recovery_args)[
        "DESIGN_HELDOUT_INVARIANT_RECOVERY"] == "static"
    rounds_args = parser.parse_args(["--static-recovery-rounds", "3"])
    assert lr.build_harness_env(rounds_args)[
        "DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS"] == "3"
    diag_args = parser.parse_args(["--evaluate-exhausted-recovery"])
    assert lr.build_harness_env(diag_args)[
        "DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY"] == "1"
    override = parser.parse_args(["--profile", "custom",
                                  "--kv-unified", "0"])
    assert lr.build_harness_env(override)["HARNESS_KV_UNIFIED"] == "0"

    monkeypatch.setenv("HARNESS_EXE", "/env/server")
    monkeypatch.setenv("HARNESS_PROFILE", "throughput")
    defaults = lr.build_parser().parse_args([])
    env2 = lr.build_harness_env(defaults)
    assert env2["HARNESS_EXE"] == "/env/server"
    assert env2["HARNESS_PROFILE"] == "throughput"
    assert env2["HARNESS_CTX"] == "131072"
    assert env2["HARNESS_KV_UNIFIED"] == "1"

    bad = parser.parse_args(["--profile", "unknown-profile"])
    with pytest.raises(ValueError):
        lr.build_harness_env(bad)
    assert parser.parse_args(["--no-fail-fast"]).no_fail_fast is True
    assert parser.parse_args([]).no_fail_fast is False
    assert parser.parse_args([]).evaluation_mode == "blind"
    assert parser.parse_args(["--evaluation-mode",
                              "test_aware"]).evaluation_mode == "test_aware"


def test_live_runner_parallel_defaults_to_seven_streams(monkeypatch):
    monkeypatch.delenv("DESIGN_HELDOUT_PARALLEL", raising=False)
    assert lr.build_parser().parse_args([]).parallel == 7
    monkeypatch.setenv("DESIGN_HELDOUT_PARALLEL", "2")
    assert lr.build_parser().parse_args([]).parallel == 2
    assert lr.build_parser().parse_args(["--parallel", "3"]).parallel == 3


def test_stage_metadata_is_explicit_for_chat_calls():
    seen: list[dict] = []

    def chat(messages, n):
        seen.append(stage_mod.current_stage_metadata())
        return {"content": '{"ok": true}', "timings": {}}

    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "user"}]
    stage_mod._stage_ask(chat, msgs, 10, lambda o: isinstance(o, dict),
                         retries=0, stage="alignment review",
                         role="supervisor", extra={"subagent": "review"})
    assert seen[-1]["stage"] == "alignment review"
    assert seen[-1]["role"] == "supervisor"
    assert seen[-1]["extra"] == {"subagent": "review"}
    assert stage_mod.current_stage_metadata() == {}


def test_live_planner_dispatches_supervisor_by_stage_metadata_not_prompt(
        tmp_path, monkeypatch):
    captured = {}

    def fake_run_design_stage(ws, task, chat, **kwargs):
        captured["chat"] = chat
        return {"status": "satisfied", "design": {}, "stages": {}}

    monkeypatch.setattr(design, "run_design_stage", fake_run_design_stage)
    planner = dh.make_live_planner(9999, model="test-model")
    planner(tmp_path / "ws", {"id": "t", "spec": []})
    chat = captured["chat"]
    calls = []

    def fake_live(port, mm, nnn, model=None, *, enable_thinking=None):
        calls.append({"model": model, "enable_thinking": enable_thinking,
                      "messages": mm})
        return {"content": '{"aligned": true, "issues": [], "questions": []}',
                "timings": {}}

    monkeypatch.setattr(dh, "_live_model_chat", fake_live)
    monkeypatch.setenv("HARNESS_DESIGN_ENABLE_THINKING", "1")
    msgs = [{"role": "system", "content": "plain review wording"},
            {"role": "user", "content": "task"}]
    stage_mod._stage_ask(chat, msgs, 10, lambda o: isinstance(o, dict),
                         retries=0, stage="alignment / design supervisor",
                         role="supervisor")
    assert calls[-1]["model"] == "test-model"
    assert calls[-1]["enable_thinking"] is False
    # Designer stage leaves thinking at the configured/default level.
    stage_mod._stage_ask(chat, msgs, 10, lambda o: isinstance(o, dict),
                         retries=0, stage="D1 requirements", role="planner")
    assert calls[-1]["enable_thinking"] is None
    assert __import__("os").environ["HARNESS_DESIGN_ENABLE_THINKING"] == "1"
