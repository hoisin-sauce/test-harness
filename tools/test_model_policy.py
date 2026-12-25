"""Tests for generic per-task model/context policy."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import model_policy as mp  # noqa: E402
import longscope_twoagent as ta  # noqa: E402


def _profiles(tmp_path: Path):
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


def _task(tid="alpha"):
    return {
        "id": tid,
        "spec": ["Change module a."],
        "required_files": ["pkg/mod.py"],
        "phases": [{"id": 1, "goal": "first"}, {"id": 2, "goal": "second"}],
    }


def _ws(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return ws


def test_estimate_task_peak_positive_and_repo_independent(tmp_path):
    ws = _ws(tmp_path)
    est = mp.estimate_task_peak(ws, _task())
    assert est["initial_prompt_tokens"] > 0
    assert est["reserve_tokens"] == mp.DEFAULT_RESERVE_BASE + mp.DEFAULT_RESERVE_PER_PHASE * 2
    assert est["estimated_peak_tokens"] > est["initial_prompt_tokens"]


def test_resolve_policy_uses_estimate_not_task_id(tmp_path, monkeypatch):
    profs = _profiles(tmp_path)
    ws = _ws(tmp_path)
    monkeypatch.setattr(mp, "estimate_task_peak",
                        lambda *a, **k: {"estimated_peak_tokens": 40000,
                                         "initial_prompt_tokens": 28000,
                                         "reserve_tokens": 12000})
    a = mp.resolve_policy(ws, _task("totally-different-id"), env={}, profiles=profs)
    b = mp.resolve_policy(ws, _task("another-task"), env={}, profiles=profs)
    assert a["profile"] == b["profile"] == "small"
    assert a["ctx"] == b["ctx"] == 65536
    assert a["model"] == profs["small"]["model"]


def test_resolve_policy_threshold_selects_large(tmp_path, monkeypatch):
    profs = _profiles(tmp_path)
    ws = _ws(tmp_path)
    monkeypatch.setattr(mp, "estimate_task_peak",
                        lambda *a, **k: {"estimated_peak_tokens": 50000,
                                         "initial_prompt_tokens": 36000,
                                         "reserve_tokens": 14000})
    info = mp.resolve_policy(ws, _task(), env={}, profiles=profs)
    assert info["profile"] == "large"
    assert info["ctx"] == 131072
    assert info["model"] == profs["large"]["model"]


def test_resolve_policy_respects_explicit_model_and_ctx(tmp_path, monkeypatch):
    profs = _profiles(tmp_path)
    ws = _ws(tmp_path)
    monkeypatch.setattr(mp, "estimate_task_peak",
                        lambda *a, **k: {"estimated_peak_tokens": 1000,
                                         "initial_prompt_tokens": 500,
                                         "reserve_tokens": 500})
    custom = tmp_path / "custom-IQ2_S.gguf"
    custom.write_bytes(b"x")
    env = {"HARNESS_MODEL": str(custom), "HARNESS_CTX": "131072"}
    info = mp.resolve_policy(ws, _task(), env=env, profiles=profs)
    assert info["model"] == str(custom)
    assert info["ctx"] == 131072
    assert info["profile"] == "small"


def test_apply_policy_writes_env(tmp_path, monkeypatch):
    profs = _profiles(tmp_path)
    ws = _ws(tmp_path)
    monkeypatch.setattr(mp, "estimate_task_peak",
                        lambda *a, **k: {"estimated_peak_tokens": 1000,
                                         "initial_prompt_tokens": 500,
                                         "reserve_tokens": 500})
    env = {}
    info = mp.apply_policy(ws, _task(), env=env, profiles=profs)
    assert env["HARNESS_MODEL"] == info["model"]
    assert env["HARNESS_PLE"] == info["ple"]
    assert env["HARNESS_CTX"] == str(info["ctx"])


def test_exec_model_paths_reads_env_at_start_time(monkeypatch, tmp_path):
    m = tmp_path / "m.gguf"
    p = tmp_path / "p.gguf"
    monkeypatch.setenv("HARNESS_MODEL", str(m))
    monkeypatch.setenv("HARNESS_PLE", str(p))
    assert ta.exec_model_paths() == (m, p)
