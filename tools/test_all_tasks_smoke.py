"""Fast fake-model smoke runs for every longscope task bundle."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

TASK_IDS = [
    "ls1",
    "ls2",
    "ls3",
    "unseen-export",
    "unseen-tags",
    "unseen-ledger-budget-rollover",
    "unseen-ledger-tag-retag",
]


class _FakeRuntime:
    def __init__(self, npar: int = 2, port: int = 9997):
        self.port = port
        self.npar = npar
        self.planner = "self"
        self.plan_port = port
        self.pool = ta.SlotPool(list(range(npar)))
        self.parent_slot = None
        self.request_broker = None
        self.plan_proc = None
        self.exec_proc = None
        self.slot_save_dir = Path(".")

    def plan_up(self):
        return self.exec_proc

    def plan_down(self):
        return None


def _fake_post(port, prompt, n_predict, timeout=3600, draft_n=None,
               slot=None, cancel=None, **kw):
    def ok(obj):
        return {"content": json.dumps(obj), "tail": json.dumps(obj),
                "reasoning": "", "timings": {"prompt_n": 10, "predicted_n": 2}}

    if "SURVEY: what do you need to know?" in prompt:
        return ok({"unknowns": []})
    if "Split the task into 3-5 ordered phases" in prompt:
        return ok({"phases": [
            {"id": 1, "goal": "phase one", "files": ["whack26/research/base.py"],
             "depends_on": []},
            {"id": 2, "goal": "phase two", "files": ["whack26/research/base.py"],
             "depends_on": [1]},
            {"id": 3, "goal": "phase three", "files": ["whack26/research/base.py"],
             "depends_on": [2]},
        ], "invariants": ["x"]})
    if "EXECUTOR QUESTIONS:" in prompt:
        return ok({"directives": ["noop"]})
    if "THE PHASE TESTS FAILED:" in prompt:
        return ok({"edits": []})
    if "\nDIRECTIVES:\n" in prompt:
        return ok({"edits": []})
    return ok({})


def _seed_minimal_ws(tmp_path: Path, task: dict, task_dir: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "tests").mkdir(parents=True)
    for raw in task.get("required_files") or []:
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        src = lt.REPO / rel
        if rel and src.is_file():
            dst = ws / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    vis = task_dir / "visible"
    if vis.is_dir():
        for p in sorted(vis.rglob("*.py")):
            name = "test_ls_visible_" + p.relative_to(vis).as_posix().replace("/", "_")
            shutil.copy2(p, ws / "tests" / name)
    return ws


@pytest.mark.parametrize("tid", TASK_IDS)
def test_task_bundle_fake_model_smoke(tid, tmp_path, monkeypatch):
    task_dir = lt.TASKS / tid
    assert (task_dir / "task.json").is_file()
    task = lt.load_task(tid)
    assert task.get("id") == tid
    assert task.get("spec") and task.get("required_files")
    assert task.get("phases")
    for sub in ("visible", "hidden", "reference"):
        assert (task_dir / sub).is_dir(), f"{tid}: missing {sub}/"
    ws = _seed_minimal_ws(tmp_path, task, task_dir)
    # Path grammar must cover every declared/required path for every task.
    bundle = ta.build_path_grammar_bundle(ws, task, task["phases"][0])
    assert bundle and "full" in bundle and "tail" in bundle
    for raw in (task.get("required_files") or [])[:3]:
        rel = str(raw or "").replace("\\", "/").lstrip("/")
        if rel:
            assert f'\\"{rel}\\"' in bundle["full"]

    monkeypatch.setenv("HARNESS_PLANNER_THINKING", "0")
    monkeypatch.setenv("HARNESS_MUTATION", "0")
    monkeypatch.setenv("HARNESS_SKELETON", "0")
    monkeypatch.setenv("HARNESS_SELF_REVIEW", "0")
    monkeypatch.setenv("HARNESS_ACT_CONTINUE", "0")
    monkeypatch.setenv("HARNESS_REPAIR_PREFETCH", "0")
    monkeypatch.setenv("HARNESS_PARALLEL_REPAIR", "0")
    monkeypatch.setenv("HARNESS_FAIL_FAST_PHASE", "0")
    monkeypatch.setattr(ta, "_post", _fake_post)
    ta._events.configure(tmp_path / "events.jsonl", tmp_path / "questions.json")
    ta._agent_log.configure(tmp_path / "agent_log")
    rt = _FakeRuntime(npar=2)
    try:
        out = ta.run(ws, task, tmp_path / "run", max_phases=1,
                     gate=None, runtime=rt)
    finally:
        ta._agent_log.reset()
        ta._events.configure(None, None)
    assert out.get("phases"), out
    assert out["phases"][0]["phase"] == 1
    assert out["plan"] and out["plan"].get("phases")
