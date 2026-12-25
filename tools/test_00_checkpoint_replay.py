"""First-line regression test: restore the logged unused-tags checkpoint.

Replays the restorable checkpoint recorded in
buildchain/model_policy_test/unseen-tags.journal.jsonl (via its baseline
snapshot), runs the real final gates on the reconstructed workspace, and
verifies the post-repair gate state produces the corrected outcome.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import outcome  # noqa: E402
import replay_journal as rj  # noqa: E402
import replay_workspace as rw  # noqa: E402

LOG_DIR = lt.ROOT / "buildchain" / "model_policy_test"
JOURNAL = LOG_DIR / "unseen-tags.journal.jsonl"
RESULT = LOG_DIR / "unseen-tags.json"


def test_unseen_tags_checkpoint_replay_first(tmp_path):
    if not JOURNAL.exists() or not RESULT.exists():
        pytest.skip("unseen-tags logged checkpoint not present")
    ws = tmp_path / "ws"
    rep = rj.replay(JOURNAL, out_dir=ws)
    assert rep["ok"], rep
    assert rep["baseline_ok"] is True
    assert rep["final_manifest_ok"] is True
    assert rep["actions_replayed"] == rep["actions_total"]

    logged = json.loads(RESULT.read_text(encoding="utf-8"))
    # The logged run captured the pre-repair failures and the post-repair green gates.
    assert logged["gates"]["visible"]["exit"] == 1
    assert logged["gates"]["hidden"]["exit"] == 1
    assert logged["gates_after_repair"]["visible"]["exit"] == 0
    assert logged["gates_after_repair"]["hidden"]["exit"] == 0
    assert logged["outcome"] == "failed"

    saved = (lt.REPO, lt.PY, set(lt.VISIBLE_TESTS), set(lt.HIDDEN_TESTS))
    try:
        task, _task_dir = rw._setup_task("unseen-tags")
        gates = lt.run_gates(ws, task, "replay")
        assert gates["visible"]["exit"] == 0, gates["visible"].get("tail")
        assert gates["hidden"]["exit"] == 0, gates["hidden"].get("tail")
        assert gates.get("complete") is True
    finally:
        lt.REPO, lt.PY = saved[0], saved[1]
        lt.VISIBLE_TESTS.clear()
        lt.VISIBLE_TESTS.update(saved[2])
        lt.HIDDEN_TESTS.clear()
        lt.HIDDEN_TESTS.update(saved[3])

    # With the fixed harness, the post-repair green gates are authoritative.
    fixed = dict(logged)
    fixed["gates"] = gates
    oc = outcome.compute_outcome(fixed)
    assert oc["outcome"] == "success_unverified", oc
    assert oc["checks"]["gates_ok"] is True
    assert oc["checks"]["visible_exit"] == 0
    assert oc["checks"]["hidden_exit"] == 0
