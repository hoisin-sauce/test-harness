"""Prompt-prefix contract tests for radix-cache-friendly executor prompts."""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402


def test_executor_system_prompt_is_unified():
    assert ta.EXECUTOR_REPAIR_SYS == ta.EXECUTOR_SYS
    assert ta.REPAIR_MODE_TEXT in ta.EXECUTOR_SYS or "revert" in ta.EXECUTOR_SYS
    assert "REPAIR MODE:" in ta.REPAIR_MODE_TEXT
    job = ta.PrefetchJob(999, 0, None, "P")
    assert job.system == ta.EXECUTOR_SYS


def test_repair_prompt_prefix_order_and_repair_mode():
    prefix = ta.repair_prompt_prefix(
        "BASE", "DIRS", "CONTRACT", "LIVE", "normal", api_hints="API")
    order = [
        "BASE",
        "DIRECTIVES:\nDIRS",
        "CONTRACT",
        "LIVE",
        "API",
        "REPAIR STRATEGY:",
        "THE PHASE TESTS FAILED:",
        ta.REPAIR_MODE_TEXT,
    ]
    positions = [prefix.index(x) for x in order]
    assert positions == sorted(positions)
    assert prefix.endswith(ta.REPAIR_MODE_TEXT)


def test_act_and_repair_share_system_and_base_prefix(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    task = {"required_files": ["pkg/a.py"]}
    ph = {"id": 1, "goal": "edit", "files": ["pkg/a.py"]}
    common = ta.build_common_context(ws, task, "Set x", {"phases": [ph]})
    base = common + f"PHASE {ph['id']}: {ph['goal']}\n"
    dirs = "- set x"
    contract = ta.phase_contract_text(ws, task, ph)
    live = ta.live_files_for_phase(ws, ph, task)
    api = ta.existing_api_hints(ws, ph, task)
    act_msg = (base + f"\nDIRECTIVES:\n{dirs}\n\n{contract}"
               + (("\n\n" + api) if api else "")
               + (("\n\n" + live) if live else "")
               + "\n\nJSON:")
    repair_msg = ta.repair_prompt_prefix(
        base, dirs, contract, live, "normal", api_hints=api) + "\nHINT"
    shared = base + f"\nDIRECTIVES:\n{dirs}\n\n{contract}"
    assert act_msg.startswith(shared)
    assert repair_msg.startswith(shared)
    assert "# repo-sha256:" not in common
    assert "# repo-sha256:" not in live
    assert "# file-sha256:" in live
    assert ta.EXECUTOR_SYS == ta.EXECUTOR_REPAIR_SYS


def test_pack_and_live_blocks_stable_across_unrelated_edit(tmp_path):
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "pkg" / "b.py").write_text("y = 1\n", encoding="utf-8")
    task = {"required_files": ["pkg/a.py"]}
    ph = {"id": 1, "goal": "edit", "files": ["pkg/a.py"]}
    common1 = ta.build_common_context(ws, task, "Set x", {"phases": [ph]})
    live1 = ta.live_files_for_phase(ws, ph, task)
    (ws / "pkg" / "b.py").write_text("y = 2\n", encoding="utf-8")
    common2 = ta.build_common_context(ws, task, "Set x", {"phases": [ph]})
    live2 = ta.live_files_for_phase(ws, ph, task)
    assert common1 == common2
    assert live1 == live2
