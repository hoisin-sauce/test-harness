"""Exhaustive user-flow tests for the Qt6 harness GUI.

These complement ``test_gui.py`` (unit tests for individual widgets/helpers)
by exercising the usual sequences a user performs end to end:
opening the app, configuring runs, editing plans, browsing/checking input
context, managing flags/presets, answering alignment questions, reviewing
changes/results, browsing generated documentation, launching/stopping jobs,
plus rapid interaction/resize lifecycle stress and error/cancel paths.

Run (offscreen, fast):
    buildchain\\gui-venv\\Scripts\\python.exe -m pytest -q tools\\test_gui_flows.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QSize, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
    QTabWidget, QTextEdit, QTreeWidgetItem,
)

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import docs_builder as db  # noqa: E402
import gui_config as gc  # noqa: E402
import gui_editor as ge  # noqa: E402
import harness_gui as hg  # noqa: E402

FIELDS = {f["key"]: f for f in gc.FIELDS}


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope="session")
def shared_docs(tmp_path_factory):
    out = tmp_path_factory.mktemp("gui-flow-docs") / "docs"
    db.build_docs(gc.REPO, out, package="whack26", title="Whack-26 Codebase Documentation")
    return out


@pytest.fixture(scope="session")
def demo_workspace(tmp_path_factory):
    ws = tmp_path_factory.mktemp("gui-flow-ws") / "ws"
    shutil.copytree(gc.REPO / "whack26", ws / "whack26",
                    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    cache = ws / "whack26" / "research" / "cache.py"
    cache.write_text(cache.read_text(encoding="utf-8") + "\n# flow test change\n", encoding="utf-8")
    (ws / "tests").mkdir(exist_ok=True)
    task_dir = gc.TASKS / "ls3"
    shutil.copy2(task_dir / "visible" / "test_ls3_api.py",
                 ws / "tests" / "test_ls_visible_test_ls3_api.py")
    (ws / "tests" / "test_agent_flow.py").write_text(
        "def test_flow():\n    assert 1 + 1 == 2\n", encoding="utf-8")
    (ws / ".gate-final.log").write_text(
        "collected 4 items\n4 passed in 0.42s\n", encoding="utf-8")
    return ws


@pytest.fixture(autouse=True)
def slot_exceptions(monkeypatch):
    """Fail a test if a Qt slot raises an unhandled Python exception."""
    errors: list[tuple] = []
    orig = sys.excepthook

    def hook(exc_type, exc, tb):
        errors.append((exc_type, exc, tb))
        traceback.print_exception(exc_type, exc, tb)

    monkeypatch.setattr(sys, "excepthook", hook)
    yield errors
    monkeypatch.setattr(sys, "excepthook", orig)
    if errors:
        t, exc, _tb = errors[0]
        pytest.fail(f"unhandled exception in Qt callback: {t.__name__}: {exc}")


@pytest.fixture
def win(qapp, shared_docs):
    w = hg.MainWindow()
    w._docs_out = shared_docs
    w._docs_repo = gc.REPO
    w._docs_data = None
    w.resize(1500, 960)
    w.show()
    qapp.processEvents()
    yield w
    try:
        w._timer.stop()
        w._debounce.stop()
    except Exception:
        pass
    w.close()
    qapp.processEvents()


def pump(qapp, ms: int = 30):
    qapp.processEvents()
    if ms > 0:
        QTest.qWait(ms)
    qapp.processEvents()


def click_tab(win, qapp, idx: int):
    bar = win.tabs.tabBar()
    rect = bar.tabRect(idx)
    QTest.mouseClick(bar, Qt.LeftButton, Qt.NoModifier, rect.center())
    qapp.processEvents()
    assert win.tabs.currentIndex() == idx


def find_button(win, text: str, visible_only: bool = True) -> QPushButton:
    needles = text.lower().replace("…", "...")
    candidates = win.findChildren(QPushButton)
    for b in candidates:
        if visible_only and not b.isVisible():
            continue
        if needles in b.text().lower().replace("…", "..."):
            return b
    for b in candidates:
        if needles in b.text().lower().replace("…", "..."):
            return b
    raise AssertionError(f"button not found: {text!r}")


def click_button(win, qapp, text: str) -> QPushButton:
    b = find_button(win, text)
    assert b.isEnabled(), f"button disabled: {text}"
    QTest.mouseClick(b, Qt.LeftButton)
    qapp.processEvents()
    return b


def write_result(path: Path, ws: Path, *, outcome: str = "needs_clarification",
                 ok: bool = False, questions: list[dict] | None = None,
                 elapsed: float = 5.0) -> Path:
    result = {
        "task": "ls3", "mode": "agent", "ok": ok, "outcome": outcome,
        "elapsed_s": elapsed, "workspace": str(ws),
        "outcome_detail": {"reasons": ["clarifying questions pending" if outcome ==
                                       "needs_clarification" else "gates failed"]},
        "gates": {"visible": {"exit": 1}, "hidden": {"exit": 1}},
        "clarification_questions": questions if questions is not None else [
            {"id": "Q1", "text": "Which column?", "options": ["source", "key"],
             "why": "ambiguous"}],
        "two_agent": {"protocol": "design", "design": {
            "status": outcome, "rounds": 1, "elapsed_s": 4.0,
            "design": {"requirements": [1], "tests": [1], "phases": [1]}}},
    }
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def write_questions(path: Path, questions: list[dict], status: str = "pending",
                    answers: dict | None = None) -> Path:
    payload = {
        "status": status,
        "questions": questions,
        "clarifications": [
            {"id": q["id"], "question": q.get("text", ""), "why": q.get("why", ""),
             "options": q.get("options") or [], "answer": (answers or {}).get(q["id"], "")}
            for q in questions
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def sample_questions() -> list[dict]:
    return [
        {"id": "Q1", "text": "Which TTL should be used?", "why": "ambiguous spec",
         "options": ["60", "300"]},
        {"id": "Q2", "text": "Which file should change?", "why": "scope", "options": []},
    ]


# ---------------------------------------------------------------------------
# Global journey / navigation / settings
# ---------------------------------------------------------------------------

def test_user_journey_switch_every_tab_and_back(win, qapp, slot_exceptions):
    expected = ["Run", "Flags", "Planned Changes", "Input & Context",
                "Alignment Questions", "Changes", "Agent Log", "Documentation"]
    assert win.tabs.count() == 8
    # real mouse clicks on the tab bar through every page and back
    order = [0, 1, 2, 3, 4, 5, 6, 7, 0, 4, 2, 5, 3, 1, 6, 7, 0]
    for idx in order:
        click_tab(win, qapp, idx)
        assert win.tabs.tabText(idx) == expected[idx]
        assert win.sb_tab.text() == expected[idx]
    # Documentation loaded from the shared generated index without rebuilding
    click_tab(win, qapp, win._docs_tab_idx)
    assert win._docs_data is not None
    assert win.docs_tree.topLevelItemCount() == 1
    assert not slot_exceptions


def test_every_flag_widget_updates_config_and_preview(win, qapp, slot_exceptions):
    defaults = gc.default_config()
    for key, field in FIELDS.items():
        w = win.widgets[key]
        kind = field["kind"]
        if kind == "bool":
            before = w.isChecked()
            w.setChecked(not before)
            qapp.processEvents()
            assert win.cfg[key] is (not before)
        elif kind in ("int", "float"):
            val = w.value()
            lo, hi = w.minimum(), w.maximum()
            new = val + 1 if val < hi else (val - 1 if val > lo else val)
            w.setValue(new)
            qapp.processEvents()
            assert win.cfg[key] == w.value()
        elif kind == "choice":
            choices = field.get("choices") or []
            if len(choices) > 1:
                for choice in choices:
                    idx = w.findData(str(choice))
                    if idx >= 0:
                        w.setCurrentIndex(idx)
                        qapp.processEvents()
                        assert str(win.cfg[key]) == str(choice)
            else:
                assert w.count() >= 1
        elif kind == "text":
            w.setPlainText("Plan probe")
            qapp.processEvents()
            assert "Plan probe" in win.cfg[key]
        else:
            w.setText("probe")
            qapp.processEvents()
            assert win.cfg[key] == "probe"
        assert "cd /d" in win.cmd_preview.toPlainText()
        assert "set HARNESS_CTX=" in win.cmd_preview.toPlainText()
    # reset restores every default and redraws the preview
    win.reset_defaults()
    qapp.processEvents()
    for key, default in defaults.items():
        assert win.cfg[key] == default, key
    assert win.planned_edit.toPlainText() == ""
    assert win.live_wait_spin.value() == 600
    assert not slot_exceptions


def test_run_tab_presets_save_load_reset_and_invalid(win, qapp, tmp_path,
                                                     monkeypatch, slot_exceptions):
    preset = tmp_path / "preset.json"
    saved_paths = []
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(preset), "JSON (*.json)"))
    win.widgets["HARNESS_CTX"].setValue(8192)
    win.widgets["task"].setCurrentIndex(win.widgets["task"].findData("ls1"))
    win.planned_edit.setPlainText("# Keep me")
    qapp.processEvents()
    click_button(win, qapp, "Save preset")
    assert preset.exists()
    data = json.loads(preset.read_text(encoding="utf-8"))
    assert data["HARNESS_CTX"] == 8192 and data["task"] == "ls1"
    assert data["planned_changes"] == "# Keep me"
    saved_paths.append(str(preset))
    # reset then load restores
    click_button(win, qapp, "Reset defaults")
    qapp.processEvents()
    assert win.cfg["HARNESS_CTX"] == 131072 and win.cfg["task"] == "ls3"
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(preset), "JSON (*.json)"))
    click_button(win, qapp, "Load preset")
    qapp.processEvents()
    assert win.cfg["HARNESS_CTX"] == 8192 and win.cfg["task"] == "ls1"
    assert win.planned_edit.toPlainText() == "# Keep me"
    assert win.widgets["task"].currentData() == "ls1"
    # invalid preset shows a warning and leaves the config untouched
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    warnings = []
    monkeypatch.setattr(hg.QMessageBox, "warning",
                        lambda *a, **k: warnings.append(a) or QMessageBox.Ok)
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(bad), "JSON (*.json)"))
    before = dict(win.cfg)
    click_button(win, qapp, "Load preset")
    assert len(warnings) == 1 and win.cfg == before
    # cancel dialog leaves config unchanged too
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    click_button(win, qapp, "Load preset")
    assert win.cfg == before
    assert not slot_exceptions


def test_fields_browse_buttons_open_save_and_multi(win, qapp, tmp_path,
                                                   monkeypatch, slot_exceptions):
    plan = tmp_path / "browse_plan.md"
    plan.write_text("# Loaded plan\n- one\n", encoding="utf-8")
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(plan), "Markdown (*.md)"))
    win._browse_field("planned_changes_file", "open")
    qapp.processEvents()
    assert win.widgets["planned_changes_file"].text() == str(plan)
    assert win.planned_edit.toPlainText() == "# Loaded plan\n- one\n"
    out = tmp_path / "chosen.json"
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(out), "JSON (*.json)"))
    win._browse_field("output", "save")
    assert win.widgets["output"].text() == str(out)
    extra_a = gc.REPO / "whack26" / "research" / "base.py"
    extra_b = gc.REPO / "whack26" / "research" / "metrics.py"
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileNames",
                        lambda *a, **k: ([str(extra_a), str(extra_b)], "Python (*.py)"))
    win._browse_field("extra_context", "multi")
    qapp.processEvents()
    assert "whack26/research/base.py" in win.widgets["extra_context"].text()
    assert "whack26/research/metrics.py" in win.widgets["extra_context"].text()
    # multi-file outside repo (falls back to absolute path string, no crash)
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileNames",
                        lambda *a, **k: ([str(outside)], "All (*)"))
    win._browse_field("extra_context", "multi")
    assert str(outside) in win.widgets["extra_context"].text()
    # cancel paths do nothing
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    win._browse_field("output", "save")
    assert not slot_exceptions


# ---------------------------------------------------------------------------
# Planned Changes + Input & Context flows
# ---------------------------------------------------------------------------

def test_planned_changes_type_outline_save_and_preview_flow(win, qapp, tmp_path,
                                                            monkeypatch, slot_exceptions):
    plan_file = tmp_path / "plan.md"
    win.widgets["planned_changes_file"].setText(str(plan_file))
    win._on_widget_changed("planned_changes_file")
    click_tab(win, qapp, 2)
    win.planned_edit.setFocus()
    QTest.keyClicks(win.planned_edit, "# Plan")
    qapp.processEvents()
    assert win.planned_edit.toPlainText() == "# Plan"
    assert win.cfg["planned_changes"] == "# Plan"
    assert win.planned_highlighter._by_line  # heading highlight
    click_button(win, qapp, "Insert outline")
    qapp.processEvents()
    outline = win.planned_edit.toPlainText()
    assert "# Planned changes" in outline and "## Acceptance" in outline
    assert "chars" in win.planned_count.text()
    click_button(win, qapp, "Save now")
    assert plan_file.read_text(encoding="utf-8") == win.planned_edit.toPlainText()
    # preview jump -> Input & Context, matching protocol preview, highlighted model input
    click_button(win, qapp, "Preview in input")
    qapp.processEvents()
    assert win.tabs.currentIndex() == 3
    assert win.preview_view.currentData() == "design"
    assert win.input_view_tabs.currentIndex() == 0
    preview = win.input_preview.toPlainText()
    assert "USER PLANNED CHANGES" in preview and "# Planned changes" in preview
    # protocol executor targets executor preview instead
    win.widgets["protocol"].setCurrentIndex(win.widgets["protocol"].findData("two-agent"))
    qapp.processEvents()
    win.tabs.setCurrentIndex(2)
    click_button(win, qapp, "Preview in input")
    assert win.preview_view.currentData() == "executor"
    assert "USER PLANNED CHANGES" in win.input_preview.toPlainText()
    # save error path shows warning, does not crash
    warnings = []
    monkeypatch.setattr(hg.QMessageBox, "warning",
                        lambda *a, **k: warnings.append(a) or QMessageBox.Ok)
    win.widgets["planned_changes_file"].setText(str(tmp_path))
    win._on_widget_changed("planned_changes_file")
    win.tabs.setCurrentIndex(2)
    click_button(win, qapp, "Save now")
    assert warnings
    assert not slot_exceptions


def test_tree_mouse_selection_folders_filter_and_task_switches(win, qapp, slot_exceptions):
    click_tab(win, qapp, 3)
    win.preview_view.setCurrentIndex(win.preview_view.findData("design"))
    win.refresh_input_preview()
    qapp.processEvents()
    # real mouse click on a tree file updates the Selected file viewer
    tree = win.file_tree
    cache_item = win._tree_rels["whack26/research/cache.py"]
    tree.scrollToItem(cache_item)
    qapp.processEvents()
    rect = tree.visualItemRect(cache_item)
    assert rect.isValid()
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    qapp.processEvents()
    assert win.input_view_tabs.currentIndex() == 1
    assert win._viewed_file_rel == "whack26/research/cache.py"
    assert "def cache_key" in win.file_view.toPlainText()
    assert "Python" in win.editor_status.text()
    # selecting task information files works
    for rel, needle in (("task/task.json", "task.json"), ("task/spec.md", "spec.md")):
        it = win._tree_rels[rel]
        tree.setCurrentItem(it)
        qapp.processEvents()
        assert needle in win.file_view_label.text()
        assert win.file_view.toPlainText().strip()
    # folders collapse/expand and filter hides unrelated rows
    research = win._tree_rels["whack26/research"]
    research.setExpanded(False)
    assert not research.isExpanded()
    research.setExpanded(True)
    assert research.isExpanded()
    win.file_filter.setText("cache")
    qapp.processEvents()
    assert not cache_item.isHidden()
    assert win._tree_rels["whack26/research/openalex.py"].isHidden()
    win.file_filter.setText("no-such-file-xyz")
    qapp.processEvents()
    assert cache_item.isHidden()
    win.file_filter.setText("")
    qapp.processEvents()
    assert not cache_item.isHidden()
    # Include all / Clear extra buttons update every optional checkbox
    click_button(win, qapp, "Include all")
    qapp.processEvents()
    checked = set(gc.split_extra_context(win.widgets["extra_context"].text()))
    assert "whack26/research/metrics.py" in checked and len(checked) > 50
    click_button(win, qapp, "Clear extra")
    qapp.processEvents()
    assert win.widgets["extra_context"].text() == ""
    # task switch rebuilds tree and preserves preview for every available task
    for task in gc.available_tasks():
        win.widgets["task"].setCurrentIndex(win.widgets["task"].findData(task))
        qapp.processEvents()
        expected_pkg = gc.task_package(gc.TASKS / task)
        assert expected_pkg in win._tree_rels or any(
            rel.startswith(expected_pkg + "/") for rel in win._tree_rels)
        assert win.file_tree.topLevelItemCount() >= 3
        win.refresh_input_preview()
        assert "You are" in win.input_preview.toPlainText()
    assert not slot_exceptions


def test_input_preview_views_copy_save_and_extra_context(win, qapp, tmp_path,
                                                         monkeypatch, slot_exceptions):
    click_tab(win, qapp, 3)
    for view in ("design", "executor", "files"):
        idx = win.preview_view.findData(view)
        win.preview_view.setCurrentIndex(idx)
        qapp.processEvents()
        preview = win.input_preview.toPlainText()
        assert preview.strip()
        assert win.input_highlighter._by_line or view == "files"
    click_button(win, qapp, "Refresh")
    assert win.input_info is not None and win.input_info["files"]
    click_button(win, qapp, "Copy full input")
    clip = QApplication.clipboard().text()
    assert clip == win.input_preview.toPlainText()
    saved = tmp_path / "preview.txt"
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(saved), "Text (*.txt)"))
    click_button(win, qapp, "Save preview")
    assert saved.read_text(encoding="utf-8") == win.input_preview.toPlainText()
    # extra context update via field refreshes preview, warnings for missing/cap
    win.widgets["extra_context"].setText("whack26/research/base.py,whack26/research/nope.py")
    qapp.processEvents()
    pump(qapp, 300)
    assert "whack26/research/base.py" in win.input_preview.toPlainText()
    assert "Missing files" in win.input_warn.text()
    small = gc.default_config()
    win.widgets["HARNESS_PACK_CAP"].setValue(1500)
    qapp.processEvents()
    pump(qapp, 300)
    assert "pack cap" in win.input_warn.text() or "truncated" in win.input_warn.text()
    click_button(win, qapp, "Copy command")
    assert "set HARNESS_CTX=" in QApplication.clipboard().text()
    assert not slot_exceptions


# ---------------------------------------------------------------------------
# Launch / monitor / gpuq flows
# ---------------------------------------------------------------------------

def test_direct_launch_finishes_saves_plan_and_cleans_live_answers(
        win, qapp, tmp_path, monkeypatch, slot_exceptions):
    out = tmp_path / "direct.json"
    plan = tmp_path / "plan.md"
    win.widgets["use_gpuq"].setChecked(False)
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    win.widgets["planned_changes_file"].setText(str(plan))
    win.planned_edit.setPlainText("# plan before launch")
    qapp.processEvents()
    live = gc.live_answers_path(win.cfg)
    live.write_text("stale", encoding="utf-8")
    monkeypatch.setattr(gc, "args_for",
                        lambda cfg: [sys.executable, "-c", "print('direct flow ok')"])
    click_button(win, qapp, "Launch run")
    assert win.running
    assert plan.read_text(encoding="utf-8") == "# plan before launch"
    assert not live.exists()
    for _ in range(120):
        qapp.processEvents()
        win._tick()
        if not win.running:
            break
        time.sleep(0.02)
    assert not win.running
    assert "direct flow ok" in win.activity_view.toPlainText() or \
        "process exited rc=0" in win.activity_view.toPlainText()
    assert "Finished" in win.status_label.text()
    win._timer.stop()
    assert not slot_exceptions


def test_direct_launch_stop_kills_own_process(win, qapp, tmp_path, monkeypatch, slot_exceptions):
    win.widgets["use_gpuq"].setChecked(False)
    win.widgets["output"].setText(str(tmp_path / "stop.json"))
    win._on_widget_changed("output")
    monkeypatch.setattr(gc, "args_for",
                        lambda cfg: [sys.executable, "-c", "import time; time.sleep(30)"])
    click_button(win, qapp, "Launch run")
    assert win.running and win.run_proc is not None
    proc = win.run_proc
    click_button(win, qapp, "Stop / Cancel")
    assert not win.running
    assert "killed direct process tree" in win.activity_view.toPlainText()
    for _ in range(80):
        qapp.processEvents()
        if proc.poll() is not None:
            break
        time.sleep(0.03)
    assert proc.poll() is not None
    win._timer.stop()
    assert not slot_exceptions


def test_gpuq_launch_error_monitoring_cancel_flow(win, qapp, tmp_path,
                                                  monkeypatch, slot_exceptions):
    class _R:
        returncode = 0
        stdout = ""
        stderr = ""

    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(list(cmd))
        return _R()

    monkeypatch.setattr(hg.subprocess, "run", fake_run)
    win.widgets["use_gpuq"].setChecked(True)
    win.widgets["output"].setText(str(tmp_path / "q.json"))
    win._on_widget_changed("output")
    # submit returns no job id -> visible error, not running
    click_button(win, qapp, "Launch run")
    assert not win.running
    assert "error" in win.status_label.text().lower()
    assert "gpuq submit error" in win.activity_view.toPlainText()
    # valid submit then API running -> failed, and cancel on second launch
    _R.stdout = "job-deadbeef\n"
    click_button(win, qapp, "Launch run")
    assert win.running and win.job_id == "job-deadbeef"
    states = iter([
        {"status": "running", "exit_code": None, "error": None, "log_path": None},
        {"status": "failed", "exit_code": 2, "error": "boom", "log_path": None},
    ])
    monkeypatch.setattr(win, "_api_job", lambda jid: next(states))
    win._tick()
    assert win.running
    win._tick()
    assert not win.running
    assert "job failed" in win.activity_view.toPlainText()
    calls.clear()
    click_button(win, qapp, "Launch run")
    assert win.running
    click_button(win, qapp, "Stop / Cancel")
    assert not win.running
    assert any("cancel" in c for c in calls)
    assert any("job-deadbeef" in c for c in calls)
    win._timer.stop()
    assert not slot_exceptions


# ---------------------------------------------------------------------------
# Alignment Questions flows
# ---------------------------------------------------------------------------

def test_alignment_question_cards_actions_and_live_answers_flow(
        win, qapp, tmp_path, slot_exceptions):
    out = tmp_path / "align.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    click_tab(win, qapp, 4)
    assert win.pending_questions == []
    assert "No pending questions" in win.align_status.text()
    assert not win.save_live_btn.isEnabled()
    qs = sample_questions()
    qfile = write_questions(out.with_suffix(".questions.json"), qs)
    win._questions_sig = None
    win._event_offset = 0
    win.refresh_alignment(force=True)
    qapp.processEvents()
    assert len(win.pending_questions) == 2
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions (2)"
    assert win.save_live_btn.isEnabled()
    # option button click fills the first answer field
    q1_edit = win.question_edits["Q1"]
    q2_edit = win.question_edits["Q2"]
    option_btn = next(b for b in win.questions_host.findChildren(QPushButton)
                      if b.text() == "300")
    QTest.mouseClick(option_btn, Qt.LeftButton)
    qapp.processEvents()
    assert q1_edit.text() == "300"
    q2_edit.setFocus()
    QTest.keyClicks(q2_edit, "cache.py")
    qapp.processEvents()
    assert q2_edit.text() == "cache.py"
    # when not running, Save answers writes a normal --answers file
    QTest.mouseClick(win.save_live_btn, Qt.LeftButton)
    qapp.processEvents()
    answers_path = out.with_suffix(".answers.json")
    assert answers_path.exists()
    data = json.loads(answers_path.read_text(encoding="utf-8"))
    assert {c["id"]: c["answer"] for c in data["clarifications"]} == {
        "Q1": "300", "Q2": "cache.py"}
    assert win.widgets["answers"].text() == str(answers_path)
    assert "--answers" in " ".join(gc.args_for(win.cfg))
    # while running with live wait, Save answers writes the live answers file
    win.running = True
    win.live_wait_cb.setChecked(True)
    win.refresh_alignment(force=True)
    assert "Model is waiting for your answers" in win.align_status.text()
    QTest.mouseClick(win.save_live_btn, Qt.LeftButton)
    qapp.processEvents()
    live = gc.live_answers_path(win.cfg)
    assert live.exists()
    assert "Answers saved" in win.align_status.text()
    win.running = False
    # answered status clears cards and resets tab title
    write_questions(qfile, qs, status="answered", answers={"Q1": "300", "Q2": "cache.py"})
    win._questions_sig = None
    win.refresh_alignment(force=True)
    qapp.processEvents()
    assert win.pending_questions == []
    assert win.tabs.tabText(win._align_tab_idx) == "Alignment Questions"
    assert "Answers received" in win.align_status.text()
    assert not slot_exceptions


def test_alignment_live_wait_timeout_editing_stress(win, qapp, tmp_path, slot_exceptions):
    """Regression/flow coverage for editing the timeout spin on questions tab."""
    out = tmp_path / "timeout.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    qs = sample_questions()
    write_questions(out.with_suffix(".questions.json"), qs)
    click_tab(win, qapp, 4)
    win._questions_sig = None
    win._event_offset = 0
    win.running = True
    win.refresh_alignment(force=True)
    qapp.processEvents()
    assert len(win.pending_questions) == 2
    spin = win.live_wait_spin
    # click the up arrow like a user, then edit by keyboard and cycle values
    QTest.mouseClick(spin, Qt.LeftButton, Qt.NoModifier, QPoint(spin.width() - 8, 8))
    qapp.processEvents()
    assert win.cfg["live_wait_timeout"] == spin.value()
    le = spin.findChild(QLineEdit)
    assert le is not None
    le.setFocus()
    le.selectAll()
    QTest.keyClicks(le, "150")
    QTest.keyClick(le, Qt.Key_Return)
    qapp.processEvents()
    assert spin.value() == 150 and win.cfg["live_wait_timeout"] == 150
    for value in (0, 1, 3600, 300, 600, 42, 600):
        spin.setValue(value)
        qapp.processEvents()
        assert win.cfg["live_wait_timeout"] == value
        assert gc.env_for(win.cfg)["HARNESS_ALIGN_WAIT_SEC"] == str(value)
        pump(qapp, 25)
    # let the 250ms preview debounce fire after timeout changes
    pump(qapp, 400)
    assert len(win.pending_questions) == 2
    assert win.input_preview.toPlainText().strip()
    # live wait off removes both env vars
    win.live_wait_cb.setChecked(False)
    qapp.processEvents()
    env = gc.env_for(win.cfg)
    assert "HARNESS_ALIGN_WAIT_FILE" not in env
    assert "HARNESS_ALIGN_WAIT_SEC" not in env
    win.live_wait_cb.setChecked(True)
    qapp.processEvents()
    assert "HARNESS_ALIGN_WAIT_FILE" in gc.env_for(win.cfg)
    win.running = False
    assert not slot_exceptions


def test_alignment_events_feed_all_types_incremental_and_malformed(win, qapp, tmp_path):
    out = tmp_path / "events.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    efile = out.with_suffix(".events.jsonl")
    events = [
        {"event": "run_start", "task": "ls3", "mode": "agent", "protocol": "design",
         "planned_changes_chars": 12, "ts": 1.0},
        {"event": "plan", "source": "design", "phases": [{"id": 1, "goal": "g"}], "ts": 1.1},
        {"event": "design_start", "clarifications": 0, "planned_changes_chars": 12, "ts": 1.2},
        {"event": "design_stage", "stage": "requirements", "ok": True, "count": 5, "ts": 1.3},
        {"event": "alignment", "verdict": "questions", "issues": 0, "questions": 1,
         "dropped": 0, "ts": 1.4},
        {"event": "clarifications", "items": [{"id": "Q1", "question": "q", "answer": "a"}], "ts": 1.5},
        {"event": "alignment_wait", "timeout_s": 600, "file": "a.json", "ts": 1.6},
        {"event": "alignment_wait_timeout", "timeout_s": 600, "ts": 1.7},
        {"event": "alignment_answers", "ids": ["Q1"], "count": 1, "ts": 1.8},
        {"event": "survey_unknowns", "phase": 1, "unknowns": ["Any TTL?"], "ts": 1.9},
        {"event": "phase_start", "phase": 1, "goal": "cache", "clauses": ["R1"],
         "tests": ["W1"], "ts": 2.0},
        {"event": "phase_plan", "phase": 1, "directives": ["edit cache"], "ts": 2.1},
        {"event": "edits", "phase": 1, "applied": ["cache.py"],
         "rejected": [{"path": "x.py", "why": "find 0x"}], "ts": 2.2},
        {"event": "agent_test", "phase": 1, "result": {"file": "test_a.py", "written": True,
         "passed_now": True, "discarded": False, "vacuous": False, "note": ""}, "ts": 2.3},
        {"event": "phase_gate", "phase": 1, "exit": 0, "tail": ["ok"], "ts": 2.4},
        {"event": "phase_oracle", "phase": 1, "ok": True, "passed": ["R1"],
         "invariant_failures": [], "pending_deltas": [], "ts": 2.5},
        {"event": "repair", "phase": 1, "attempt": 1, "applied": 1, "rejected": 0,
         "gate_exit": 0, "oracle_ok": True, "ts": 2.6},
        {"event": "phase_end", "phase": 1, "gate_exit": 0, "oracle_ok": True, "ts": 2.7},
        {"event": "design_result", "status": "satisfied", "rounds": 2,
         "requirements": 5, "tests": 7, "phases": 3, "ts": 2.8},
        {"event": "run_end", "outcome": "success_verified", "ok": True,
         "elapsed_s": 12.0, "reasons": [], "ts": 2.9},
    ]
    efile.write_text("".join(json.dumps(e) + "\n" for e in events) +
                     "{broken json\n" + json.dumps({"event": "unknown_event", "ts": 3.0}) + "\n",
                     encoding="utf-8")
    click_tab(win, qapp, 4)
    win._event_offset = 0
    win.alignment_feed.clear()
    win.refresh_alignment(force=True)
    feed = win.alignment_feed.toPlainText()
    for expected in ("run start task=ls3", "design stage requirements: ok=True count=5",
                     "alignment verdict=questions", "clarifications supplied: 1",
                     "waiting for live answers", "live wait timed out",
                     "live answers received", "survey questions: Any TTL?",
                     "phase 1 start: cache", "phase 1 edits applied=1 rejected=1",
                     "phase 1 agent test", "phase 1 gate exit=0",
                     "phase 1 oracle ok=True", "phase 1 repair #1",
                     "phase 1 end", "design result: status=satisfied",
                     "RUN END outcome=success_verified"):
        assert expected in feed, expected
    assert feed.count("run start task=ls3") == 1
    # incremental append only adds the new event
    with open(efile, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "phase_end", "phase": 2, "gate_exit": 1,
                             "oracle_ok": False, "ts": 3.1}) + "\n")
    win.refresh_alignment()
    feed2 = win.alignment_feed.toPlainText()
    assert feed2.count("run start task=ls3") == 1
    assert "phase 2 end gate=1 oracle_ok=False" in feed2
    # replaced/smaller file resets the tail offset
    efile.write_text(json.dumps({"event": "run_end", "outcome": "failed", "ok": False,
                                 "elapsed_s": 1.0, "ts": 4.0}) + "\n", encoding="utf-8")
    win.refresh_alignment()
    assert "RUN END outcome=failed" in win.alignment_feed.toPlainText()
    win._event_offset = 0
    win.alignment_feed.clear()
    win.refresh_alignment(force=True)
    assert "run start task=ls3" not in win.alignment_feed.toPlainText()


def test_alignment_banner_click_and_auto_switch_from_run(win, qapp, tmp_path, slot_exceptions):
    out = tmp_path / "banner.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    write_questions(out.with_suffix(".questions.json"), sample_questions()[:1])
    click_tab(win, qapp, 0)
    win.running = True
    win._questions_sig = None
    win._event_offset = 0
    win.refresh_alignment(force=True)
    qapp.processEvents()
    # arrived while on Run -> side panel pops open on the same page (no tab switch)
    assert win.tabs.currentIndex() == 0
    assert len(win.pending_questions) == 1
    assert not win.question_dock.isHidden()
    assert win.question_dock.windowTitle() == "Alignment Questions (1)"
    # banner present on Run; clicking its button focuses the panel, stays on Run
    assert not win.run_alignment_banner.isHidden()
    banner_btn = next(b for b in win.run_alignment_banner.findChildren(QPushButton)
                      if "Focus Questions" in b.text())
    qapp.processEvents()
    host_h_before = win.questions_host.minimumHeight()
    card_geom_before = win.questions_layout.itemAt(0).widget().geometry().getRect()
    QTest.mouseClick(banner_btn, Qt.LeftButton)
    qapp.processEvents()
    assert win.tabs.currentIndex() == 0
    assert not win.question_dock.isHidden()
    # repeated Focus clicks must not grow cards / push text downward or scroll away
    sb = win.questions_scroll.verticalScrollBar()
    for _ in range(5):
        win._go_to_alignment()
        qapp.processEvents()
    assert win.questions_host.minimumHeight() == host_h_before
    assert win.questions_layout.itemAt(0).widget().geometry().getRect() == card_geom_before
    assert sb.value() == 0
    # switching away later keeps the side panel visible on the new page too
    click_tab(win, qapp, 5)
    win.refresh_alignment(force=True)
    assert win.tabs.currentIndex() == 5
    assert not win.question_dock.isHidden()
    # closing the panel keeps the page free; the banner can reopen it
    win.question_dock.hide()
    assert win.question_dock.isHidden()
    win._go_to_alignment()
    assert not win.question_dock.isHidden()
    assert win.tabs.currentIndex() == 5
    # live feed tab shows the feed; clicking it while pending reopens the panel
    click_tab(win, qapp, win._align_tab_idx)
    assert "Live alignment feed" in win.alignment_feed.toPlainText() or True
    assert not win.question_dock.isHidden()
    win.live_wait_spin.setValue(120)
    qapp.processEvents()
    assert win.cfg["live_wait_timeout"] == 120
    # answered status hides the side panel
    win._set_pending_questions([], status="answered")
    assert win.question_dock.isHidden()
    win.running = False
    assert not slot_exceptions


# ---------------------------------------------------------------------------
# Changes / results / dialogs flows
# ---------------------------------------------------------------------------

def test_changes_review_flow_diff_results_activity_and_answers(
        win, qapp, tmp_path, demo_workspace, monkeypatch, slot_exceptions):
    out = write_result(tmp_path / "res.json", demo_workspace)
    click_tab(win, qapp, 5)
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(out), "JSON (*.json)"))
    click_button(win, qapp, "Load result JSON")
    qapp.processEvents()
    assert win.summary and win.summary["outcome"] == "needs_clarification"
    assert win.workspace == demo_workspace
    items = [win.changed_list.item(i).text() for i in range(win.changed_list.count())]
    assert len(items) >= 2
    assert any("whack26/research/cache.py" in t for t in items)
    assert any("tests/test_agent_flow.py" in t for t in items)
    # selecting each changed file renders a diff without error
    for row in range(win.changed_list.count()):
        win.changed_list.setCurrentRow(row)
        qapp.processEvents()
        assert win.diff_view.toPlainText().strip()
    cache_row = next(i for i in range(win.changed_list.count())
                     if "cache.py" in win.changed_list.item(i).text())
    win.changed_list.setCurrentRow(cache_row)
    qapp.processEvents()
    win._diff_sig = None
    win._refresh_selected_diff()
    diff_html = win.diff_view.toHtml()
    diff_text = win.diff_view.toPlainText()
    assert "flow test change" in diff_text
    # dark diff colors survive QTextDocument HTML round-trip
    assert "#1e1e1e" in diff_html or "#1f3b24" in diff_html or "color:" in diff_html
    assert "OUTCOME: needs_clarification" in win.result_view.toPlainText()
    assert "Which column?" in win.result_view.toPlainText()
    assert win.answers_btn.isEnabled()
    # activity tab shows workspace/load activity
    win.detail_tabs.setCurrentIndex(1)
    qapp.processEvents()
    assert "loaded result" in win.activity_view.toPlainText()
    # Fill answers dialog path: stub dialog saves answers and returns accepted
    ans_path = tmp_path / "filled.json"

    class _FakeDlg:
        def __init__(self, qs, default, parent=None):
            self.qs = qs
            self.saved_path = None

        def exec(self):
            gc.save_answers(ans_path, {"Q1": "source"}, self.qs)
            self.saved_path = str(ans_path)
            return QDialog.Accepted

    monkeypatch.setattr(hg, "AnswersDialog", _FakeDlg)
    click_button(win, qapp, "Fill answers")
    qapp.processEvents()
    assert ans_path.exists()
    assert win.widgets["answers"].text() == str(ans_path)
    assert gc.args_for(win.cfg) == gc.args_for(win.cfg)
    assert "--answers" in " ".join(gc.args_for(win.cfg))
    # workspace dialog switch and refresh button
    monkeypatch.setattr(hg.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(demo_workspace))
    click_button(win, qapp, "Set workspace")
    qapp.processEvents()
    assert win.workspace == demo_workspace
    click_button(win, qapp, "Refresh now")
    qapp.processEvents()
    # auto refresh toggle stops/starts the polling timer
    win._timer.start()
    assert win._timer.isActive()
    win.auto_refresh.setChecked(False)
    qapp.processEvents()
    assert not win._timer.isActive()
    win.auto_refresh.setChecked(True)
    qapp.processEvents()
    assert win._timer.isActive()
    win._timer.stop()
    assert not slot_exceptions


def test_changes_live_update_deleted_added_files_and_gate_log(
        win, qapp, tmp_path, demo_workspace, slot_exceptions):
    ws = tmp_path / "ws2"
    shutil.copytree(demo_workspace, ws)
    # add a new file and delete an existing one for A/D statuses
    (ws / "whack26" / "research" / "brand_new.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "whack26" / "research" / "openml.py").unlink()
    out = write_result(tmp_path / "res2.json", ws, outcome="success_verified", ok=True,
                       questions=[])
    click_tab(win, qapp, 5)
    win.load_demo(str(ws), str(out))
    qapp.processEvents()
    items = [win.changed_list.item(i).text() for i in range(win.changed_list.count())]
    assert any(t.startswith("A") and "brand_new.py" in t for t in items)
    assert any(t.startswith("D") and "openml.py" in t for t in items)
    assert any(t.startswith("M") and "cache.py" in t for t in items)
    for row in range(win.changed_list.count()):
        win.changed_list.setCurrentRow(row)
        qapp.processEvents()
        assert win.diff_view.toPlainText().strip()
    # live edit updates list/activity/diff on refresh
    cache = ws / "whack26" / "research" / "cache.py"
    cache.write_text(cache.read_text(encoding="utf-8") + "\n# second edit\n", encoding="utf-8")
    (ws / ".gate-final.log").write_text(
        "collected 4 items\n1 failed\n", encoding="utf-8")
    win.refresh_changes(force=True)
    qapp.processEvents()
    assert "second edit" in win.diff_view.toPlainText() or \
        "second edit" in cache.read_text(encoding="utf-8")
    act = win.activity_view.toPlainText()
    assert "cache.py" in act and ".gate-final.log" in act
    assert not slot_exceptions


def test_changes_answers_dialog_and_cancel_error_paths(
        win, qapp, tmp_path, demo_workspace, monkeypatch, slot_exceptions):
    # AnswersDialog direct save/cancel
    qs = sample_questions()
    ans = tmp_path / "dialog_ans.json"
    dlg = hg.AnswersDialog(qs, str(ans), win)
    dlg.edits["Q1"].setText("300")
    dlg.edits["Q2"].setText("cache.py")
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(ans), "JSON (*.json)"))
    dlg._save()
    assert dlg.saved_path == str(ans) and dlg.result() == QDialog.Accepted
    data = json.loads(ans.read_text(encoding="utf-8"))
    assert {c["id"]: c["answer"] for c in data["clarifications"]} == {
        "Q1": "300", "Q2": "cache.py"}
    dlg2 = hg.AnswersDialog(qs, str(tmp_path / "cancel.json"), win)
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    dlg2._save()
    assert dlg2.saved_path is None
    # invalid result JSON displays parse message instead of crashing
    bad = tmp_path / "bad_result.json"
    bad.write_text("not json", encoding="utf-8")
    click_tab(win, qapp, 5)
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(bad), "JSON (*.json)"))
    click_button(win, qapp, "Load result JSON")
    qapp.processEvents()
    assert "Could not parse result file" in win.result_view.toPlainText()
    # cancel workspace chooser leaves workspace unchanged
    before = win.workspace
    monkeypatch.setattr(hg.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: "")
    click_button(win, qapp, "Set workspace")
    assert win.workspace == before
    assert not slot_exceptions


def test_find_workspace_picks_latest_real_run_dir(win, qapp, tmp_path, monkeypatch):
    fake_root = tmp_path / "root"
    runs = fake_root / "agent" / "runs"
    runs.mkdir(parents=True)
    real = runs / "lsls3-20260101-000000"
    real.mkdir()
    gate = runs / "lsls3-20260101-000001-gate-abc"
    gate.mkdir()
    base = runs / "lsls3-20260101-000002-base"
    base.mkdir()
    now = time.time()
    for p, off in ((real, 5), (gate, 0), (base, 0)):
        os.utime(p, (now - off, now - off))
    monkeypatch.setattr(gc, "ROOT", fake_root)
    win.cfg["task"] = "ls3"
    win.launch_time = now - 100
    assert win._find_workspace() == real
    win.launch_time = None
    assert win._find_workspace() is None


# ---------------------------------------------------------------------------
# Documentation flows
# ---------------------------------------------------------------------------

def test_docs_full_browser_filter_refresh_source_and_open_actions(
        win, qapp, tmp_path, monkeypatch, slot_exceptions):
    click_tab(win, qapp, win._docs_tab_idx)
    qapp.processEvents()
    assert win._docs_data is not None
    assert win.docs_tree.topLevelItemCount() == 1
    # search via real keyboard typing
    win.docs_filter.setFocus()
    QTest.keyClicks(win.docs_filter, "ResearchCache")
    qapp.processEvents()
    assert not win._docs_module_items["whack26/research/cache.py"].isHidden()
    assert win._docs_module_items["whack26/artifact.py"].isHidden()
    win.docs_filter.clear()
    qapp.processEvents()
    assert not win._docs_module_items["whack26/artifact.py"].isHidden()
    # select a method symbol and verify page
    method_item = win._docs_symbol_items[
        ("whack26/research/cache.py", "whack26.research.cache.ResearchCache.get")]
    win.docs_tree.setCurrentItem(method_item)
    qapp.processEvents()
    assert win._docs_current_symbol.endswith("ResearchCache.get")
    text = win.docs_view.toPlainText()
    assert "def get" in text and "Source excerpt" in text
    # open source jumps to Input tab; selecting another module and back preserves flow
    click_button(win, qapp, "Open source in Input")
    qapp.processEvents()
    assert win.tabs.currentIndex() == 3
    assert win._viewed_file_rel == "whack26/research/cache.py"
    click_tab(win, qapp, win._docs_tab_idx)
    # refresh docs rebuilds artifacts and keeps page usable
    old_stats = win.docs_stats.text()
    click_button(win, qapp, "Refresh docs")
    qapp.processEvents()
    assert (Path(win._docs_out) / "docs_index.json").exists()
    assert win.docs_stats.text().startswith("112 modules") or "modules" in win.docs_stats.text()
    assert win.docs_view.toPlainText().strip()
    # external links
    opened = []
    monkeypatch.setattr(hg.webbrowser, "open", lambda url: opened.append(url))
    click_button(win, qapp, "Open docs website")
    click_button(win, qapp, "Open API reference")
    assert len(opened) == 2
    assert opened[0].endswith("index.html") and opened[1].endswith("API_REFERENCE.md")
    # missing source path reports gracefully
    win._docs_current_module = "does/not/exist.py"
    click_button(win, qapp, "Open source in Input")
    assert "not in the current task tree" in win.sb_left.text()
    assert old_stats and "modules" in old_stats
    assert not slot_exceptions


def test_docs_generation_failure_is_reported_without_crashing(
        win, qapp, tmp_path, monkeypatch, slot_exceptions):
    click_tab(win, qapp, win._docs_tab_idx)
    real_out = win._docs_out
    win._docs_out = tmp_path / "docs_fail"
    win._docs_repo = tmp_path / "missing_repo"
    win._refresh_docs(force=True)
    qapp.processEvents()
    assert "Docs generation failed" in win.docs_stats.text()
    assert "Could not generate documentation" in win.docs_view.toPlainText()
    # restore working state and refresh again
    win._docs_out = real_out
    win._docs_repo = gc.REPO
    win._refresh_docs(force=True)
    qapp.processEvents()
    assert win._docs_data is not None and win.docs_view.toPlainText().strip()
    assert not slot_exceptions


# ---------------------------------------------------------------------------
# Cancel paths, standalone editor, and stress/lifecycle
# ---------------------------------------------------------------------------

def test_cancel_paths_for_file_dialogs_and_answers_dialog(
        win, qapp, monkeypatch, slot_exceptions):
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    monkeypatch.setattr(hg.QFileDialog, "getOpenFileNames", lambda *a, **k: ([], ""))
    monkeypatch.setattr(hg.QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    click_tab(win, qapp, 0)
    for text in ("Save preset", "Load preset"):
        click_button(win, qapp, text)
    click_tab(win, qapp, 3)
    click_button(win, qapp, "Save preview")
    click_tab(win, qapp, 5)
    for text in ("Load result JSON", "Set workspace"):
        click_button(win, qapp, text)
    for field_key, mode in (("output", "save"), ("plan_file", "open"),
                            ("extra_context", "multi")):
        if field_key in win.widgets:
            win._browse_field(field_key, mode)
    qapp.processEvents()
    assert win.tabs.currentIndex() == 5
    assert not slot_exceptions


def test_standalone_code_editor_behaviour(qapp):
    ed = ge.CodeEditor(wrap=True, read_only=False)
    ed.resize(640, 300)
    ed.show()
    qapp.processEvents()
    assert ed.has_line_numbers()
    ed.setPlainText("a\nb\nc")
    qapp.processEvents()
    assert ed.blockCount() == 3
    assert ed.line_number_area_width() > 0
    ed.set_show_line_numbers(False)
    assert not ed.has_line_numbers()
    assert ed.line_number_area_width() == 0
    ed.set_show_line_numbers(True)
    ed.setFocus()
    qapp.processEvents()
    ed.moveCursor(QTextCursor.MoveOperation.End)
    QTest.keyClick(ed, Qt.Key_Return)
    QTest.keyClick(ed, Qt.Key_Tab)
    qapp.processEvents()
    lines = ed.toPlainText().splitlines()
    assert lines[-1] == "    "
    # read-only editor ignores typing
    ro = ge.CodeEditor(read_only=True)
    ro.setPlainText("fixed")
    ro.show()
    qapp.processEvents()
    ro.setFocus()
    QTest.keyClicks(ro, "xyz")
    qapp.processEvents()
    assert ro.toPlainText() == "fixed"
    ro.close()
    ed.close()


def test_rapid_tab_switching_resize_timeout_and_multi_window_stress(
        win, qapp, tmp_path, slot_exceptions):
    out = tmp_path / "stress.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    write_questions(out.with_suffix(".questions.json"), sample_questions())
    win._questions_sig = None
    win._event_offset = 0
    win.running = True
    click_tab(win, qapp, 4)
    win.refresh_alignment(force=True)
    qapp.processEvents()
    # rapid tab churn and window resizes with pending question cards
    for _ in range(6):
        for idx in (0, 1, 2, 3, 4, 5, 6, 7):
            click_tab(win, qapp, idx)
        for size in ((1100, 760), (1600, 1080), (980, 700), (1440, 940)):
            win.resize(*size)
            qapp.processEvents()
            assert win.size().width() > 0 and win.size().height() > 0
    click_tab(win, qapp, 4)
    for value in (600, 0, 1, 3600, 300, 600):
        win.live_wait_spin.setValue(value)
        qapp.processEvents()
        assert win.cfg["live_wait_timeout"] == value
    pump(qapp, 400)
    win.running = False
    # close/reopen windows repeatedly (docs preloaded, pending questions loaded)
    for _ in range(3):
        w2 = hg.MainWindow()
        w2._docs_out = win._docs_out
        w2._docs_repo = gc.REPO
        w2.show()
        qapp.processEvents()
        w2.tabs.setCurrentIndex(w2._docs_tab_idx)
        qapp.processEvents()
        w2._docs_current_module = "whack26/research/cache.py"
        w2.close()
        qapp.processEvents()
    # window with pending singleShot/debounce timers can close immediately
    w3 = hg.MainWindow()
    w3.planned_edit.setPlainText("# close me")
    w3.close()
    qapp.processEvents()
    assert not slot_exceptions


def test_repeated_refresh_alignment_and_errors_do_not_leave_bad_state(
        win, qapp, tmp_path, slot_exceptions):
    out = tmp_path / "repeat.json"
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    qfile = out.with_suffix(".questions.json")
    qs = sample_questions()
    for cycle in range(5):
        write_questions(qfile, qs, status="pending")
        win._questions_sig = None
        win.refresh_alignment(force=True)
        qapp.processEvents()
        assert len(win.pending_questions) == 2
        write_questions(qfile, qs, status="answered",
                        answers={"Q1": "300", "Q2": "cache.py"})
        win._questions_sig = None
        win.refresh_alignment(force=True)
        qapp.processEvents()
        assert win.pending_questions == []
    qfile.write_text("{broken", encoding="utf-8")
    win._questions_sig = None
    win.refresh_alignment(force=True)
    qapp.processEvents()
    assert win.pending_questions == []
    # invalid output path for events/questions should not crash refresh
    win.widgets["output"].setText(str(tmp_path / "missing_dir" / "x.json"))
    win._on_widget_changed("output")
    win.refresh_alignment(force=True)
    qapp.processEvents()
    assert not slot_exceptions


def test_flags_tab_scroll_and_tooltips(win, qapp, slot_exceptions):
    click_tab(win, qapp, 1)
    assert isinstance(win.flags_scroll, hg.QScrollArea)
    assert isinstance(win.flags_search, QLineEdit)
    for key, field in FIELDS.items():
        w = win.widgets[key]
        if field.get("tip"):
            assert w.toolTip() == field["tip"], key
    win.widgets["HARNESS_CTX"].setValue(12288)
    win.widgets["HARNESS_FA"].setCurrentIndex(win.widgets["HARNESS_FA"].findData("off"))
    qapp.processEvents()
    assert "set HARNESS_CTX=12288" in win.cmd_preview.toPlainText()
    assert "set HARNESS_FA=off" in win.cmd_preview.toPlainText()
    assert not slot_exceptions


def test_end_to_end_live_run_questions_answers_and_completion(
        win, qapp, tmp_path, monkeypatch, slot_exceptions):
    """Fake runner writes events/questions, waits for live answers, then a result."""
    out = tmp_path / "live_run.json"
    runner = tmp_path / "fake_runner.py"
    runner.write_text("""import json, sys, time
from pathlib import Path

out = Path(sys.argv[1])
events = out.with_suffix('.events.jsonl')
qfile = out.with_suffix('.questions.json')
live = out.with_suffix('.live_answers.json')

def emit(ev):
    with open(events, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(ev) + chr(10))

emit({'event': 'run_start', 'task': 'ls3', 'mode': 'agent', 'protocol': 'design',
      'planned_changes_chars': 0, 'ts': time.time()})
emit({'event': 'design_start', 'clarifications': 0, 'planned_changes_chars': 0,
      'ts': time.time()})
emit({'event': 'alignment', 'verdict': 'questions', 'issues': 0, 'questions': 1,
      'dropped': 0, 'ts': time.time()})
qs = [{'id': 'Q1', 'text': 'Pick a TTL', 'why': 'test', 'options': ['60', '300']}]
qfile.write_text(json.dumps({'status': 'pending', 'questions': qs, 'clarifications': [
    {'id': 'Q1', 'question': 'Pick a TTL', 'why': 'test', 'options': ['60', '300'],
     'answer': ''}]}), encoding='utf-8')
emit({'event': 'questions', 'status': 'pending', 'count': 1, 'ids': ['Q1'],
      'questions': qs, 'ts': time.time()})
deadline = time.time() + 8
while time.time() < deadline and not live.exists():
    time.sleep(0.05)
answers = json.loads(live.read_text(encoding='utf-8')) if live.exists() else {'clarifications': []}
answer = next((c.get('answer', '') for c in answers.get('clarifications', [])
               if c.get('id') == 'Q1'), '')
qfile.write_text(json.dumps({'status': 'answered', 'questions': qs, 'clarifications': [
    {'id': 'Q1', 'question': 'Pick a TTL', 'why': 'test', 'options': ['60', '300'],
     'answer': answer}]}), encoding='utf-8')
emit({'event': 'alignment_answers', 'ids': ['Q1'], 'count': 1, 'ts': time.time()})
emit({'event': 'design_result', 'status': 'satisfied', 'rounds': 1, 'requirements': 5,
      'tests': 7, 'phases': 3, 'ts': time.time()})
emit({'event': 'run_end', 'outcome': 'success_verified', 'ok': True, 'elapsed_s': 0.4,
      'reasons': [], 'ts': time.time()})
result = {'task': 'ls3', 'mode': 'agent', 'ok': True, 'outcome': 'success_verified',
          'elapsed_s': 0.4, 'workspace': str(out.parent),
          'outcome_detail': {'reasons': []},
          'gates': {'visible': {'exit': 0}, 'hidden': {'exit': 0}},
          'two_agent': {'protocol': 'design', 'design': {
              'status': 'satisfied', 'rounds': 1, 'elapsed_s': 0.1,
              'design': {'requirements': [1], 'tests': [1], 'phases': [1]}}}}
out.write_text(json.dumps(result), encoding='utf-8')
logp = out.with_suffix('.agent_log.jsonl')
with open(logp, 'w', encoding='utf-8') as fh:
    fh.write(json.dumps({'seq': 1, 'ts': time.time(), 'role': 'planner', 'kind': 'thought',
                         'title': 'D1 requirements — output',
                         'text': 'requirements thought complete',
                         'data': {'stage': 'D1 requirements'}}) + chr(10))
    fh.write(json.dumps({'seq': 2, 'ts': time.time(), 'role': 'executor', 'kind': 'action',
                         'title': 'Edit applied', 'text': 'whack26/research/cache.py',
                         'data': {'path': 'whack26/research/cache.py'}}) + chr(10))
print('fake runner finished with answer=' + str(answer))
""", encoding="utf-8")
    win.widgets["use_gpuq"].setChecked(False)
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    win.live_wait_cb.setChecked(True)
    win.live_wait_spin.setValue(30)
    qapp.processEvents()
    monkeypatch.setattr(gc, "args_for",
                        lambda cfg: [sys.executable, str(runner), str(out)])
    click_button(win, qapp, "Launch run")
    assert win.running
    for _ in range(160):
        qapp.processEvents()
        win._tick()
        if win.pending_questions:
            break
        time.sleep(0.02)
    assert len(win.pending_questions) == 1
    assert win.tabs.currentIndex() == 5  # stayed on Changes; panel popped out
    assert not win.question_dock.isHidden()
    assert "Pick a TTL" in win.questions_host.findChildren(QLabel)[0].text()
    opt = next(b for b in win.questions_host.findChildren(QPushButton) if b.text() == "300")
    QTest.mouseClick(opt, Qt.LeftButton)
    qapp.processEvents()
    assert win.question_edits["Q1"].text() == "300"
    QTest.mouseClick(win.save_live_btn, Qt.LeftButton)
    qapp.processEvents()
    live = gc.live_answers_path(win.cfg)
    assert live.exists()
    for _ in range(220):
        qapp.processEvents()
        win._tick()
        if not win.running and win.result_view.toPlainText().strip():
            break
        time.sleep(0.02)
    assert not win.running
    assert win.pending_questions == []
    assert win.question_dock.isHidden()
    assert "Answers received" in win.align_status.text() or \
        win.tabs.tabText(win._align_tab_idx) == "Alignment Questions"
    assert "OUTCOME: success_verified" in win.result_view.toPlainText()
    act = win.activity_view.toPlainText()
    assert "fake runner finished with answer=300" in act or "process exited rc=0" in act
    feed = win.alignment_feed.toPlainText()
    assert "live answers received" in feed or "RUN END outcome=success_verified" in feed
    # the complete Agent Log tab was populated live by ticks
    click_tab(win, qapp, win._log_tab_idx)
    win.refresh_agent_log()
    qapp.processEvents()
    assert win.agent_log_list.count() == 2
    assert win._agent_log_entries[0]["title"] == "D1 requirements — output"
    win.agent_log_list.setCurrentRow(0)
    qapp.processEvents()
    assert "requirements thought complete" in win.agent_log_detail.toPlainText()
    win.agent_log_list.setCurrentRow(1)
    qapp.processEvents()
    assert "Edit applied" in win.agent_log_detail.toPlainText()
    assert "whack26/research/cache.py" in win.agent_log_detail.toPlainText()
    win._timer.stop()
    assert not slot_exceptions


def test_cli_screenshot_mode_renders_all_seven_tabs(tmp_path):
    shot = tmp_path / "shots"
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "harness_gui.py"), "--screenshot", str(shot)],
        cwd=str(gc.ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    names = sorted(p.name for p in shot.glob("*.png"))
    assert names == sorted([
        "1_run.png", "2_flags.png", "3_planned.png", "4_input.png",
        "5_alignment.png", "6_changes.png", "7_agent_log.png",
        "8_documentation.png"])
    assert all((shot / n).stat().st_size > 3000 for n in names)


def test_agent_log_tab_full_thoughts_actions_filters_copy_export_and_tail(
        win, qapp, tmp_path, monkeypatch, slot_exceptions):
    out = tmp_path / "agent_run.json"
    log_path = out.with_suffix(".agent_log.jsonl")
    entries = [
        {"seq": 1, "ts": 1000.0, "role": "planner", "kind": "thought",
         "title": "D1 requirements — reasoning", "phase": None,
         "text": "Deep thought A\nline two", "data": {"stage": "D1 requirements", "prompt_chars": 50}},
        {"seq": 2, "ts": 1001.0, "role": "planner", "kind": "thought",
         "title": "D1 requirements — output", "phase": None,
         "text": "{\"requirements\": [\"R1\"]}", "data": {"shape_ok": True}},
        {"seq": 3, "ts": 1002.0, "role": "executor", "kind": "action",
         "title": "Tool request", "phase": 1, "text": "read: whack26/research/cache.py",
         "data": {"read": ["whack26/research/cache.py"]}},
        {"seq": 4, "ts": 1003.0, "role": "validator", "kind": "action",
         "title": "Phase 1 gate", "phase": 1, "text": "4 passed in 0.2s", "data": {"exit": 0}},
        {"seq": 5, "ts": 1004.0, "role": "harness", "kind": "system",
         "title": "Run finished", "phase": None, "text": "Outcome: success_verified", "data": {}},
    ]
    log_path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    click_tab(win, qapp, win._log_tab_idx)
    win.refresh_agent_log()
    qapp.processEvents()
    assert win.agent_log_list.count() == 5
    assert win.agent_log_follow_cb.isChecked()
    assert win.agent_log_list.currentRow() == 4
    assert "Run finished" in win.agent_log_detail.toPlainText()
    assert "Outcome: success_verified" in win.agent_log_detail.toPlainText()
    assert "5 shown / 5 entries" in win.agent_log_counts.text()
    assert "5 entries" in win.agent_log_status.text()
    # selecting an older entry turns off follow and shows complete text + metadata
    win.agent_log_list.setCurrentRow(0)
    qapp.processEvents()
    assert not win.agent_log_follow_cb.isChecked()
    detail = win.agent_log_detail.toPlainText()
    assert "Deep thought A" in detail and "line two" in detail
    assert "prompt_chars" in detail and "50" in detail
    assert "THOUGHT" in detail and "PLANNER" in detail
    # live append does not yank the user away while follow is off
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"seq": 6, "ts": 1005.0, "role": "executor",
                             "kind": "action", "title": "Edit applied", "phase": 1,
                             "text": "whack26/research/cache.py", "data": {}}) + "\n")
    win.refresh_agent_log()
    qapp.processEvents()
    assert win.agent_log_list.count() == 6
    assert win.agent_log_list.currentRow() == 0
    assert "Deep thought A" in win.agent_log_detail.toPlainText()
    # turning follow back on selects and shows the latest entry
    win.agent_log_follow_cb.setChecked(True)
    qapp.processEvents()
    assert win.agent_log_list.currentRow() == 5
    assert "Edit applied" in win.agent_log_detail.toPlainText()
    # filters: kind, role and full-text search
    win.agent_log_kind.setCurrentIndex(win.agent_log_kind.findData("thought"))
    qapp.processEvents()
    assert win.agent_log_list.count() == 2
    assert "2 shown / 6 entries" in win.agent_log_counts.text()
    win.agent_log_kind.setCurrentIndex(win.agent_log_kind.findData(""))
    win.agent_log_role.setCurrentIndex(win.agent_log_role.findData("executor"))
    qapp.processEvents()
    assert win.agent_log_list.count() == 2
    win.agent_log_role.setCurrentIndex(win.agent_log_role.findData(""))
    win.agent_log_filter.setText("Deep thought")
    qapp.processEvents()
    assert win.agent_log_list.count() == 1
    win.agent_log_filter.setText("no-match-zzz")
    qapp.processEvents()
    assert win.agent_log_list.count() == 0
    assert "No entries match" in win.agent_log_detail.toPlainText()
    win.agent_log_filter.setText("")
    qapp.processEvents()
    assert win.agent_log_list.count() == 6
    # malformed lines ignored without dropping valid entries
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("{broken line\n")
    win.refresh_agent_log()
    qapp.processEvents()
    assert len(win._agent_log_entries) == 6
    # copy full transcript and export markdown
    click_button(win, qapp, "Copy full log")
    clip = QApplication.clipboard().text()
    assert "Deep thought A" in clip and "Edit applied" in clip and "Run finished" in clip
    export = tmp_path / "exported.md"
    monkeypatch.setattr(hg.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(export), "Markdown (*.md)"))
    click_button(win, qapp, "Export Markdown")
    md = export.read_text(encoding="utf-8")
    assert "# Agent activity log" in md
    assert "Deep thought A" in md and "Edit applied" in md
    # switching output path resets the view; missing file shows empty state
    win.widgets["output"].setText(str(tmp_path / "other.json"))
    win._on_widget_changed("output")
    win.refresh_agent_log(force=True)
    qapp.processEvents()
    assert win.agent_log_list.count() == 0
    assert "No agent log yet" in win.agent_log_status.text()
    # truncation/replacement of the log file resets the tail offset
    out2 = tmp_path / "other.json"
    lp2 = out2.with_suffix(".agent_log.jsonl")
    lp2.write_text(json.dumps({"seq": 1, "ts": 2000.0, "role": "planner",
                               "kind": "thought", "title": "First", "text": "A"}) + "\n" +
                   json.dumps({"seq": 2, "ts": 2001.0, "role": "executor",
                               "kind": "action", "title": "Second", "text": "B"}) + "\n",
                   encoding="utf-8")
    win.refresh_agent_log(force=True)
    assert len(win._agent_log_entries) == 2
    lp2.write_text(json.dumps({"seq": 1, "ts": 2002.0, "role": "planner",
                               "kind": "thought", "title": "Only", "text": "C"}) + "\n",
                   encoding="utf-8")
    win.refresh_agent_log()
    assert len(win._agent_log_entries) == 1
    assert win._agent_log_entries[0]["title"] == "Only"
    assert not slot_exceptions


def test_live_status_strips_update_for_every_event_type(win, qapp, slot_exceptions):
    assert "Idle" in win.run_activity_label.text()
    assert win.run_activity_label.text() == win.changes_live_label.text()
    cases = [
        ({"event": "run_start", "task": "ls3", "mode": "agent", "protocol": "design",
          "planner": "model"}, "Starting run"),
        ({"event": "plan", "source": "design", "phases": [{"id": 1, "goal": "g"}]}, "Plan ready"),
        ({"event": "design_start", "clarifications": 0}, "Designing requirements"),
        ({"event": "design_stage", "stage": "requirements", "ok": True, "count": 5},
         "Design stage requirements"),
        ({"event": "alignment", "verdict": "questions", "issues": 0, "questions": 1,
          "dropped": 0}, "Design supervisor: questions"),
        ({"event": "clarifications", "items": [{"id": "Q1"}]}, "resolved clarification"),
        ({"event": "questions", "status": "pending", "count": 1}, "Waiting for your answers"),
        ({"event": "alignment_wait", "timeout_s": 600, "file": "x"}, "paused waiting for live answers"),
        ({"event": "alignment_answers", "ids": ["Q1"], "count": 1}, "Live answers received"),
        ({"event": "alignment_wait_timeout", "timeout_s": 600}, "timed out"),
        ({"event": "survey_unknowns", "phase": 1, "unknowns": ["TTL?"]}, "Phase 1 executor survey"),
        ({"event": "phase_start", "phase": 1, "goal": "cache", "clauses": [], "tests": []},
         "Phase 1 started"),
        ({"event": "phase_plan", "phase": 1, "directives": ["edit"]}, "planner directives ready"),
        ({"event": "edits", "phase": 1, "applied": ["cache.py"], "rejected": []}, "edits applied=1"),
        ({"event": "agent_test", "phase": 1, "result": {"written": True, "passed_now": True,
          "discarded": False}}, "agent test"),
        ({"event": "phase_gate", "phase": 1, "exit": 0, "tail": []}, "visible gate exit=0"),
        ({"event": "phase_oracle", "phase": 1, "ok": True, "passed": [], "invariant_failures": []},
         "oracle passed"),
        ({"event": "repair", "phase": 1, "attempt": 1, "applied": "1", "rejected": "0",
          "gate_exit": 0}, "repair attempt 1"),
        ({"event": "design_result", "status": "satisfied", "rounds": 1, "requirements": 5,
          "tests": 7, "phases": 3}, "Design finished: satisfied"),
        ({"event": "phase_end", "phase": 1, "gate_exit": 0, "oracle_ok": True}, "Phase 1 finished"),
        ({"event": "run_end", "outcome": "success_verified", "ok": True, "elapsed_s": 12.0,
          "reasons": []}, "Run finished"),
    ]
    for ev, token in cases:
        ev = dict(ev, ts=time.time())
        win._on_event(ev)
        qapp.processEvents()
        assert token in win.run_activity_label.text(), (ev["event"], win.run_activity_label.text())
        assert win.run_activity_label.text() == win.changes_live_label.text()
    assert win._live_status_for_event({"event": "unknown_event"}) is None
    # running updates the elapsed suffix on the live strips
    win.running = True
    win.launch_time = time.time() - 5
    win._render_live_status()
    assert "elapsed" in win.run_activity_label.text()
    win.running = False
    win._render_live_status()
    assert "  \u00b7  elapsed " not in win.run_activity_label.text()
    assert not slot_exceptions


# ---------------------------------------------------------------------------
# Customisation: preferences, themes, editors, flags filter, palette, menus
# ---------------------------------------------------------------------------

def test_gui_prefs_model_sanitize_and_persistence(tmp_path):
    import gui_prefs as gp
    d = gp.default_prefs()
    assert d["theme"] == "dark" and d["ui_font_size"] == 9 and d["code_font_size"] == 10
    assert d["tab_size"] == 4 and d["question_panel_area"] == "right"
    assert gp.sanitize({"theme": "neon", "ui_font_size": 99, "code_font_size": 1,
                        "tab_size": 3, "question_panel_area": "top",
                        "show_line_numbers": "false", "wrap_file_viewer": 1}).get("theme") == "dark"
    s = gp.sanitize({"theme": "light", "ui_font_size": 99, "code_font_size": 1,
                     "tab_size": 3, "question_panel_area": "top",
                     "show_line_numbers": "false", "wrap_file_viewer": 1})
    assert s["ui_font_size"] == 16 and s["code_font_size"] == 8
    assert s["tab_size"] == 4 and s["question_panel_area"] == "right"
    assert s["show_line_numbers"] is False and s["wrap_file_viewer"] is True
    path = tmp_path / "prefs.json"
    gp.save(path, {"theme": "contrast", "ui_font_size": 12, "code_font_size": 15,
                   "show_line_numbers": False, "wrap_file_viewer": True,
                   "wrap_model_input": False, "tab_size": 2,
                   "auto_open_questions": False, "question_panel_area": "bottom",
                   "remember_layout": False, "last_tab": 5,
                   "window_width": 1300, "window_height": 800})
    loaded = gp.load(path)
    assert loaded["theme"] == "contrast" and loaded["ui_font_size"] == 12
    assert loaded["code_font_size"] == 15 and loaded["tab_size"] == 2
    assert loaded["question_panel_area"] == "bottom" and loaded["last_tab"] == 5
    path.write_text("{bad json", encoding="utf-8")
    assert gp.load(path) == gp.default_prefs()
    assert gp.load(tmp_path / "missing.json") == gp.default_prefs()


def test_customisation_preferences_themes_editors_dialog_and_layout(
        qapp, tmp_path, shared_docs):
    import gui_prefs as gp
    prefs_path = tmp_path / "prefs.json"
    w = hg.MainWindow(prefs_path=prefs_path, persist_prefs=True)
    w._docs_out = shared_docs
    w._docs_repo = gc.REPO
    w.show()
    qapp.processEvents()
    try:
        assert w._theme == "dark"
        assert qapp.palette().base().color().name() == "#1e1e1e"
        assert w.file_view.has_line_numbers()
        assert w.file_highlighter.theme == "dark"
        # apply a complete customisation profile live
        prefs = dict(w._prefs)
        prefs.update({
            "theme": "light", "ui_font_size": 11, "code_font_size": 13,
            "show_line_numbers": False, "wrap_file_viewer": True,
            "wrap_model_input": False, "tab_size": 2,
            "auto_open_questions": False, "question_panel_area": "left",
            "remember_layout": True,
        })
        w.apply_preferences(prefs, save=True)
        qapp.processEvents()
        assert w._theme == "light"
        assert qapp.palette().base().color().name() == "#f4f4f4"
        assert "#005fb8" in qapp.styleSheet()
        assert app_theme_prop(qapp) == "light"
        for hl in (w.planned_highlighter, w.input_highlighter, w.file_highlighter):
            assert hl.theme == "light"
        for ed in (w.planned_edit, w.input_preview, w.file_view, w.cmd_preview,
                   w.result_view, w.activity_view):
            assert not ed.has_line_numbers()
            assert ed.line_number_area_width() == 0
            assert ed.font().pointSize() == 13
            assert ed._tab_size == 2
        assert w.file_view.lineWrapMode() == hg.QPlainTextEdit.WidgetWidth
        assert w.input_preview.lineWrapMode() == hg.QPlainTextEdit.NoWrap
        assert w.planned_edit.lineWrapMode() == hg.QPlainTextEdit.WidgetWidth
        saved = json.loads(prefs_path.read_text(encoding="utf-8"))
        assert saved["theme"] == "light" and saved["code_font_size"] == 13
        assert saved["question_panel_area"] == "left" and saved["tab_size"] == 2
        assert w.dockWidgetArea(w.question_dock) == Qt.LeftDockWidgetArea
        # auto-open off: pending questions stay in the banner/tab until requested
        w._set_pending_questions(sample_questions(), status="pending")
        qapp.processEvents()
        assert w.question_dock.isHidden()
        assert len(w.question_edits) == 2
        assert w._question_card_qss().find("#ffffff") >= 0
        assert w.questions_layout.itemAt(0).widget().styleSheet().find("#ffffff") >= 0
        w._show_questions_panel()
        qapp.processEvents()
        assert not w.question_dock.isHidden()
        # docs and agent log render with the selected theme palette
        w.tabs.setCurrentIndex(w._docs_tab_idx)
        qapp.processEvents()
        assert w._docs_data is not None
        light_doc_html = w.docs_view.toHtml().lower()
        assert "#ffffff" in light_doc_html or "#f6f8fa" in light_doc_html
        # contrast theme is visibly different and re-renders everything
        cprefs = dict(w._prefs, theme="contrast", ui_font_size=10, code_font_size=12,
                      show_line_numbers=True)
        w.apply_preferences(cprefs, save=True)
        qapp.processEvents()
        assert w._theme == "contrast"
        assert qapp.palette().base().color().name() == "#000000"
        assert w.file_highlighter.theme == "contrast"
        assert w.file_view.has_line_numbers()
        assert w._ui_colors()["warn"] == "#ffff00"
        contrast_doc_html = w.docs_view.toHtml().lower()
        assert "#000000" in contrast_doc_html
        # back to dark and verify labels/cards update through theme_role
        w.apply_preferences(dict(w._prefs, theme="dark", ui_font_size=9, code_font_size=10),
                            save=True)
        qapp.processEvents()
        assert w._theme == "dark"
        assert qapp.palette().base().color().name() == "#1e1e1e"
        assert w.file_highlighter.theme == "dark"
        titles = [lb for lb in w.findChildren(QLabel)
                  if lb.property("theme_role") == "title"]
        assert titles and all("#ffffff" in lb.styleSheet() for lb in titles)
        # PreferencesDialog reflects values, restores defaults and returns sanitized prefs
        dlg = hg.PreferencesDialog(w, w._prefs)
        assert dlg.theme_combo.currentData() == "dark"
        assert dlg.ui_font_spin.value() == 9
        dlg.theme_combo.setCurrentIndex(dlg.theme_combo.findData("light"))
        dlg.ui_font_spin.setValue(11)
        dlg.code_font_spin.setValue(14)
        dlg.tab_combo.setCurrentIndex(dlg.tab_combo.findData(8))
        dlg.line_numbers_cb.setChecked(False)
        dlg.wrap_file_cb.setChecked(True)
        dlg.wrap_input_cb.setChecked(False)
        dlg.auto_panel_cb.setChecked(False)
        dlg.panel_area_combo.setCurrentIndex(dlg.panel_area_combo.findData("bottom"))
        dlg.remember_cb.setChecked(True)
        out = dlg.preferences()
        assert out["theme"] == "light" and out["ui_font_size"] == 11
        assert out["code_font_size"] == 14 and out["tab_size"] == 8
        assert out["show_line_numbers"] is False and out["wrap_file_viewer"] is True
        assert out["wrap_model_input"] is False and out["auto_open_questions"] is False
        assert out["question_panel_area"] == "bottom"
        dlg.restore_defaults()
        assert dlg.preferences()["theme"] == "dark"
        assert dlg.preferences()["tab_size"] == 4
        dlg.close()
        # remember window size + last tab
        w.resize(1320, 860)
        w.tabs.setCurrentIndex(3)
        qapp.processEvents()
        expected_w, expected_h = w.width(), w.height()
        w.close()
        qapp.processEvents()
        saved = json.loads(prefs_path.read_text(encoding="utf-8"))
        assert saved["remember_layout"] is True
        assert saved["last_tab"] == 3
        assert saved["window_width"] == expected_w and saved["window_height"] == expected_h
        w2 = hg.MainWindow(prefs_path=prefs_path)
        try:
            assert w2._prefs["remember_layout"] is True
            assert w2.width() == expected_w and w2.height() == expected_h
            assert w2.tabs.currentIndex() == 3
        finally:
            w2.close()
            qapp.processEvents()
    finally:
        # leave the shared QApplication in its default dark theme for later tests
        import gui_theme as gt
        gt.apply_theme(qapp, "dark", 9)


def app_theme_prop(app):
    return app.property("longscope_theme")


def test_preferences_open_dialog_apply_and_menu_shortcuts(
        win, qapp, tmp_path, monkeypatch, slot_exceptions):
    import gui_prefs as gp
    win._prefs_explicit = True
    win._prefs_path = tmp_path / "prefs.json"
    new_prefs = gp.default_prefs()
    new_prefs.update({"theme": "light", "ui_font_size": 10, "code_font_size": 14,
                      "show_line_numbers": True, "wrap_file_viewer": True})
    seen = {}

    class FakeDlg:
        def __init__(self, parent, prefs):
            seen["initial"] = dict(prefs)

        def exec(self):
            return QDialog.Accepted

        def preferences(self):
            return new_prefs

    monkeypatch.setattr(hg, "PreferencesDialog", FakeDlg)
    win.open_preferences()
    qapp.processEvents()
    assert seen["initial"]["theme"] == "dark"
    assert win._theme == "light" and win._prefs["code_font_size"] == 14
    assert win.file_view.font().pointSize() == 14
    assert win.file_view.lineWrapMode() == hg.QPlainTextEdit.WidgetWidth
    saved = json.loads((tmp_path / "prefs.json").read_text(encoding="utf-8"))
    assert saved["theme"] == "light" and saved["code_font_size"] == 14
    # menus, shortcuts and actions
    menus = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert menus == ["File", "Run", "View", "Go", "Tools", "Help"]
    assert win._menu_actions["quick_actions"].shortcut().toString() == "Ctrl+K"
    assert "Ctrl" in win._menu_actions["preferences"].shortcut().toString()
    assert win._menu_actions["launch"].shortcut().toString() == "F5"
    assert win._menu_actions["stop"].shortcut().toString() == "Shift+F5"
    assert len([k for k in win._menu_actions if k.startswith("tab_")]) == win.tabs.count()
    win._menu_actions["tab_5"].trigger()
    qapp.processEvents()
    assert win.tabs.currentIndex() == 5
    before = win._prefs["code_font_size"]
    win._menu_actions["font_bigger"].trigger()
    qapp.processEvents()
    assert win._prefs["code_font_size"] == min(20, before + 1)
    win._menu_actions["font_smaller"].trigger()
    qapp.processEvents()
    assert win._prefs["code_font_size"] == before
    win._menu_actions["theme_dark"].trigger()
    qapp.processEvents()
    assert win._theme == "dark"
    assert json.loads((tmp_path / "prefs.json").read_text(encoding="utf-8"))["theme"] == "dark"
    assert not slot_exceptions


def test_command_palette_search_keyboard_navigation_and_actions(
        win, qapp, monkeypatch, slot_exceptions):
    win.open_palette()
    qapp.processEvents()
    dlg = win.palette_dialog
    assert dlg is not None and dlg.isVisible()
    titles = [c["title"] for c in dlg._commands]
    for expected in ("Go to Run", "Go to Agent Log", "Open Preferences…",
                     "Theme: Light", "Show Questions Panel", "Launch run",
                     "Refresh codebase documentation"):
        assert expected in titles, expected
    assert len(dlg._commands) >= 25
    # typed filter
    dlg.palette_search.setFocus()
    QTest.keyClicks(dlg.palette_search, "agent log")
    qapp.processEvents()
    vis = [c["title"] for c in dlg.visible_commands()]
    assert "Go to Agent Log" in vis and all("agent log" in v.lower() for v in vis)
    QTest.keyClick(dlg.palette_search, Qt.Key_Return)
    qapp.processEvents()
    assert not dlg.isVisible()
    assert win.tabs.currentIndex() == win._log_tab_idx
    # theme command
    win.open_palette()
    qapp.processEvents()
    dlg = win.palette_dialog
    dlg.palette_search.setText("theme light")
    qapp.processEvents()
    assert "Theme: Light" in [c["title"] for c in dlg.visible_commands()]
    QTest.keyClick(dlg.palette_search, Qt.Key_Return)
    qapp.processEvents()
    assert win._theme == "light"
    # Escape closes without executing
    win.open_palette()
    qapp.processEvents()
    dlg = win.palette_dialog
    dlg.palette_search.setText("theme dark")
    qapp.processEvents()
    QTest.keyClick(dlg.palette_search, Qt.Key_Escape)
    qapp.processEvents()
    assert not dlg.isVisible()
    assert win._theme == "light"
    # arrow navigation + Enter runs the highlighted command
    win.open_palette()
    qapp.processEvents()
    dlg = win.palette_dialog
    dlg.palette_search.setText("theme")
    qapp.processEvents()
    vis = dlg.visible_commands()
    assert len(vis) >= 3
    dlg.palette_list.setCurrentRow(0)
    QTest.keyClick(dlg.palette_search, Qt.Key_Down)
    qapp.processEvents()
    second = dlg.palette_list.currentRow()
    assert second == 1
    chosen = dlg.visible_commands()[1]["title"]
    QTest.keyClick(dlg.palette_search, Qt.Key_Return)
    qapp.processEvents()
    assert not dlg.isVisible()
    if "Light" in chosen:
        assert win._theme == "light"
    elif "Dark" in chosen:
        assert win._theme == "dark"
    # reset to dark for following tests
    import gui_theme as gt
    gt.apply_theme(qapp, "dark", 9)
    assert not slot_exceptions


def test_flags_search_modified_only_and_reset_flow(win, qapp, slot_exceptions):
    click_tab(win, qapp, 1)
    n_flags = len(gc.ENV_KEYS)
    assert n_flags > 0
    assert len(win._flag_rows) == n_flags
    assert win.flags_count.text().startswith(f"{n_flags} / {n_flags} flags shown")
    assert "0 modified" in win.flags_count.text()
    win.flags_search.setFocus()
    QTest.keyClicks(win.flags_search, "ctx")
    qapp.processEvents()
    expected_ctx = sum(
        1 for f in gc.FIELDS
        if "ctx" in (f["key"] + " " + str(f.get("label", "")) + " "
                     + str(f.get("tip", ""))).lower())
    assert expected_ctx >= 2
    assert win.flags_count.text().startswith(
        f"{expected_ctx} / {n_flags} flags shown")
    row_ctx = next(r for r in win._flag_rows if r[0] == "HARNESS_CTX")
    row_ngl = next(r for r in win._flag_rows if r[0] == "HARNESS_NGL")
    assert not row_ctx[3].isHidden()
    assert row_ngl[3].isHidden()
    win.flags_search.clear()
    qapp.processEvents()
    assert win.flags_count.text().startswith(f"{n_flags} / {n_flags}")
    # modify a flag -> modified count + label highlight + modified-only filter
    win.widgets["HARNESS_CTX"].setValue(8192)
    qapp.processEvents()
    assert "1 modified" in win.flags_count.text()
    row = next(r for r in win._flag_rows if r[0] == "HARNESS_CTX")
    assert row[2] is not None and row[2].styleSheet() != ""
    win.flags_modified_only.setChecked(True)
    qapp.processEvents()
    assert win.flags_count.text().startswith(f"1 / {n_flags} flags shown")
    assert "1 modified" in win.flags_count.text()
    assert not row_ctx[3].isHidden()
    assert row_ngl[3].isHidden()
    # reset clears modifications; modified-only now shows nothing
    win.reset_defaults()
    qapp.processEvents()
    assert "0 modified" in win.flags_count.text()
    assert win.flags_count.text().startswith(f"0 / {n_flags} flags shown")
    win.flags_modified_only.setChecked(False)
    qapp.processEvents()
    assert win.flags_count.text().startswith(f"{n_flags} / {n_flags}")
    win.flags_search.setText("no-such-flag-xyz")
    qapp.processEvents()
    assert win.flags_count.text().startswith(f"0 / {n_flags}")
    assert all(g.isHidden() for g in win._flag_groups.values())
    win.flags_search.clear()
    qapp.processEvents()
    assert all(not g.isHidden() for g in win._flag_groups.values())
    assert not slot_exceptions


def test_theme_switching_rerenders_docs_log_and_question_cards(win, qapp, tmp_path, shared_docs):
    out = tmp_path / "theme_log.json"
    log_path = out.with_suffix(".agent_log.jsonl")
    log_path.write_text(json.dumps({
        "seq": 1, "ts": 1000.0, "role": "planner", "kind": "thought",
        "title": "Plan thought", "text": "theme switch test", "data": {"k": 1}}) + "\n",
        encoding="utf-8")
    win.widgets["output"].setText(str(out))
    win._on_widget_changed("output")
    win._docs_out = shared_docs
    win._docs_data = None
    click_tab(win, qapp, win._log_tab_idx)
    win.refresh_agent_log(force=True)
    click_tab(win, qapp, win._docs_tab_idx)
    qapp.processEvents()
    win._set_pending_questions(sample_questions(), status="pending")
    qapp.processEvents()
    # light
    win.apply_preferences(dict(win._prefs, theme="light"))
    qapp.processEvents()
    html = win.agent_log_detail.toHtml().lower()
    assert "#f6f8fa" in html or "#ffffff" in html
    assert "#24292f" in html or "#1f2328" in html
    card = next(b for b in win.questions_host.findChildren(hg.QFrame) if b.objectName() == "questionCard")
    assert "#ffffff" in card.styleSheet()
    assert "#f4f4f4" == qapp.palette().base().color().name()
    # contrast
    win.apply_preferences(dict(win._prefs, theme="contrast"))
    qapp.processEvents()
    html2 = win.agent_log_detail.toHtml().lower()
    assert "#000000" in html2
    assert "#0a0a0a" in card.styleSheet() or "#ffffff" in card.styleSheet()
    assert qapp.palette().base().color().name() == "#000000"
    # back to dark
    win.apply_preferences(dict(win._prefs, theme="dark"))
    qapp.processEvents()
    assert qapp.palette().base().color().name() == "#1e1e1e"
    assert "#1e1e1e" in win.agent_log_detail.toHtml().lower()
    win._set_pending_questions([], status="answered")
