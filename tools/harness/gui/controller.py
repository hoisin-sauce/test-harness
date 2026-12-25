"""Headless GUI controller/service layer.

Pure data-in/data-out and process/service helpers used by the Qt widgets in
``harness_gui.py`` / ``harness.gui.widgets``. No Qt imports live here, so the
logic is unit-testable without PySide6 and the UI calls the harness runner CLI
API (via :mod:`gui_config` / :mod:`harness.gui.config`) instead of embedding
orchestration details.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Config / runner command service
# ---------------------------------------------------------------------------
def build_launch_plan(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Coerce GUI config and return args, wrapped command, preview and env."""
    import gui_config as gc

    cfg = gc.coerce_config(config or {})
    return {
        "config": cfg,
        "args": gc.args_for(cfg),
        "command": gc.launch_command(cfg),
        "preview": gc.preview_command(cfg),
        "env": gc.env_for(cfg),
    }


def prepare_launch(config: dict[str, Any]) -> dict[str, Any]:
    """Persist planned changes, resolve output path, clear stale live answers.

    Returns ``{"ok": True, "out_path": Path}`` or an error dict on OSError so
    the UI can display its own warning dialog.
    """
    import gui_config as gc

    cfg = config
    if str(cfg.get("planned_changes") or "").strip():
        try:
            gc.save_planned_changes(cfg)
        except OSError as exc:
            return {"ok": False, "error": f"Could not save planned changes: {exc}"}
    out_path = gc._resolve(cfg, cfg.get("output") or "results/gui_run.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg.get("live_wait", True):
        try:
            lp = gc.live_answers_path(cfg)
            if lp.exists():
                lp.unlink()
        except OSError:
            pass
    return {"ok": True, "out_path": out_path}


def submit_gpuq(config: dict[str, Any]) -> dict[str, Any]:
    """Submit the configured run through gpuq; extract job-XXXXXXXX id."""
    import gui_config as gc

    cmd = gc.launch_command(config)
    try:
        proc = subprocess.run(cmd, cwd=str(gc.ROOT), capture_output=True,
                              text=True, timeout=60)
    except Exception as exc:
        return {"ok": False, "error": f"gpuq submit failed: {exc}"}
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = None
    m = re.search(r"job-[0-9a-f]+", out)
    if not m:
        return {"ok": False, "error": f"gpuq submit error: {out.strip()[:300]}"}
    return {"ok": True, "job_id": m.group(0), "output": out}


def launch_direct(config: dict[str, Any], out_path: str | Path, *,
                  timestamp: float | None = None) -> dict[str, Any]:
    """Start a direct subprocess run with its own log file."""
    import gui_config as gc

    out_path = Path(out_path)
    log_dir = gc.ROOT / "buildchain" / "gui_runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    direct_log_path = log_dir / f"{out_path.stem}-{int(time.time() if timestamp is None else timestamp)}.log"
    env = dict(os.environ)
    env.update(gc.env_for(config))
    fh = open(direct_log_path, "w", encoding="utf-8", errors="replace")
    try:
        proc = subprocess.Popen(
            gc.args_for(config), cwd=str(gc.ROOT), stdout=fh,
            stderr=subprocess.STDOUT, env=env,
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP
                           if os.name == "nt" else 0))
    except Exception as exc:
        return {"ok": False, "error": f"launch failed: {exc}",
                "log_path": direct_log_path}
    finally:
        fh.close()
    return {"ok": True, "proc": proc, "log_path": direct_log_path,
            "pid": proc.pid}


def cancel_run(config: dict[str, Any], job_id: str | None, run_proc) -> list[str]:
    """Cancel a gpuq job or kill a direct process tree; return activity messages."""
    import gui_config as gc

    messages: list[str] = []
    if job_id:
        try:
            subprocess.run([str(config.get("gpuq_cmd") or gc.GPUQ), "cancel", job_id],
                           capture_output=True, text=True, timeout=30)
            messages.append(f"cancel requested for {job_id}")
        except Exception as exc:
            messages.append(f"cancel failed: {exc}")
    elif run_proc is not None:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(run_proc.pid)],
                               capture_output=True, timeout=30)
            else:
                run_proc.terminate()
            messages.append("killed direct process tree")
        except Exception as exc:
            messages.append(f"stop failed: {exc}")
    return messages


def fetch_api_job(job_id: str, timeout: float = 3.0) -> dict[str, Any] | None:
    """Query the local gpuq job API; return None on any transport/parse error."""
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:8765/api/jobs/{job_id}", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def find_workspace(task: str, launch_time: float | None,
                   root: str | Path | None = None) -> Path | None:
    """Find the newest run workspace matching a launched task after launch_time."""
    import gui_config as gc

    base = Path(root) if root is not None else gc.ROOT
    runs = base / "agent" / "runs"
    if not runs.exists() or launch_time is None:
        return None
    prefix = f"ls{task}-"
    best: Path | None = None
    best_t = 0.0
    for p in runs.iterdir():
        if not p.is_dir() or not p.name.startswith(prefix):
            continue
        if "-gate-" in p.name or p.name.endswith("-base") or p.name.endswith("-mm"):
            continue
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if m >= launch_time - 5 and m >= best_t:
            best, best_t = p, m
    return best


def gate_log_tail(workspace: Path | None) -> tuple[str, list[str], int] | None:
    """Return (filename, last 8 lines, total_line_count) for a workspace gate log."""
    if workspace is None:
        return None
    best = None
    for name in (".gate-phase.log", ".gate-final.log"):
        p = workspace / name
        if p.exists():
            try:
                if best is None or p.stat().st_mtime >= best.stat().st_mtime:
                    best = p
            except OSError:
                pass
    if best is None:
        return None
    try:
        lines = best.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return None
    return best.name, lines[-8:], len(lines)


def run_log_tail(log_path: str | Path | None) -> str:
    """Return a compact tail (last two non-empty lines joined) of a run log."""
    if not log_path:
        return ""
    p = Path(log_path)
    if not p.exists():
        return ""
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return " | ".join(lines[-2:]) if lines else ""


# ---------------------------------------------------------------------------
# Preview / diff / result / event / agent-log formatting services
# ---------------------------------------------------------------------------
def build_input_preview(config: dict[str, Any] | None = None,
                        view: str | None = None,
                        repo: str | Path | None = None,
                        task_dir: str | Path | None = None) -> dict[str, Any]:
    """Headless model input preview for the selected GUI config."""
    import gui_config as gc

    cfg = gc.coerce_config(config or {})
    return gc.build_input_preview(
        cfg, view=view,
        repo=Path(repo) if repo is not None else None,
        task_dir=Path(task_dir) if task_dir is not None else None)


def summarize_result(out_path: str | Path) -> dict[str, Any] | None:
    """Load and summarise a run result JSON file without any Qt dependency."""
    import gui_config as gc

    return gc.summarize_run_result(out_path)


def changed_files(ws: str | Path | None, task_dir: str | Path,
                  baseline_repo: str | Path | None = None) -> list[dict[str, Any]]:
    """List changed files for a workspace via the headless config service."""
    import gui_config as gc

    return gc.discover_changed_files(
        Path(ws) if ws is not None else None, Path(task_dir),
        baseline_repo=Path(baseline_repo) if baseline_repo is not None else None)


def file_diff(ws: str | Path | None, task_dir: str | Path, rel: str,
              baseline_repo: str | Path | None = None) -> dict[str, Any]:
    """Compute a unified diff for one changed file."""
    import gui_config as gc

    return gc.compute_diff(
        Path(ws) if ws is not None else None, Path(task_dir), rel,
        baseline_repo=Path(baseline_repo) if baseline_repo is not None else None)


def answers_for_questions(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Build an empty answers template for pending clarification questions."""
    import gui_config as gc

    return gc.answers_template(questions)


def diff_html(diff_text: str | None) -> str:
    """Render a unified diff as the GUI's coloured HTML block."""
    import html as _html

    parts = ['<pre style="font-family:Consolas,monospace; font-size:10pt; margin:0; '
             'color:#d4d4d4; background-color:#1e1e1e;">']
    for line in (diff_text or "(no textual diff)").splitlines():
        esc = _html.escape(line)
        if line.startswith("+++") or line.startswith("---"):
            parts.append(f'<span style="color:#8b949e;font-weight:bold;">{esc}</span>')
        elif line.startswith("@@"):
            parts.append(f'<span style="color:#7dcfff;background-color:#1b2a3a;">{esc}</span>')
        elif line.startswith("+"):
            parts.append(f'<span style="color:#b5f4c0;background-color:#1f3b24;">{esc}</span>')
        elif line.startswith("-"):
            parts.append(f'<span style="color:#ffb4b4;background-color:#4a1f1f;">{esc}</span>')
        else:
            parts.append(esc)
        parts.append("\n")
    parts.append("</pre>")
    return "".join(parts)


def format_result_text(s: dict[str, Any]) -> str:
    """Human-readable summary text for the result pane."""
    lines = [
        f"OUTCOME: {s.get('outcome')}   ok={s.get('ok')}   elapsed={s.get('elapsed_s')}s",
        f"reasons: {'; '.join(s.get('reasons') or [])}",
        f"task={s.get('task')} mode={s.get('mode')} protocol={s.get('protocol')}",
        f"gates: visible={s.get('visible_exit')} hidden={s.get('hidden_exit')}",
        f"oracle: ok={s.get('oracle_ok')} counts={s.get('oracle_counts')}",
        f"corpus: ok={s.get('corpus_ok')} regressions={s.get('corpus_regressions')}",
        f"integrity: ok={s.get('integrity_ok')} tamper={s.get('integrity_tamper')}",
        f"design: status={s.get('design_status')} rounds={s.get('design_rounds')} "
        f"elapsed={s.get('design_elapsed_s')}s reqs={s.get('design_requirements')} "
        f"tests={s.get('design_tests')} phases={s.get('design_phases')}",
        f"design clarifications used: {len(s.get('clarifications') or [])}",
    ]
    for ph in s.get("phases") or []:
        lines.append(
            f"  phase {ph.get('phase')}: gate={ph.get('gate_exit')} oracle_ok={ph.get('oracle_ok')} "
            f"applied={ph.get('applied')} rejected={ph.get('rejected')}")
    lines += [
        f"repairs: calls={s.get('repair_calls')} applied={s.get('repair_applied')} "
        f"rejected={s.get('repair_rejected')}",
        f"agent tests: kept={s.get('agent_tests_kept')}/{s.get('agent_tests')}",
        f"mutation: killed={s['mutation']['killed']}/{s['mutation']['total']} "
        f"survived={s['mutation']['survived']} uncovered={s['mutation']['uncovered']}",
    ]
    qs = s.get("questions") or []
    if qs:
        lines.append(f"\nPENDING CLARIFICATION QUESTIONS ({len(qs)}):")
        for q in qs:
            lines.append(f"  {q.get('id')}: {q.get('text') or q.get('question')}")
            if q.get("options"):
                lines.append(f"      options: {' | '.join(q['options'])}")
            if q.get("why"):
                lines.append(f"      why: {q['why']}")
        lines.append("Use 'Fill answers\u2026' or the Alignment Questions tab to answer.")
    if s.get("questions_file"):
        lines.append(f"questions file: {s['questions_file']}")
    return "\n".join(lines)


def live_status_for_event(ev: dict[str, Any]) -> str | None:
    """Map a harness event JSON object to the GUI live-status strip text."""
    t = ev.get("event")
    if t == "run_start":
        return (f"Starting run \u00b7 task {ev.get('task')} \u00b7 mode {ev.get('mode')} "
                f"\u00b7 protocol {ev.get('protocol')} \u00b7 planner {ev.get('planner', 'model')}")
    if t == "plan":
        return f"Plan ready \u00b7 {len(ev.get('phases') or [])} phase(s) \u00b7 {ev.get('source', '')}"
    if t == "design_start":
        return (f"Designing requirements \u2192 tests \u2192 phases "
                f"({ev.get('clarifications', 0)} clarification(s))")
    if t == "design_stage":
        status = "\u2713" if ev.get("ok") else "\u2717"
        return f"Design stage {ev.get('stage')} {status} \u00b7 {ev.get('count', 0)} item(s)"
    if t == "alignment":
        return (f"Design supervisor: {ev.get('verdict')} \u00b7 {ev.get('issues', 0)} issue(s), "
                f"{ev.get('questions', 0)} question(s)")
    if t == "clarifications":
        return f"Using {len(ev.get('items') or [])} resolved clarification(s)"
    if t == "questions":
        return (f"Waiting for your answers: {ev.get('count', 0)} question(s) "
                f"\u2014 open Alignment Questions")
    if t == "alignment_wait":
        return f"Model paused waiting for live answers (timeout {ev.get('timeout_s', 0)}s)"
    if t == "alignment_answers":
        return f"Live answers received \u00b7 resuming design ({ev.get('ids')})"
    if t == "alignment_wait_timeout":
        return "Live answer wait timed out"
    if t == "survey_unknowns":
        unk = ev.get("unknowns") or []
        return (f"Phase {ev.get('phase')} executor survey \u00b7 {len(unk)} question(s)"
                + (": " + " | ".join(str(u) for u in unk[:2]) if unk else ""))
    if t == "phase_start":
        return f"Phase {ev.get('phase')} started \u00b7 {ev.get('goal')}"
    if t == "phase_plan":
        return (f"Phase {ev.get('phase')} planner directives ready "
                f"\u00b7 {len(ev.get('directives') or [])} directive(s)")
    if t == "edits":
        return (f"Phase {ev.get('phase')} edits applied={len(ev.get('applied') or [])} "
                f"rejected={len(ev.get('rejected') or [])}")
    if t == "agent_test":
        r = ev.get("result") or {}
        return (f"Phase {ev.get('phase')} agent test \u00b7 written={r.get('written')} "
                f"passed={r.get('passed_now')} discarded={r.get('discarded')}")
    if t == "phase_gate":
        return f"Phase {ev.get('phase')} visible gate exit={ev.get('exit')}"
    if t == "phase_oracle":
        return (f"Phase {ev.get('phase')} oracle "
                f"{'passed' if ev.get('ok') else 'failed'} "
                f"\u00b7 invariant failures={len(ev.get('invariant_failures') or [])}")
    if t == "repair":
        return (f"Phase {ev.get('phase')} repair attempt {ev.get('attempt')} "
                f"\u00b7 applied={ev.get('applied')} rejected={ev.get('rejected')} "
                f"gate={ev.get('gate_exit')}")
    if t == "design_result":
        return (f"Design finished: {ev.get('status')} \u00b7 {ev.get('requirements')} requirements, "
                f"{ev.get('tests')} tests, {ev.get('phases')} phases")
    if t == "phase_end":
        return (f"Phase {ev.get('phase')} finished \u00b7 gate={ev.get('gate_exit')} "
                f"oracle_ok={ev.get('oracle_ok')}")
    if t == "run_end":
        return (f"Run finished \u00b7 outcome={ev.get('outcome')} \u00b7 ok={ev.get('ok')} "
                f"\u00b7 elapsed={ev.get('elapsed_s')}s")
    return None


def event_feed_line(ev: dict[str, Any], ts: str | None = None) -> str | None:
    """Format one alignment-feed line for a harness event (None if unhandled)."""
    if ts is None:
        ts = time.strftime("%H:%M:%S", time.localtime(
            float(ev.get("ts") or time.time())))
    t = ev.get("event")
    line = None
    if t == "run_start":
        line = (f"run start task={ev.get('task')} mode={ev.get('mode')} "
                f"protocol={ev.get('protocol')} planned_changes={ev.get('planned_changes_chars')} chars")
    elif t == "design_start":
        line = f"design start (clarifications {ev.get('clarifications')}, planned_changes={ev.get('planned_changes_chars')} chars)"
    elif t == "design_stage":
        line = f"design stage {ev.get('stage')}: ok={ev.get('ok')} count={ev.get('count')}"
    elif t == "alignment":
        line = (f"alignment verdict={ev.get('verdict')} issues={ev.get('issues')} "
                f"questions={ev.get('questions')} dropped={ev.get('dropped')}")
    elif t == "questions":
        qs = ev.get("questions") or []
        if qs:
            line = "QUESTIONS (" + str(ev.get("status")) + "): " + " | ".join(
                f"{q.get('id')}: {q.get('text')}" for q in qs[:4])
        else:
            line = f"questions: {ev.get('status')}"
    elif t == "clarifications":
        line = f"clarifications supplied: {len(ev.get('items') or [])}"
    elif t == "alignment_wait":
        line = f"waiting for live answers up to {float(ev.get('timeout_s') or 0):.0f}s -> {ev.get('file')}"
    elif t == "alignment_answers":
        line = f"live answers received: {ev.get('ids')}"
    elif t == "alignment_wait_timeout":
        line = "live wait timed out; design will stop with questions pending"
    elif t == "survey_unknowns":
        unk = ev.get("unknowns") or []
        line = "phase %s survey questions: %s" % (
            ev.get("phase"), " | ".join(unk) if unk else "(none)")
    elif t == "phase_plan":
        line = f"phase {ev.get('phase')} plan directives: {len(ev.get('directives') or [])}"
    elif t == "phase_start":
        line = f"phase {ev.get('phase')} start: {ev.get('goal')}"
    elif t == "edits":
        line = (f"phase {ev.get('phase')} edits applied={len(ev.get('applied') or [])} "
                f"rejected={len(ev.get('rejected') or [])}")
    elif t == "agent_test":
        r = ev.get("result") or {}
        line = (f"phase {ev.get('phase')} agent test: written={r.get('written')} "
                f"passed={r.get('passed_now')} discarded={r.get('discarded')} note={r.get('note')}")
    elif t == "phase_gate":
        line = f"phase {ev.get('phase')} gate exit={ev.get('exit')}"
    elif t == "phase_oracle":
        line = (f"phase {ev.get('phase')} oracle ok={ev.get('ok')} "
                f"invariant_failures={ev.get('invariant_failures')}")
    elif t == "repair":
        line = (f"phase {ev.get('phase')} repair #{ev.get('attempt')}: "
                f"applied={ev.get('applied')} rejected={ev.get('rejected')} gate={ev.get('gate_exit')}")
    elif t == "design_result":
        line = (f"design result: status={ev.get('status')} rounds={ev.get('rounds')} "
                f"reqs={ev.get('requirements')} tests={ev.get('tests')} phases={ev.get('phases')}")
    elif t == "phase_end":
        line = f"phase {ev.get('phase')} end gate={ev.get('gate_exit')} oracle_ok={ev.get('oracle_ok')}"
    elif t == "run_end":
        line = (f"RUN END outcome={ev.get('outcome')} ok={ev.get('ok')} "
                f"elapsed={ev.get('elapsed_s')}s")
    return f"[{ts}] {line}" if line else None


def filter_agent_log_entries(entries: list[dict[str, Any]],
                             query: str = "", role: str = "",
                             kind: str = "") -> list[dict[str, Any]]:
    """Filter agent-log entries by search words, role and kind."""
    words = [w for w in str(query or "").strip().lower().split() if w]
    out = []
    for e in entries:
        if role and str(e.get("role") or "") != role:
            continue
        if kind and str(e.get("kind") or "") != kind:
            continue
        if words:
            hay = " ".join([
                str(e.get("title") or ""), str(e.get("text") or ""),
                str(e.get("role") or ""), str(e.get("kind") or ""),
                str(e.get("phase") or ""),
                json.dumps(e.get("data") or {}, default=str),
            ]).lower()
            if not all(w in hay for w in words):
                continue
        out.append(e)
    return out
