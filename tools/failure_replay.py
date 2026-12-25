"""Offline replay of recorded harness gate failures.

A failure becomes a reusable JSON fixture (workspace files + phase targets +
optional preflight files).  Replaying a fixture runs the same generic preflight
import/reference fixers and the converging gate deterministic-fix loop used by
the two-agent harness, then asserts the phase gate turns green without calling
the model or needing a GPU.

Usage:
  python tools/failure_replay.py --all
  python tools/failure_replay.py --fixture tools/failure_fixtures/<name>.json
  python tools/failure_replay.py --workspace <failed-workspace> \
      --targets tests/test_visible.py --phase 1 [--result-out out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

DEFAULT_CORPUS = TOOLS / "failure_fixtures"


def classify_failure(text: str, *, preflight: bool = False) -> list[str]:
    """Classify failure evidence into generic harness-improvement categories."""
    raw = str(text or "")
    cats: list[str] = []
    if preflight and re.search(r"undefined name\(s\)", raw):
        cats.append("preflight_undefined_local_reference")
    if preflight and re.search(r"syntax error|compile failed", raw, re.I):
        cats.append("preflight_syntax")
    if re.search(r"cannot import name", raw):
        cats.append("import_name_mismatch")
    if re.search(r"has no attribute|hasattr|getattr\(|callable\(|isinstance\([^)]*dict", raw):
        cats.append("visible_api_contract")
    if re.search(r"duplicate (def|top-level assignment)", raw):
        cats.append("duplicate_definition")
    if re.search(r"NameError: name '.+' is not defined|is not defined", raw):
        cats.append("runtime_undefined_name")
    if re.search(r"GATE TIMEOUT|timed out|Timeout", raw, re.I):
        cats.append("gate_timeout")
    if not cats:
        cats.append("visible_test_failure")
    return cats


def _safe_rel(rel: str) -> Path:
    p = Path(str(rel).replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe fixture path: {rel!r}")
    return p


def write_fixture_files(ws: Path, fixture: dict) -> None:
    for rel, content in (fixture.get("files") or {}).items():
        target = ws / _safe_rel(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")


def _load_task_metadata(task_id: str | None) -> dict | None:
    if not task_id:
        return None
    for base in (ROOT / "buildchain" / "longscope", ROOT / "buildchain" / "gs_pending"):
        p = base / task_id / "task.json"
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return data if isinstance(data, dict) else None
    return None


def replay_workspace(ws: Path, targets: list[str], *,
                     phase: int | None = None,
                     preflight_files: list[str] | None = None,
                     hidden_targets: list[str] | None = None,
                     python: str | Path | None = None,
                     max_rounds: int = 4,
                     task: dict | None = None) -> dict:
    """Run preflight + converging gate repair on an already-prepared workspace.

    When ``hidden_targets`` are supplied (or ``task`` declares
    ``phase_hidden_tests`` for the active phase), held-out tests are executed
    after the visible gate converges; semantic failures keep ``ok`` false even
    when visible tests pass on synthesized contract stubs.
    """
    import longscope_task as lt
    import longscope_twoagent as ta

    # Offline replay exercises the deterministic repair pipeline; callers can
    # set allow_aggressive_fixers=False in fixture/task metadata to verify
    # default production opt-in behavior as well.
    task = dict(task) if isinstance(task, dict) else {}
    task.setdefault("allow_deterministic_fixers", True)
    task.setdefault("allow_aggressive_fixers", True)

    old_py = getattr(lt, "PY", None)
    if python:
        lt.PY = Path(python)
    try:
        ph = {"id": phase} if phase is not None else None
        preflight_records: list[dict] = []
        preflight_errors: list[str] = []
        pf_files = [str(x).replace("\\", "/").lstrip("/")
                    for x in (preflight_files or []) if str(x).strip()]
        if pf_files:
            pf = ta.ast_contract_preflight(ws, task, ph, applied=pf_files)
            preflight_errors = [str(e) for e in (pf.get("errors") or [])]
            preflight_records = list(ta.apply_preflight_import_fixes(
                ws, list(preflight_errors), phase=phase) or [])
            pf_after = ta.ast_contract_preflight(ws, task, ph, applied=pf_files)
            preflight_ok = bool(pf_after.get("ok"))
        else:
            preflight_ok = True
        gate = lt.run_phase_gate(ws, list(targets))
        initial_exit = gate.get("exit")
        initial_text = "\n".join(str(x) for x in (gate.get("tail") or []))
        if gate.get("failed_test_src"):
            initial_text += "\n" + str(gate.get("failed_test_src"))
        initial_classes = classify_failure("\n".join(preflight_errors),
                                           preflight=bool(preflight_errors))
        initial_classes += [c for c in classify_failure(initial_text)
                            if c not in initial_classes]
        if gate.get("exit", 0) != 0:
            fixed, gate = ta.converge_gate_deterministic_fixes(
                ws, gate, lambda w: lt.run_phase_gate(w, list(targets)),
                phase=phase, task=task, max_rounds=max_rounds)
        else:
            fixed = []
        hidden_records: list[dict] = []
        hidden_failed = False
        hidden_expected = False
        inline = [str(x) for x in (hidden_targets or []) if str(x).strip()]
        if gate.get("exit", 0) == 0 and inline:
            hg = lt.run_phase_gate(ws, inline)
            hidden_records.append(hg)
            if hg.get("exit", 0) != 0:
                hidden_failed = True
        if gate.get("exit", 0) == 0 and not inline and isinstance(task, dict) \
                and phase is not None and task.get("phase_hidden_tests"):
            hidden_expected = True
            hg = lt.run_phase_hidden_gate(ws, task, phase)
            if isinstance(hg, dict):
                hidden_records.append(hg)
                if hg.get("exit", 0) != 0:
                    hidden_failed = True
            else:
                hidden_failed = True
        hidden_skipped = bool(hidden_expected and not hidden_records)
        stubs = [f for f in fixed
                 if str(f.get("kind") or "").startswith("stub_")
                 or str(f.get("action") or "").startswith("synth_")]
        hidden_exit = 0
        for hg in hidden_records:
            if hg.get("exit", 0) != 0:
                hidden_exit = hg.get("exit")
                break
        return {
            "ok": bool(gate.get("exit", 0) == 0 and preflight_ok
                       and not hidden_failed),
            "phase": phase,
            "targets": list(targets),
            "hidden_targets": inline,
            "preflight_ok": preflight_ok,
            "preflight_fixes": preflight_records,
            "initial_failure_categories": initial_classes,
            "initial_gate_exit": initial_exit,
            "final_gate_exit": gate.get("exit"),
            "hidden_gate_exit": hidden_exit,
            "hidden_skipped": hidden_skipped,
            "hidden_tail": [ln for hg in hidden_records
                            for ln in (hg.get("tail") or [])][-12:],
            "deterministic_fixes": fixed,
            "synthetic_contract_stubs": stubs,
            "tail": gate.get("tail") or [],
        }
    finally:
        if old_py is not None:
            lt.PY = old_py


def replay_fixture(fixture: dict, *, python: str | Path | None = None,
                   max_rounds: int = 4,
                   out_dir: Path | None = None) -> dict:
    """Materialise a fixture in a temp workspace and replay it offline."""
    if out_dir is not None:
        ws = Path(out_dir)
        if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)
        ws.mkdir(parents=True, exist_ok=True)
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="failure-replay-")
        ws = Path(cleanup.name)
    try:
        write_fixture_files(ws, fixture)
        task = None
        if isinstance(fixture.get("task"), dict):
            task = fixture.get("task")
        elif fixture.get("task_id"):
            task = _load_task_metadata(fixture.get("task_id"))
        result = replay_workspace(
            ws,
            list(fixture.get("targets") or ["tests/"]),
            phase=fixture.get("phase"),
            preflight_files=list(fixture.get("preflight_files") or []),
            hidden_targets=list(fixture.get("hidden_targets") or []),
            python=python, max_rounds=max_rounds, task=task,
        )
        result["name"] = fixture.get("name") or "unnamed"
        return result
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def replay_journal_failure(journal_path: str | Path, *,
                           task_id: str | None = None,
                           stop_before: int | None = None,
                           stop_after: int | None = None,
                           targets: list[str] | None = None,
                           hidden_targets: list[str] | None = None,
                           phase: int | None = None,
                           preflight_files: list[str] | None = None,
                           python: str | Path | None = None,
                           out_dir: Path | None = None,
                           max_rounds: int = 4) -> dict:
    """Restore a recorded journal checkpoint and replay its failure offline."""
    import replay_journal as rj

    task = _load_task_metadata(task_id)
    if not targets:
        if isinstance(task, dict):
            ptests = task.get("phase_tests")
            if phase is not None and isinstance(task.get("phases"), list):
                for ph in task["phases"]:
                    if isinstance(ph, dict) and str(ph.get("id")) == str(phase):
                        ptests = ph.get("tests") or ptests
                        break
            if isinstance(ptests, list) and ptests:
                targets = [str(x) for x in ptests]
        if not targets:
            raise ValueError("journal replay requires --targets or --task-id with phase_tests")
    if out_dir is not None:
        dst = Path(out_dir)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="failure-journal-")
        dst = Path(cleanup.name) / "ws"
    try:
        rep = rj.replay(Path(journal_path), out_dir=dst,
                        stop_before=stop_before, stop_after=stop_after,
                        force=True)
        if not rep.get("ok"):
            return {"ok": False, "journal_replay": rep,
                    "error": "journal replay failed"}
        res = replay_workspace(
            Path(rep["out_dir"]), list(targets),
            phase=phase if phase is not None else (
                task.get("phases", [{}])[0].get("id")
                if isinstance(task, dict) and isinstance(task.get("phases"), list)
                and task.get("phases") else None),
            preflight_files=preflight_files,
            hidden_targets=hidden_targets,
            python=python, max_rounds=max_rounds,
            task=task)
        res["journal_replay"] = {k: rep.get(k) for k in (
            "ok", "actions_total", "actions_replayed", "stopped_at",
            "model_states", "errors")}
        return res
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def load_fixture(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise ValueError(f"invalid failure fixture: {path}")
    return data


def run_corpus(corpus_dir: Path | None = None, *,
               python: str | Path | None = None,
               max_rounds: int = 4) -> list[dict]:
    base = Path(corpus_dir or DEFAULT_CORPUS)
    results: list[dict] = []
    for path in sorted(base.glob("*.json")):
        fx = load_fixture(path)
        fx.setdefault("name", path.stem)
        res = replay_fixture(fx, python=python, max_rounds=max_rounds)
        res["fixture"] = path.name
        results.append(res)
    return results


def _workspace_replay(workspace: Path, targets: list[str], *,
                      phase: int | None = None,
                      preflight_files: list[str] | None = None,
                      hidden_targets: list[str] | None = None,
                      task_id: str | None = None,
                      python: str | Path | None = None,
                      out_dir: Path | None = None,
                      max_rounds: int = 4) -> dict:
    src = Path(workspace)
    if not src.is_dir():
        raise ValueError(f"workspace not found: {src}")
    task = _load_task_metadata(task_id)
    if out_dir is not None:
        dst = Path(out_dir)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst,
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        res = replay_workspace(dst, targets, phase=phase,
                               preflight_files=preflight_files,
                               hidden_targets=hidden_targets,
                               python=python, max_rounds=max_rounds, task=task)
        res["workspace"] = str(dst)
        return res
    with tempfile.TemporaryDirectory(prefix="failure-replay-ws-") as tmp:
        dst = Path(tmp) / "ws"
        shutil.copytree(src, dst,
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        res = replay_workspace(dst, targets, phase=phase,
                               preflight_files=preflight_files,
                               hidden_targets=hidden_targets,
                               python=python, max_rounds=max_rounds, task=task)
        res["workspace"] = str(dst)
        return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="replay every fixture in tools/failure_fixtures")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--fixture", action="append", default=[])
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--journal", default=None,
                    help="restore a journal checkpoint and replay its failure offline")
    ap.add_argument("--task-id", default=None)
    ap.add_argument("--stop-before", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--hidden-targets", nargs="*", default=None)
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--preflight-files", nargs="*", default=None)
    ap.add_argument("--python", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--result-out", default=None)
    ap.add_argument("--max-rounds", type=int, default=4)
    args = ap.parse_args(argv)
    tasks = 0
    results: list[dict] = []
    if args.all or args.fixture:
        if args.all:
            corpus = Path(args.corpus) if args.corpus else DEFAULT_CORPUS
            for r in run_corpus(corpus, python=args.python,
                                max_rounds=args.max_rounds):
                results.append(r)
                tasks += 1
        for fp in args.fixture or []:
            res = replay_fixture(load_fixture(Path(fp)), python=args.python,
                                 max_rounds=args.max_rounds)
            res["fixture"] = Path(fp).name
            results.append(res)
            tasks += 1
    if args.journal:
        task = _load_task_metadata(args.task_id)
        targets = args.targets
        if not targets and isinstance(task, dict) and isinstance(task.get("phase_tests"), list):
            targets = [str(x) for x in task.get("phase_tests") or []]
        if not targets:
            ap.error("--journal requires --targets or --task-id with phase_tests")
        results.append(replay_journal_failure(
            args.journal, task_id=args.task_id,
            stop_before=args.stop_before, stop_after=args.stop_after,
            targets=list(targets), hidden_targets=args.hidden_targets,
            phase=args.phase, preflight_files=args.preflight_files,
            python=args.python, out_dir=Path(args.out) if args.out else None,
            max_rounds=args.max_rounds))
        tasks += 1
    elif args.workspace:
        if not args.targets:
            task = _load_task_metadata(args.task_id)
            if isinstance(task, dict) and isinstance(task.get("phase_tests"), list):
                args.targets = [str(x) for x in task.get("phase_tests") or []]
        if not args.targets:
            ap.error("--workspace requires --targets or --task-id with phase_tests")
        results.append(_workspace_replay(
            Path(args.workspace), list(args.targets), phase=args.phase,
            preflight_files=args.preflight_files,
            hidden_targets=args.hidden_targets, task_id=args.task_id,
            python=args.python,
            out_dir=Path(args.out) if args.out else None,
            max_rounds=args.max_rounds))
        tasks += 1
    if tasks == 0:
        ap.error("choose --all, --fixture, --workspace, or --journal")
    payload = {"ok": all(bool(r.get("ok")) for r in results),
               "count": len(results), "results": results}
    text = json.dumps(payload, indent=1, default=str)
    if args.result_out:
        rp = Path(args.result_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(text, encoding="utf-8")
    print(text)
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
