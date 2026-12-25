"""Replay gates/oracle on an existing or restored workspace (maintenance helper).

Full end-to-end runs copy a fresh repository and start at phase 1.  When a
harness feature/fix only needs checking against a saved run state, this script
restores the run's restorable checkpoint from its logged journal (baseline
snapshot + recorded file actions) or opens an existing workspace, then runs the
same gate/oracle/corpus/integrity checks the runner uses without re-running
model phases.

Usage:
    python tools/replay_workspace.py --task <task-id> \
        --journal buildchain/model_policy_test/<task-id>.journal.jsonl \
        --result buildchain/model_policy_test/<task-id>.json \
        --final-gates
    python tools/replay_workspace.py --task <task-id> --workspace agent/runs/<run-dir>
        [--phase 4] [--final-gates] [--edits edits.json]

--journal PATH    restore workspace from a run journal (uses its baseline
                  snapshot and verified file actions; requires --out or uses a
                  temp directory).  --stop-before/--stop-after reconstruct an
                  intermediate checkpoint by action seq.
--workspace DIR   use an existing workspace instead of restoring a journal.
--result FILE     load a logged run result, replace its gates/oracle/corpus/
                  integrity with freshly evaluated evidence, and print the
                  recomputed outcome with the current harness code.
--phase N         validate phase N exists on the task and run the phase gate
                  targets on the workspace (default: phase tests / auto_targets)
--final-gates     also run the full visible+hidden final gates (CPU-only);
                  implied by --result.
--edits FILE      apply a JSON list of edits (or {"edits":[...]}) first
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import oracle as _oracle  # noqa: E402
import outcome as _outcome  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _setup_task(tid: str) -> tuple[dict, Path]:
    prev_repo, prev_py = lt.REPO, lt.PY
    prev_vis = set(lt.VISIBLE_TESTS)
    prev_hid = set(lt.HIDDEN_TESTS)
    try:
        task = lt.load_task(tid)
        task_dir = lt.TASKS / tid
        if hasattr(lt, "attach_task_plugin"):
            lt.attach_task_plugin(task, task_dir)
        # Rebuild the global allowlists from scratch so previous tasks do not
        # leak into this setup.
        lt.VISIBLE_TESTS.clear()
        lt.HIDDEN_TESTS.clear()
        raw_repo = str(task.get("repo") or "").strip()
        if raw_repo:
            rp = Path(raw_repo)
            if not rp.is_absolute():
                cands = [lt.ROOT / rp, lt.ROOT.parent / rp]
                rp = next((c for c in cands if c.exists()), cands[0])
            lt.REPO = rp.resolve()
            rpy = lt.REPO / ".venv" / "Scripts" / "python.exe"
            lt.PY = rpy if rpy.exists() else lt.DEFAULT_PY
        else:
            lt.REPO = lt.DEFAULT_REPO
            lt.PY = lt.DEFAULT_PY
        task["_repo_root"] = str(lt.REPO)
        if task.get("relations"):
            task["relations"] = str((task_dir / task["relations"]).resolve())
        if task.get("corpus"):
            task["corpus"] = str((task_dir / task["corpus"]).resolve())
        vis_src = task_dir / "visible"
        vis = []
        if task.get("visible") and vis_src.exists():
            for p in sorted(vis_src.rglob("*.py")):
                rel = p.relative_to(vis_src).as_posix().replace("/", "_")
                vis.append(f"tests/test_ls_{vis_src.name}_{rel}")
        task["visible_test_paths"] = vis
        lt.VISIBLE_TESTS.update(Path(v).name for v in vis)
        hid_src = task_dir / "hidden"
        if hid_src.exists():
            lt.HIDDEN_TESTS.update(
                f"test_ls_{hid_src.name}_{p.relative_to(hid_src).as_posix().replace('/', '_')}"
                for p in sorted(hid_src.rglob("*.py")))
        return task, task_dir
    except BaseException:
        lt.REPO, lt.PY = prev_repo, prev_py
        lt.VISIBLE_TESTS.clear()
        lt.VISIBLE_TESTS.update(prev_vis)
        lt.HIDDEN_TESTS.clear()
        lt.HIDDEN_TESTS.update(prev_hid)
        raise


def _fresh_integrity(ws: Path, task_dir: Path, task: dict, *,
                     restore: bool = True):
    """Build an Integrity lock tied to pristine task sources, not checkpoint state."""
    integ = lt.Integrity(Path(ws), Path(task_dir), task)
    integ.record()
    vis_src = Path(task_dir) / "visible"
    if task.get("visible") and vis_src.exists():
        expected: dict[str, str] = {}
        for p in sorted(vis_src.rglob("*.py")):
            rel = p.relative_to(vis_src).as_posix().replace("/", "_")
            expected[f"tests/test_ls_{vis_src.name}_{rel}"] = _sha256_file(p)
        integ.visible = expected
        try:
            integ._write_manifest()
        except Exception:
            pass
    if restore:
        integ.verify_and_restore(Path(ws))
        # Task-data visible tests added after a checkpoint was recorded are
        # absent from the restored tree (actual None) and restored from the
        # task baseline; absence of newly declared tests is not model tamper.
        integ.tampered[:] = [t for t in integ.tampered
                             if t.get("actual") is not None]
    return integ


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--journal", default=None,
                    help="restore workspace from a run journal log")
    ap.add_argument("--out", default=None,
                    help="restored workspace directory for --journal")
    ap.add_argument("--force", action="store_true",
                    help="allow --out to exist and be replaced")
    ap.add_argument("--stop-before", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--result", default=None,
                    help="logged run result JSON to recompute outcome against")
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--final-gates", action="store_true")
    ap.add_argument("--edits", default=None)
    args = ap.parse_args(argv)

    def _err(msg: str, code: int = 2) -> int:
        print(json.dumps({"error": msg}, indent=1))
        return code

    if args.workspace and args.journal:
        return _err("--workspace and --journal are mutually exclusive")
    if not args.workspace and not args.journal:
        return _err("one of --workspace or --journal is required")
    if args.workspace:
        conflicts = []
        if args.out is not None:
            conflicts.append("--out")
        if args.force:
            conflicts.append("--force")
        if args.stop_before is not None:
            conflicts.append("--stop-before")
        if args.stop_after is not None:
            conflicts.append("--stop-after")
        if conflicts:
            return _err("journal-only options cannot be combined with "
                        f"--workspace: {', '.join(conflicts)}")
    if (args.stop_before is not None and args.stop_before < 0) or (
            args.stop_after is not None and args.stop_after < 0):
        return _err("--stop-before/--stop-after must be non-negative")

    phase = None
    replay_info = None
    if args.journal:
        import replay_journal as rp
        out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="ls-checkpoint-"))
        if not out_dir.is_absolute():
            out_dir = (lt.ROOT / out_dir).resolve()
        replay_info = rp.replay(
            args.journal, out_dir=out_dir, stop_before=args.stop_before,
            stop_after=args.stop_after, force=bool(args.force))
        print(json.dumps({"checkpoint_replay": replay_info}, indent=1))
        if not replay_info.get("ok"):
            return 2
        ws = Path(replay_info["out_dir"])
    else:
        ws = Path(args.workspace)
        if not ws.is_absolute():
            ws = (lt.ROOT / ws).resolve()
        if not ws.is_dir():
            return _err(f"workspace not found: {ws}")

    try:
        task, task_dir = _setup_task(args.task)
    except Exception as exc:
        return _err(f"task setup failed: {type(exc).__name__}: {exc}")

    if args.phase is not None:
        phases_raw = task.get("phases")
        phases_list = phases_raw if isinstance(phases_raw, list) else []
        found = None
        for ph in phases_list:
            if not isinstance(ph, dict):
                continue
            try:
                pid = int(ph.get("id"))
            except (TypeError, ValueError):
                continue
            if pid == int(args.phase):
                found = ph
                break
        if found is None:
            return _err(f"phase {args.phase} not found on task {task.get('id')}")
        phase = {"id": args.phase, "goal": found.get("goal"),
                 "files": found.get("files")}

    failed = False
    if args.edits:
        try:
            raw = json.loads(Path(args.edits).read_text(encoding="utf-8"))
        except Exception as exc:
            return _err(f"cannot read edits: {type(exc).__name__}: {exc}")
        edits = raw.get("edits") if isinstance(raw, dict) else raw
        if not isinstance(edits, list):
            return _err("edits file must be a JSON list or {\"edits\": [...]}")
        applied, rejected = ta.apply_edits(ws, edits, stop_on_reject=False,
                                           max_edits=32)
        print(json.dumps({"edits_applied": applied, "edits_rejected": rejected},
                         indent=1))
        if rejected:
            failed = True

    # Lock/restore evaluator tests against the task's pristine sources before
    # running any gates; a tampered checkpoint must be detected and restored.
    try:
        integ = _fresh_integrity(ws, task_dir, task, restore=True)
        integrity_summary = integ.summary()
    except Exception as exc:
        return _err(f"integrity setup failed: {type(exc).__name__}: {exc}")
    if integrity_summary.get("ok") is False:
        failed = True

    targets = lt._phase_gate_targets(ws, task)
    gate = lt.run_phase_gate(ws, targets)
    print(json.dumps({"phase_gate": {"phase": args.phase,
                                     "exit": gate.get("exit"),
                                     "tail": gate.get("tail"),
                                     "targets": targets}}, indent=1))
    if gate.get("exit") != 0 or gate.get("timed_out"):
        failed = True

    oracle_evidence = None
    oracle_verdict = None
    if task.get("relations"):
        ref_tree = ref_root = None
        try:
            ref_tree, ref_root = lt.build_reference_tree(task_dir, task)
            base = _oracle.prepare(
                lt.REPO, task["relations"], reference_tree=ref_tree, py=lt.PY,
                allow_error_delta=bool(task.get("oracle_allow_error_delta", False)))
            final = _oracle.evaluate(ws, base, py=lt.PY, allow_unimplemented=False)
            oracle_verdict = final.get("verdict")
            oracle_evidence = {
                "gate": base.get("gate"),
                "classification": base.get("classification"),
                "final": oracle_verdict,
                "results": final.get("results"),
            }
            print(json.dumps({"oracle_final": oracle_verdict}, indent=1))
            if not isinstance(oracle_verdict, dict) or not oracle_verdict.get("ok"):
                failed = True
        except Exception as exc:
            failed = True
            oracle_verdict = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            oracle_evidence = {"gate": None, "final": oracle_verdict,
                               "classification": None, "results": {}}
            print(json.dumps({"oracle_error": oracle_verdict["error"]}, indent=1))
        finally:
            if ref_root is not None:
                shutil.rmtree(ref_root, ignore_errors=True)

    corpus_evidence = None
    if task.get("corpus"):
        corpus_base, corpus_err = lt._load_corpus_for_run(task["corpus"])
        if corpus_err:
            failed = True
            corpus_evidence = {"ok": False, "error": corpus_err,
                               "regressions": [], "deltas": []}
            print(json.dumps({"corpus_error": corpus_err}, indent=1))
        else:
            try:
                rep = _oracle.replay_corpus(ws, corpus_base, py=lt.PY)
                corpus_evidence = {
                    "ok": bool(rep.get("ok")),
                    "regressions": rep.get("regressions") or [],
                    "deltas": rep.get("deltas") or [],
                }
                if rep.get("error"):
                    corpus_evidence["error"] = rep.get("error")
                print(json.dumps({"corpus": corpus_evidence}, indent=1))
                if not corpus_evidence["ok"]:
                    failed = True
            except Exception as exc:
                failed = True
                corpus_evidence = {"ok": False,
                                   "error": f"{type(exc).__name__}: {exc}",
                                   "regressions": [], "deltas": []}
                print(json.dumps({"corpus_error": corpus_evidence["error"]},
                                 indent=1))

    need_final = bool(args.final_gates or args.result)
    gates = None
    if need_final:
        try:
            gates = lt.run_gates(ws, task, "replay", integrity=integ)
        except Exception as exc:
            return _err(f"final gates failed to run: {type(exc).__name__}: {exc}")
        tampered = gates.pop("integrity_tampered", None)
        if tampered:
            integ.tampered.extend(tampered)
            failed = True
        integrity_summary = integ.summary()
        if integrity_summary.get("ok") is False:
            failed = True
        print(json.dumps({"final_gates": {
            "visible_exit": (gates.get("visible") or {}).get("exit"),
            "visible_tail": (gates.get("visible") or {}).get("tail"),
            "hidden_exit": (gates.get("hidden") or {}).get("exit"),
            "hidden_tail": (gates.get("hidden") or {}).get("tail"),
            "complete": gates.get("complete"),
            "state": {k: gates.get(k, {}).get("state")
                      for k in ("visible", "hidden")
                      if isinstance(gates.get(k), dict)},
        }}, indent=1))
        vis_exit = (gates.get("visible") or {}).get("exit")
        hid_exit = (gates.get("hidden") or {}).get("exit")
        if (gates.get("complete") is False or vis_exit != 0
                or (task.get("hidden") and hid_exit != 0)
                or (gates.get("visible") or {}).get("timed_out")
                or (gates.get("hidden") or {}).get("timed_out")):
            failed = True

    if args.result:
        try:
            logged = json.loads(Path(args.result).read_text(encoding="utf-8"))
        except Exception as exc:
            return _err(f"cannot read result: {type(exc).__name__}: {exc}")
        if not isinstance(logged, dict):
            return _err("logged result is not a JSON object")
        fixed = dict(logged)
        fixed["gates"] = gates
        if oracle_evidence is not None:
            fixed["oracle"] = oracle_evidence
        else:
            fixed.pop("oracle", None)
        if corpus_evidence is not None:
            fixed["corpus"] = corpus_evidence
        else:
            fixed.pop("corpus", None)
        fixed["integrity"] = integrity_summary
        # Never reuse stale logged tamper evidence or stale top-level oracle
        # flags when recomputing against fresh evidence.
        fixed.pop("integrity_tamper", None)
        if oracle_evidence is not None:
            fixed["oracle_ok"] = bool(
                isinstance(oracle_verdict, dict) and oracle_verdict.get("ok"))
        if corpus_evidence is not None:
            fixed["corpus_ok"] = bool(corpus_evidence.get("ok"))
        oc = _outcome.compute_outcome(fixed, task)
        recomputed_ok = _outcome.outcome_allows_ok(
            oc.get("outcome"), mode="agent",
            red_expected=bool(logged.get("red_expected")))
        print(json.dumps({"recomputed_outcome": {
            "recorded_outcome": logged.get("outcome"),
            "recorded_gates": {
                "visible": ((logged.get("gates") or {}).get("visible") or {}).get("exit"),
                "hidden": ((logged.get("gates") or {}).get("hidden") or {}).get("exit"),
            },
            "phase": phase,
            "outcome": oc.get("outcome"),
            "reasons": oc.get("reasons"),
            "checks": {k: v for k, v in (oc.get("checks") or {}).items()
                       if k in ("gates_ok", "visible_exit", "hidden_exit",
                                "gates_complete", "oracle_ok", "corpus_ok",
                                "integrity_ok", "oracle_classification_ok")},
            "integrity": integrity_summary,
            "ok": recomputed_ok,
        }}, indent=1))
        if not recomputed_ok:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
