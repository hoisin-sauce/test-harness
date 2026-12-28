"""Restore a run checkpoint from its journal and resume a failing phase.

This is the checkpoint-replay counterpart to a fresh e2e run:

  1. replay the logged journal to a chosen action seq (start of the failing phase),
  2. resume the remaining phase(s) with the current harness/model,
  3. print the resumed phase records, final gates and oracle/outcome summary.

Usage:
  python tools/resume_phase_from_checkpoint.py --task <task-id> \
      --journal buildchain/all_tasks_e2e_test_.../<task-id>.journal.jsonl \
      --out buildchain/resume_<task-id> --stop-after 52 --phase 3 --force
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
for _path in (TOOLS, ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402
import oracle as _oracle  # noqa: E402
import outcome as _outcome  # noqa: E402
import replay_journal as rj  # noqa: E402
import replay_workspace as rw  # noqa: E402
from harness.phase.scope import align_plan_to_task_phases  # noqa: E402


def _e2e_defaults() -> None:
    try:
        import run_all_e2e_tasks as rat
        defaults = rat.base_env()
    except Exception:
        defaults = {}
    defaults.setdefault("HARNESS_CTX", "131072")
    defaults.setdefault("HARNESS_NP", "10")
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


def _env_float(name: str, default: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if val > 0 else default


def _parse_journal_json(text: str) -> dict:
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        obj = ta.json_obj_lenient(text) if hasattr(ta, "json_obj_lenient") else None
    return obj if isinstance(obj, dict) else {}


def _read_journal_models(path: Path) -> list[dict]:
    try:
        return rj._read_journal(Path(path))[3]
    except (OSError, ValueError):
        return []


def _journal_initial_plan(models: list[dict]) -> dict:
    for rec in models or []:
        if (isinstance(rec, dict) and rec.get("role") == "planner"
                and rec.get("stage") == "Phase plan (initial)"):
            obj = _parse_journal_json(rec.get("content") or "")
            if isinstance(obj.get("phases"), list) and obj["phases"]:
                return obj
    return {}


def _journal_phase_context(models: list[dict], phase_id) -> dict:
    """Recover survey unknowns + planner directives from a logged run."""
    pid = str(phase_id)
    unknowns: list[str] = []
    directives: list[str] = []
    for rec in models or []:
        if not isinstance(rec, dict):
            continue
        role = rec.get("role")
        stage = str(rec.get("stage") or "")
        rphase = str(rec.get("phase")) if rec.get("phase") is not None else ""
        if rphase != pid and not stage.startswith(f"Phase {pid} "):
            continue
        obj = _parse_journal_json(rec.get("content") or "")
        if role == "executor" and stage == f"Phase {pid} survey":
            vals = obj.get("unknowns")
            if isinstance(vals, list):
                unknowns = [str(x)[:300] for x in vals[:3]
                            if isinstance(x, str) and x.strip()]
        elif role == "planner" and stage == f"Phase {pid} planner directives":
            vals = obj.get("directives")
            if isinstance(vals, list):
                directives = [str(x)[:1200] for x in vals[:4]
                              if isinstance(x, str) and x.strip()]
    return {"unknowns": unknowns, "directives": directives}


def _write_result_out(path_arg: str | None, summary: dict) -> bool:
    if not path_arg:
        return True
    rp = Path(path_arg)
    if not rp.is_absolute():
        rp = ROOT / rp
    try:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=1, default=str),
                      encoding="utf-8")
        return True
    except OSError as exc:
        print(json.dumps({"error": f"cannot write result-out {rp}: {exc}"}),
              flush=True)
        return False


def _phase_num(ph: object) -> int | None:
    if not isinstance(ph, dict):
        return None
    try:
        return int(ph.get("id"))
    except (TypeError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--journal", required=True)
    ap.add_argument("--baseline", default=None,
                    help="explicit baseline snapshot directory for journal replay")
    ap.add_argument("--out", default=None,
                    help="restored workspace directory (default: temp dir)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stop-before", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--phase", type=int, default=None,
                    help="resume this phase id and later (default: all task phases)")
    ap.add_argument("--repair-only", action="store_true",
                    help="phase 1 is already past initial act: skip survey/"
                         "planner/act, restore its journal context, start at "
                         "the gate/repair loop")
    ap.add_argument("--skip-final-gates", action="store_true")
    ap.add_argument("--result-out", default=None)
    args = ap.parse_args(argv)

    _e2e_defaults()
    out_dir = Path(args.out) if args.out else Path(
        tempfile.mkdtemp(prefix=f"resume-{args.task}-"))
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    replay = rj.replay(
        Path(args.journal), baseline=args.baseline, out_dir=out_dir,
        stop_before=args.stop_before, stop_after=args.stop_after,
        force=bool(args.force))
    print(json.dumps({"checkpoint_replay": replay}, indent=1), flush=True)
    if not replay.get("ok"):
        return 2
    ws = Path(replay["out_dir"])

    try:
        task, task_dir = rw._setup_task(args.task)
    except Exception as exc:
        print(json.dumps({"error": f"task setup failed: {type(exc).__name__}: {exc}"}),
              flush=True)
        return 2
    task = copy.deepcopy(task)

    raw_phases = task.get("phases")
    phases = [p for p in raw_phases if isinstance(p, dict)] \
        if isinstance(raw_phases, list) else []
    journal_models = (_read_journal_models(Path(args.journal))
                      if args.repair_only else [])
    plan0 = _journal_initial_plan(journal_models) if args.repair_only else {}
    if args.repair_only and plan0 and phases:
        aligned, _plan_changed = align_plan_to_task_phases(plan0, phases)
        got = aligned.get("phases") if isinstance(aligned, dict) else None
        if (isinstance(got, list) and got
                and all(isinstance(p, dict) for p in got)):
            phases = got
    if args.phase is not None:
        phases = [p for p in phases
                  if (_phase_num(p) is not None and _phase_num(p) >= args.phase)]
    if not phases:
        print(json.dumps({"error": "no phases selected to resume"}), flush=True)
        return 2
    if args.repair_only:
        first_ctx = _journal_phase_context(journal_models, phases[0].get("id"))
        phases[0]["_resume_skip_initial"] = True
        phases[0]["_resume_unknowns"] = first_ctx["unknowns"]
        phases[0]["_resume_directives"] = first_ctx["directives"]
    task["_resume_phases"] = phases
    plan_invs = plan0.get("invariants") if isinstance(plan0, dict) else None
    task["_resume_invariants"] = (
        list(plan_invs) if isinstance(plan_invs, list) and plan_invs
        else (task.get("invariants") or []))

    # Enforce HARNESS_MAX_WALL_S using the per-attempt deadline carrier so it
    # cannot race parallel attempts sharing the process-global environment.
    max_wall_s = _env_float("HARNESS_MAX_WALL_S", 0.0)
    if max_wall_s > 0:
        task["_deadline_ts"] = time.time() + max_wall_s

    oracle_base = None
    ref_tree = ref_root = None
    corpus_base = None
    try:
        if task.get("relations"):
            ref_tree, ref_root = lt.build_reference_tree(task_dir, task)
            oracle_base = _oracle.prepare(
                lt.REPO, task["relations"], reference_tree=ref_tree, py=lt.PY,
                allow_error_delta=bool(task.get("oracle_allow_error_delta", False)))
    except Exception as exc:
        print(json.dumps({"error": f"oracle setup failed: "
                                   f"{type(exc).__name__}: {exc}"}), flush=True)
        return 2
    finally:
        if ref_root is not None:
            shutil.rmtree(ref_root, ignore_errors=True)
    if task.get("corpus"):
        corpus_base, corpus_err = lt._load_corpus_for_run(task["corpus"])
        if corpus_err:
            print(json.dumps({"error": f"corpus error: {corpus_err}"}), flush=True)
            return 2
        if oracle_base is not None:
            oracle_base["corpus"] = corpus_base

    try:
        integ = rw._fresh_integrity(ws, task_dir, task, restore=True)
    except Exception as exc:
        print(json.dumps({"error": f"integrity setup failed: "
                                   f"{type(exc).__name__}: {exc}"}), flush=True)
        return 2

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = ROOT / "buildchain" / f"resume-{task['id']}-{stamp}"
    ta._events.configure(log_path.with_suffix(".events.jsonl"),
                         log_path.with_suffix(".questions.json"))
    ta._agent_log.configure(log_path)

    def gate(w):
        try:
            integ.verify_and_restore(Path(w))
        except Exception:
            pass
        return lt.run_task_phase_gate(w, task)

    runtime = ta.SharedRuntime.from_env(
        log=log_path.with_name(log_path.name + "-server"))
    t0 = time.time()
    result: dict = {}
    run_error = None
    try:
        runtime.start()
        result = ta.run(ws, task, log_path, gate=gate, oracle=oracle_base,
                        protocol="resume", runtime=runtime)
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        result = {}
    finally:
        try:
            runtime.stop()
        except Exception:
            pass
        # The model server is gone; release the gpuq reservation while final
        # gates, oracle relations and corpus replay run on CPU.
        try:
            lt._gpuq_yield_if_idle(
                None, reason="resume final gates / oracle / corpus")
        except Exception:
            pass
        ta._events.configure(None, None)
        ta._agent_log.reset()
    if run_error is None and not isinstance(result, dict):
        run_error = f"ta.run returned non-object: {type(result).__name__}"
        result = {}
    if run_error:
        summary = {
            "task": task.get("id"), "workspace": str(ws),
            "replayed_actions": replay.get("actions_replayed"),
            "resume_phases": [p.get("id") for p in phases],
            "wall_s": round(time.time() - t0, 2),
            "error": run_error, "ok": False,
            "outcome": {"outcome": "failed", "reasons": [run_error]},
        }
        _write_result_out(args.result_out, summary)
        print("RESUME_RESULT " + json.dumps(summary, default=str), flush=True)
        return 2

    gates = None
    if not args.skip_final_gates:
        try:
            gates = lt.run_gates(ws, task, "resume", integrity=integ)
        except Exception as exc:
            gates = None
            run_error = f"final gates failed to run: {type(exc).__name__}: {exc}"
        if isinstance(gates, dict):
            tampered = gates.pop("integrity_tampered", None)
            if tampered:
                integ.tampered.extend(tampered)
    integrity_summary = integ.summary()

    oracle_verdict = None
    if oracle_base is not None:
        try:
            oracle_verdict = _oracle.evaluate(
                ws, oracle_base, py=lt.PY,
                allow_unimplemented=False).get("verdict")
        except Exception as exc:
            oracle_verdict = {"ok": False, "error": str(exc)[:200]}
    corpus_verdict = None
    if corpus_base is not None:
        try:
            corpus_verdict = _oracle.replay_corpus(
                ws, corpus_base, py=lt.PY)
        except Exception as exc:
            corpus_verdict = {"ok": False, "error": str(exc)[:200],
                              "regressions": [], "deltas": []}

    unresolved = result.get("unresolved_phase")
    model_error = result.get("model_error")
    error = result.get("error") or run_error
    max_wall = bool(result.get("max_wall_exceeded"))
    exhausted = bool(result.get("exhausted_budget") or max_wall)
    oracle_out = None
    if oracle_base is not None:
        oracle_out = {
            "gate": oracle_base.get("gate"),
            "classification": oracle_base.get("classification"),
            "final": oracle_verdict if oracle_verdict is not None else {
                "ok": False, "error": "oracle verdict missing"},
        }
    res_for_outcome = {
        "workspace": str(ws), "gates": gates, "plan_valid": True,
        "oracle": oracle_out,
        "corpus": corpus_verdict,
        "integrity": integrity_summary,
        "two_agent": result,
    }
    if max_wall:
        res_for_outcome["max_wall_exceeded"] = True
    if exhausted:
        res_for_outcome["exhausted_budget"] = True
    if model_error:
        res_for_outcome["model_error"] = model_error
    if error:
        res_for_outcome["error"] = error
    oc = _outcome.compute_outcome(res_for_outcome, task)
    summary = {
        "task": task["id"],
        "workspace": str(ws),
        "replayed_actions": replay.get("actions_replayed"),
        "resume_phases": [p.get("id") for p in phases],
        "wall_s": round(time.time() - t0, 2),
        "phase_records": [
            {"phase": ph.get("phase"),
             "gate_exit": (ph.get("gate") or {}).get("exit"),
             "oracle_ok": (ph.get("oracle") or {}).get("ok"),
             "repair_attempts": ph.get("repair_attempts"),
             "repair_aborted": ph.get("repair_aborted"),
             "unresolved": ph.get("unresolved"),
             "applied": ph.get("applied"),
             "rejected": ph.get("rejected")}
            for ph in (result.get("phases") or []) if isinstance(ph, dict)],
        "unresolved_phase": unresolved,
        "final_gates": None if gates is None else {
            "visible_exit": (gates.get("visible") or {}).get("exit"),
            "hidden_exit": (gates.get("hidden") or {}).get("exit"),
            "tail": ((gates.get("visible") or {}).get("tail") or [])[-4:],
            "complete": gates.get("complete"),
        },
        "oracle_final": oracle_verdict,
        "oracle_classification": (
            (oracle_base or {}).get("gate") if oracle_base is not None else None),
        "corpus_final": corpus_verdict,
        "integrity": integrity_summary,
        "max_wall_exceeded": max_wall,
        "exhausted_budget": exhausted,
        "model_error": model_error,
        "error": error,
        "outcome": oc,
    }
    flags_bad = bool(max_wall or exhausted or model_error or error)
    summary["ok"] = bool(
        not unresolved and not flags_bad
        and oc.get("outcome") in ("success_verified", "success_unverified"))
    wrote = _write_result_out(args.result_out, summary)
    print("RESUME_RESULT " + json.dumps(summary, default=str), flush=True)
    if not wrote:
        return 2
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
