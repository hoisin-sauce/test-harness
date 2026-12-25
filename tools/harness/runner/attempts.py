"""Task-runner attempt lifecycle and unresolved-phase helpers (Phase 6)."""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from harness.compat import CallProxy
from contract_repair import aggressive_fixers_enabled as _aggressive_fixers_enabled

LEGACY_MODULE = "longscope_task"


def _legacy_module():
    """Resolve the legacy longscope_task module (also under direct __main__)."""
    legacy = sys.modules.get("longscope_task")
    if legacy is not None:
        return legacy
    main_mod = sys.modules.get("__main__")
    try:
        if Path(getattr(main_mod, "__file__", "") or "").name == "longscope_task.py":
            return main_mod
    except (TypeError, ValueError):
        pass
    return None


def _sync_lt_globals() -> None:
    """Refresh module globals from tools/longscope_task (monkeypatch compat)."""
    legacy = _legacy_module()
    if legacy is None:
        return
    g = globals()
    for k, v in vars(legacy).items():
        if k.startswith("__") or k == "_sync_lt_globals":
            continue
        g[k] = v


def _phase_unresolved_reason(rec) -> str | None:
    """Return a reason when a phase record ended unresolved, else None."""
    _sync_lt_globals()
    if not isinstance(rec, dict):
        return None
    gate = rec.get("gate")
    if not isinstance(gate, dict) and ("exit" in rec or "timed_out" in rec):
        gate = rec
    oracle = rec.get("oracle")
    gate_failed = isinstance(gate, dict) and (
        gate.get("timed_out") or gate.get("exit", 0) not in (0, None))
    oracle_failed = isinstance(oracle, dict) and oracle.get("ok") is False
    explicit_unresolved = rec.get("unresolved") is True
    if not gate_failed and not oracle_failed and not explicit_unresolved:
        return None
    explicit_reason = (rec.get("unresolved_reason") or rec.get("reason")
                       or rec.get("why"))
    pid = rec.get("phase", rec.get("id", rec.get("phase_id")))
    bits: list[str] = []
    if gate_failed:
        bits.append(f"gate exit={gate.get('exit')}")
        if gate.get("timed_out"):
            bits.append("phase gate timed out")
    if oracle_failed:
        invs = [str(f.get("id")) for f in (oracle.get("invariant_failures") or [])
                if isinstance(f, dict) and f.get("id") is not None]
        bits.append("oracle ok=False" + (f" ({', '.join(invs[:4])})" if invs else ""))
    if explicit_unresolved:
        rr = str(explicit_reason or "").strip()
        if rr and rr not in bits:
            bits.append(rr)
    if rec.get("repair_aborted"):
        ra = str(rec.get("repair_aborted")).strip()
        if ra and ra not in bits:
            bits.append(ra)
    if not bits:
        bits.append("marked unresolved")
    where = f"phase {pid} " if pid is not None else "a phase "
    return f"{where}unresolved after repair budget: " + "; ".join(bits)


def _describe_unresolved_phase(up) -> dict | None:
    _sync_lt_globals()
    if not up:
        return None
    if isinstance(up, dict):
        pid = up.get("phase", up.get("id", up.get("phase_id")))
        reason = (up.get("reason") or up.get("why") or up.get("detail")
                  or up.get("message"))
        if reason:
            where = f"phase {pid} " if pid is not None else ""
            return {"phase": pid,
                    "reason": f"{where}unresolved after repair budget: {reason}",
                    "raw": up}
        rec = dict(up)
        if pid is not None:
            rec.setdefault("phase", pid)
        reason = _phase_unresolved_reason(rec)
        if reason:
            return {"phase": pid, "reason": reason, "raw": up}
        where = f"phase {pid} " if pid is not None else ""
        return {"phase": pid,
                "reason": f"{where}unresolved after repair budget", "raw": up}
    return {"phase": up, "reason": f"phase {up} unresolved after repair budget",
            "raw": up}


def _unresolved_phase_info(m) -> dict | None:
    """Find an unresolved phase from two-agent output or its phase records."""
    _sync_lt_globals()
    if not isinstance(m, dict):
        return None
    info = _describe_unresolved_phase(m.get("unresolved_phase"))
    if info:
        return info
    phases = m.get("phases") if isinstance(m.get("phases"), list) else []
    for rec in phases:
        reason = _phase_unresolved_reason(rec)
        if reason:
            return {"phase": rec.get("phase", rec.get("id", rec.get("phase_id"))),
                    "reason": reason, "raw": rec}
    return None


def _unresolved_phase_from_result(res: dict) -> dict | None:
    _sync_lt_globals()
    info = _unresolved_phase_info(res.get("two_agent"))
    if info:
        return info
    for rec in res.get("phase_gates") or []:
        reason = _phase_unresolved_reason(rec)
        if reason:
            return {"phase": rec.get("phase", rec.get("id", rec.get("phase_id"))),
                    "reason": reason, "raw": rec}
    return None


def _agent_deadline_exceeded(m) -> bool:
    _sync_lt_globals()
    if not isinstance(m, dict):
        return False
    for key in ("max_wall_exceeded", "deadline_exceeded", "wall_timeout",
                "wall_budget_exceeded"):
        if m.get(key):
            return True
    return False


def _attempt_out_path(out_arg: str | None, idx: int, total: int) -> Path | None:
    _sync_lt_globals()
    if not out_arg:
        return None
    base = Path(out_arg).resolve()
    if total <= 1:
        return base
    return base.with_name(f"{base.stem}.attempt{idx + 1}{base.suffix}")


def _run_attempt_impl(args, base_task: dict, task_dir: Path, planned_text: str,
                      clarifications: list[dict] | None, oracle_base: dict | None,
                      corpus_base: dict | None, attempt_idx: int, total: int,
                      runtime=None, attempt_sync=None) -> dict:
    """Run one isolated attempt (fresh workspace, thread-local logs, slot)."""
    _sync_lt_globals()
    t_attempt_start = time.time()
    raw_max_phases = getattr(args, "max_phases", None)
    try:
        max_phases = (None if raw_max_phases is None
                      else max(0, int(raw_max_phases)))
    except (TypeError, ValueError):
        max_phases = None
    max_wall_s = _env_float("HARNESS_MAX_WALL_S", 0.0)
    deadline = (time.time() + max_wall_s) if max_wall_s > 0 else None
    task = copy.deepcopy(base_task)
    if deadline is not None:
        # Per-attempt deadline is carried on the task copy (and thread-local in
        # twoagent.run); do not write the process-global env var for attempts.
        task["_deadline_ts"] = deadline
    out_path = _attempt_out_path(getattr(args, "out", None), attempt_idx, total)
    if out_path is None:
        out_path = RUNS / (f"ls2a-{task['id']}-{time.strftime('%Y%m%d-%H%M%S')}-"
                           f"a{attempt_idx + 1}-{os.getpid()}.json")
    events_path = out_path.with_suffix(".events.jsonl") if out_path else None
    questions_path = out_path.with_suffix(".questions.json") if out_path else None
    _events.configure(events_path, questions_path)
    _agent_log.configure(out_path)
    _journal.configure(out_path=out_path)
    suffix = f"-a{attempt_idx + 1}" if total > 1 else ""
    task_repo_raw = str(task.get("_repo_root") or "").strip()
    seed_repo = Path(task_repo_raw) if task_repo_raw else None
    result = {"task": task["id"], "mode": args.mode, "workspace": None,
              "schema_version": _outcome.SCHEMA_VERSION,
              "harness_version": _outcome.TOOL_VERSION,
              "oracle_ok": None, "corpus_ok": None}
    if seed_repo is not None:
        result["repo_root"] = str(seed_repo)
    if out_path is not None:
        result["out"] = str(out_path)
    if total > 1:
        result["attempt"] = attempt_idx + 1
    try:
        if seed_repo is not None:
            ws = seed_workspace(task["id"], suffix=suffix, repo=seed_repo)
        else:
            ws = seed_workspace(task["id"], suffix=suffix)
    except (OSError, RuntimeError) as exc:
        msg = f"{type(exc).__name__}: {exc}"
        result["workspace"] = None
        result["setup_failed"] = True
        result["setup_error"] = {
            "stage": "seed_workspace",
            "task": task.get("id"),
            "repo": str(seed_repo) if seed_repo is not None else None,
            "error": msg,
        }
        result["error"] = f"attempt setup failed (seed_workspace): {msg}"
        result["red_expected"] = False
        result["elapsed_s"] = round(time.time() - t_attempt_start, 1)
        result["timings"] = {"setup_s": result["elapsed_s"],
                             "attempt_wall_s": result["elapsed_s"]}
        oc = _outcome.compute_outcome(result, task)
        result["outcome"] = oc["outcome"]
        result["outcome_detail"] = oc
        result["verification"] = _outcome.verification_summary(result)
        result["ok"] = _outcome.outcome_allows_ok(
            oc["outcome"], args.mode, red_expected=False)
        result["mode_ok"] = _outcome.mode_ok(
            oc["outcome"], args.mode, red_expected=False)
        if out_path is not None:
            out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        _events.emit("setup_failed", task=task.get("id"),
                     stage="seed_workspace", repo=str(seed_repo or ""),
                     error=msg)
        _agent_log.log_error("validator", "Attempt setup failed", text=msg)
        _journal.reset()
        return result
    result["workspace"] = str(ws)
    seed_issues = verify_task_seed(task, ws, seed_repo) if seed_repo is not None else []
    if seed_issues:
        result["seed_error"] = seed_issues
    planned_arg = getattr(args, "planned_changes", None)
    if planned_arg:
        result["planned_changes_file"] = str(Path(planned_arg).resolve())
        result["planned_changes_chars"] = len(planned_text)
        try:
            if not Path(planned_arg).is_file():
                result["planned_changes_missing"] = True
        except OSError:
            result["planned_changes_missing"] = True
    _events.emit("run_start", task=task["id"], mode=args.mode, protocol=args.protocol,
                 planner=args.planner, planned_changes_chars=len(planned_text),
                 planned_changes_file=planned_arg or "",
                 attempt=(attempt_idx + 1 if total > 1 else None))
    _agent_log.log_system(
        "Run started",
        text=(f"Task: {task.get('id')} — {task.get('title', '')}\n"
              f"Mode: {args.mode} · Protocol: {args.protocol} · Planner: {args.planner}\n"
              f"Workspace: {ws}\nOutput: {args.out}"),
        data={"task": task["id"], "mode": args.mode, "protocol": args.protocol,
              "planner": args.planner, "workspace": str(ws), "output": args.out,
              "attempt": (attempt_idx + 1 if total > 1 else None),
              "planned_changes_file": planned_arg or "",
              "planned_changes_chars": len(planned_text),
              "required_files": task.get("required_files") or [],
              "extra_context": task.get("extra_context") or [],
              "spec": task.get("spec") or []})
    if planned_text:
        _agent_log.log_system("Human planned changes", text=planned_text)
    _agent_log.log_system(
        "Task specification",
        text="\n".join(f"{i + 1}. {line}" for i, line in enumerate(task.get("spec") or [])),
        data={"required_files": task.get("required_files") or [],
              "visible_tests": task.get("visible_test_paths") or []})

    vis_n = copy_tests(task_dir / "visible", ws) if task.get("visible") else 0
    result["visible_files"] = vis_n
    vis_src = task_dir / "visible"
    if task.get("visible") and vis_src.exists():
        vis_files = [p for p in sorted(vis_src.rglob("*.py")) if p.is_file()]
        vis_rels = [p.relative_to(vis_src).as_posix() for p in vis_files]
        vis_map = _wg.map_test_names(vis_src.name, vis_rels)
        vis_names = [vis_map[rel] for rel in vis_rels]
    else:
        vis_names = []
    task["visible_test_paths"] = [f"tests/{n}" for n in vis_names if (ws / "tests" / n).exists()]
    if args.protocol == "design":
        stored_ws = _dc.load_standard_answers(ws=ws, task=task, task_dir=task_dir)
        base_clar = [c for c in (clarifications or [])
                     if isinstance(c, dict) and c.get("answer")]
        merged_clar = (_dc._merge_lookup(stored_ws, base_clar)
                       if (stored_ws or base_clar) else [])
        clarifications = merged_clar or None
        if merged_clar:
            _dc.persist_standard_answers(ws=ws, clarifications=merged_clar,
                                         task=task, task_dir=task_dir)
            result["standard_answers_file"] = str(
                ws / _dc.STANDARD_ANSWERS_RELPATH)

    integ = Integrity(ws, task_dir, task)
    result["integrity"] = integ.record()
    _journal.start(ws, meta={
        "task": task.get("id"), "mode": args.mode, "protocol": args.protocol,
        "planner": args.planner, "out": str(out_path or ""),
        "attempt": (attempt_idx + 1 if total > 1 else None)})
    bench: dict = result.setdefault("timings", {})
    bench["setup_s"] = round(time.time() - t_attempt_start, 3)

    def _finalize(res: dict) -> dict:
        res["integrity"] = integ.summary()
        _gws = res.get("workspace")
        if _gws:
            try:
                res["generated_tests"] = _gtests.summary(Path(str(_gws)))
            except Exception:
                pass
        oc = _outcome.compute_outcome(res, task)
        if res.get("model_error") and oc["outcome"] in _outcome.SUCCESS_OUTCOMES:
            oc = dict(oc)
            oc["outcome"] = "failed"
            oc["reasons"] = [f"model generation failed: {res['model_error']}"] + list(
                oc.get("reasons") or [])
        red_expected = bool(args.mode == "red" or res.get("red_expected"))
        res["ok"] = _outcome.outcome_allows_ok(oc["outcome"], args.mode,
                                               red_expected=red_expected)
        res["mode_ok"] = _outcome.mode_ok(oc["outcome"], args.mode,
                                           red_expected=red_expected)
        reasons = list(oc.get("reasons") or [])
        if res.get("unresolved_phase_reason"):
            why = str(res["unresolved_phase_reason"])
            if why not in reasons:
                reasons.append(why)
        if res.get("max_wall_exceeded"):
            why = f"max wall-time budget exceeded after {res.get('budget_limit_s', '?')}s"
            if res.get("stopped_at"):
                why += f" ({res.get('stopped_at')})"
            if why not in reasons:
                reasons.append(why)
        oc["reasons"] = reasons
        res["outcome"] = oc["outcome"]
        res["outcome_detail"] = oc
        res["verification"] = _outcome.verification_summary(res)
        _journal.finish({
            "outcome": res["outcome"], "ok": res.get("ok"),
            "reasons": oc.get("reasons") or [],
            "oracle_ok": res.get("oracle_ok"), "corpus_ok": res.get("corpus_ok"),
            "elapsed_s": res.get("elapsed_s")})
        _journal.reset()
        _events.emit("run_end", outcome=res["outcome"], ok=res.get("ok"),
                     elapsed_s=res.get("elapsed_s"),
                     reasons=oc.get("reasons") or [],
                     oracle_ok=res.get("oracle_ok"),
                     corpus_ok=res.get("corpus_ok"),
                     attempt=res.get("attempt"))
        _agent_log.log_system(
            "Run finished",
            text=(f"Outcome: {res['outcome']} · ok={res.get('ok')} · "
                  f"elapsed={res.get('elapsed_s')}s\nReasons: "
                  + ("; ".join(oc.get("reasons") or []) or "none")),
            data={"outcome": res["outcome"], "ok": res.get("ok"),
                  "elapsed_s": res.get("elapsed_s"),
                  "reasons": oc.get("reasons") or [],
                  "oracle_ok": res.get("oracle_ok"),
                  "oracle_counts": res.get("oracle_counts"),
                  "corpus_ok": res.get("corpus_ok"),
                  "gates": res.get("gates"), "verification": res.get("verification"),
                  "design_status": (res.get("two_agent") or {}).get("design", {}).get("status")
                  if isinstance((res.get("two_agent") or {}).get("design"), dict) else None})
        return res

    def _finish_early(res: dict) -> dict:
        _finalize(res)
        text = json.dumps(res, indent=1)
        if out_path:
            out_path.write_text(text, encoding="utf-8")
        return res

    if seed_issues:
        result["red_expected"] = False
        result["error"] = ("task seed identity mismatch: "
                           + "; ".join(seed_issues[:4]))
        result["skipped_final_gates"] = "seed_preflight"
        result["elapsed_s"] = round(time.time() - t_attempt_start, 1)
        bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
        _events.emit("seed_mismatch", task=task.get("id"),
                     repo=str(seed_repo or ""), issues=seed_issues[:8])
        _agent_log.log_action(
            "validator", "Task seed preflight failed",
            text=result["error"],
            data={"repo": str(seed_repo or ""), "issues": seed_issues[:8]})
        return _finish_early(result)

    t0_attempt = time.time()
    oracle = copy.deepcopy(oracle_base) if oracle_base is not None else None
    corpus = oracle.get("corpus") if oracle is not None else (
        copy.deepcopy(corpus_base) if corpus_base is not None else None)
    if oracle is not None and isinstance(oracle.get("gate"), dict) \
            and not oracle["gate"].get("ok", True):
        result["oracle"] = {"gate": oracle["gate"],
                             "classification": oracle.get("classification"),
                             "final": {"ok": False}, "results": {}}
        result["oracle_ok"] = False
        result["elapsed_s"] = round(time.time() - t0_attempt, 1)
        bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
        return _finish_early(result)
    _or = None
    if args.oracle and (task.get("relations") or task.get("corpus")):
        import oracle as _or
    if oracle is not None:
        result["oracle_gate"] = oracle["gate"]
    if corpus_base is not None and corpus is not None:
        result["corpus_recorded"] = {"ok": corpus["ok"],
                                     "cases": [c["case"] for c in corpus["cases"]]}

    def _deadline_hit() -> bool:
        return deadline is not None and time.time() >= deadline

    def _wall_stop(where: str) -> dict:
        result["red_expected"] = False
        result["max_wall_exceeded"] = True
        result["exhausted_budget"] = True
        result["budget_limit_s"] = max_wall_s
        result["stopped_at"] = where
        result["skipped_final_gates"] = (result.get("skipped_final_gates")
                                         or where)
        result["elapsed_s"] = round(time.time() - t0_attempt, 1)
        bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
        reason = f"max wall-time budget exceeded after {max_wall_s:g}s ({where})"
        _events.emit("wall_budget_exceeded", where=where, max_wall_s=max_wall_s,
                     elapsed_s=result["elapsed_s"], reason=reason)
        _agent_log.log_action("validator", f"Wall-time budget exceeded ({where})",
                              text=reason,
                              data={"max_wall_s": max_wall_s, "where": where})
        return _finish_early(result)

    def _fail_fast_stop(info: dict) -> dict:
        reason = info.get("reason") or "unresolved phase"
        result["red_expected"] = False
        raw = info.get("raw")
        result["unresolved_phase"] = raw if raw is not None else info.get("phase")
        result["unresolved_phase_reason"] = reason
        result["skipped_final_gates"] = "unresolved_phase"
        result["skipped_final_gates_reason"] = reason
        result["elapsed_s"] = round(time.time() - t0_attempt, 1)
        bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
        _events.emit("fail_fast_phase", phase=info.get("phase"), reason=reason,
                     skipped="final_gates")
        _agent_log.log_action("validator", "Fail-fast: unresolved phase",
                              text=reason,
                              data={"phase": info.get("phase"), "reason": reason,
                                    "skipped_final_gates": True})
        return _finish_early(result)

    if args.mode == "reference":
        _ref_before = _journal.workspace_manifest(ws)
        result["reference_files"] = overlay_reference(task_dir, ws)
        _journal.record_tree_sync(ws, _ref_before, actor="harness",
                                  reason="reference_overlay")

    if args.mode == "agent":
        if _deadline_hit():
            return _wall_stop("before_agent")
        # A scripted planner stands in for the model: it produces the task's
        # phase list (and can be overridden with --plan-file to show rejection).
        if args.plan_file:
            plan = json.loads(Path(args.plan_file).read_text(encoding="utf-8"))
        elif args.planner == "model" and args.protocol in ("two-agent", "design"):
            import longscope_twoagent
            base_gate = lambda w: run_task_phase_gate(w, task)

            def gate(w):
                chk = integ.verify_and_restore(w)
                if chk["tampered"]:
                    result["integrity_tamper"] = (result.get("integrity_tamper") or []) + chk["tampered"]
                    result["integrity"] = integ.summary()
                return base_gate(w)

            log_name = f"ls2a-{task['id']}" + (f"-a{attempt_idx + 1}" if total > 1 else "")
            t_agent = time.time()
            try:
                m = longscope_twoagent.run(
                    ws, task, ROOT / "buildchain" / log_name,
                    gate=gate, max_phases=max_phases,
                    oracle=oracle, protocol=args.protocol,
                    clarifications=(copy.deepcopy(clarifications) if clarifications is not None else None),
                    runtime=runtime, attempt_sync=attempt_sync,
                    attempt_id=(attempt_idx if attempt_sync is not None else None))
            except Exception as exc:
                _call_attempt_sync_done(attempt_sync, attempt_idx)
                m = {"protocol": args.protocol, "plan": None, "calls": [],
                     "error": f"two-agent run failed: {exc}"}
            if not isinstance(m, dict):
                m = {"protocol": args.protocol, "plan": None, "calls": [],
                     "error": "two-agent run returned a non-object result",
                     "raw": repr(m)[:200]}
            bench["agent_run_s"] = round(time.time() - t_agent, 3)
            result["two_agent"] = m
            if m.get("error"):
                result["model_error"] = str(m["error"])
            if _deadline_hit() or _agent_deadline_exceeded(m):
                return _wall_stop("after_agent")
            design_obj = m.get("design") if isinstance(m.get("design"), dict) else {}
            design_clar = design_obj.get("clarifications")
            if args.protocol == "design" and isinstance(design_clar, list) \
                    and design_clar:
                merged_persist = _dc._merge_lookup(
                    _dc.load_standard_answers(ws=ws, task=task), design_clar)
                _dc.persist_standard_answers(ws=ws, clarifications=merged_persist,
                                             task=task, task_dir=task_dir,
                                             out_path=out_path)
                result["standard_answers_file"] = str(
                    ws / _dc.STANDARD_ANSWERS_RELPATH)
            _st = design_obj.get("status") if args.protocol == "design" else "satisfied"
            if args.protocol == "design" and _st != "satisfied":
                # design mode: never start coding from a failed, traded-off,
                # unclarified or contract-incomplete design.  Questions are
                # written beside --out as a template the caller fills and
                # passes back with --answers (or the standard answers file).
                result["design_status"] = _st
                result["needs_clarification"] = _st == "needs_clarification"
                result["needs_contract_spec"] = _st == "needs_contract_spec"
                result["design_failed"] = _st not in (
                    "needs_clarification", "needs_contract_spec")
                result["contract_gaps"] = design_obj.get("contract_gaps") or []
                if _st in ("needs_clarification", "needs_contract_spec"):
                    raw_qs = design_obj.get("questions")
                    qs = ([q for q in raw_qs if isinstance(q, dict)]
                          if isinstance(raw_qs, list) else [])
                    result["clarification_questions"] = qs
                    if out_path and qs:
                        tpl = {"clarifications": [
                            {"id": q.get("id"), "question": q.get("text"),
                             "why": q.get("why", ""), "options": q.get("options") or [],
                             "default": q.get("default"), "answer": ""} for q in qs]}
                        qf = out_path.with_suffix(".questions.json")
                        qf.write_text(json.dumps(tpl, indent=1), encoding="utf-8")
                        result["questions_file"] = str(qf)
                result["red_expected"] = False
                result["elapsed_s"] = round(time.time() - t0_attempt, 1)
                bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
                return _finish_early(result)
            if _env_bool("HARNESS_FAIL_FAST_PHASE", False):
                info = _unresolved_phase_info(m)
                if info:
                    return _fail_fast_stop(info)
            raw_plan = m.get("plan")
            if isinstance(raw_plan, dict):
                plan = raw_plan
            else:
                if raw_plan is not None and not result.get("model_error"):
                    result["model_error"] = "model plan is not an object"
                elif (not result.get("model_error") and not m.get("error")
                      and args.protocol == "design"):
                    result["model_error"] = "model plan is missing"
                plan = {"phases": []}
        elif args.planner == "model":
            import longscope_model
            t_agent = time.time()
            try:
                m = longscope_model.run(
                    ws, task, ROOT / "buildchain" / f"lsmodel-{task['id']}.log",
                    gate=lambda w: run_task_phase_gate(w, task))
            except Exception as exc:
                m = {"error": f"model run failed: {exc}", "plan": None, "calls": []}
            if not isinstance(m, dict):
                m = {"error": "model run returned a non-object result",
                     "plan": None, "calls": [], "raw": repr(m)[:200]}
            bench["agent_run_s"] = round(time.time() - t_agent, 3)
            result["model"] = m
            if m.get("error"):
                result["model_error"] = str(m["error"])
            if _deadline_hit() or _agent_deadline_exceeded(m):
                return _wall_stop("after_agent")
            raw_plan = m.get("plan")
            if isinstance(raw_plan, dict):
                plan = raw_plan
            else:
                if raw_plan is not None and not result.get("model_error"):
                    result["model_error"] = "model plan is not an object"
                elif not result.get("model_error") and not m.get("error"):
                    result["model_error"] = "model plan is missing"
                plan = {"phases": []}
        else:
            plan = {"phases": task["phases"],
                    "invariants": task.get(
                        "invariants", ["tests and requirements remain satisfied"]),
                    "risks": []}
        errs = check_plan(plan, task, ws)
        result["plan_valid"] = not errs
        result["plan_errors"] = errs
        if (args.planner == "model" and errs and not result.get("model_error")
                and (args.protocol != "two-agent" or "plan" in m)):
            result["model_error"] = "invalid model plan: " + "; ".join(errs[:4])
        result["phase_gates"] = []
        if not errs:
            plan["phases"] = sorted(plan["phases"], key=lambda p: p.get("id", 0))
            for ph in plan["phases"]:
                chk = integ.verify_and_restore(ws)
                if chk["tampered"]:
                    result["integrity_tamper"] = (result.get("integrity_tamper") or []) + chk["tampered"]
                g = run_task_phase_gate(ws, task)
                result["phase_gates"].append({"phase": ph.get("id"), **g})
            # the scripted planner's execution = the reference implementation
            if args.planner == "scripted":
                _ref_before = _journal.workspace_manifest(ws)
                result["reference_files"] = overlay_reference(task_dir, ws)
                _journal.record_tree_sync(ws, _ref_before, actor="harness",
                                          reason="reference_overlay")

    if _deadline_hit():
        return _wall_stop("before_final_gates")
    if _env_bool("HARNESS_FAIL_FAST_PHASE", False):
        info = _unresolved_phase_from_result(result)
        if info:
            return _fail_fast_stop(info)
    t_gates = time.time()
    _gpuq_yield_if_idle(runtime, reason="final gates / oracle (pre-repair)")
    gates = run_gates(ws, task, args.mode, integrity=integ)
    bench["final_gates_s"] = round(time.time() - t_gates, 3)
    if gates.get("integrity_tampered"):
        result["integrity_tamper"] = (result.get("integrity_tamper") or []) + gates.pop("integrity_tampered")
    result["gates"] = gates
    _agent_log.log_action(
        "validator", "Final gates (pre-repair)",
        text="\n".join(f"{k}: exit={v.get('exit')} tail={v.get('tail')}"
                        for k, v in gates.items() if isinstance(v, dict)),
        data=gates)
    if result.get("phase_gates"):
        _agent_log.log_action("validator", "Scripted phase gates", data=result["phase_gates"])
    final_oracle = None
    if _or is not None and oracle is not None:
        t_eval = time.time()
        final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
        bench["final_oracle_eval_s"] = round(time.time() - t_eval, 3)
        result["oracle_pre_repair"] = final_oracle["verdict"]
    final_corpus = None
    if _or is not None and corpus is not None:
        t_corpus = time.time()
        final_corpus = _or.replay_corpus(ws, corpus, py=PY)
        bench["final_corpus_replay_s"] = round(time.time() - t_corpus, 3)
        result["corpus_pre_repair"] = {"ok": final_corpus["ok"],
                                       "regressions": final_corpus["regressions"]}
    gate_failed = (gates.get("hidden", {}).get("exit", 0) != 0
                   or gates.get("visible", {}).get("exit", 0) != 0)
    oracle_failed = final_oracle is not None and not final_oracle["verdict"]["ok"]
    corpus_failed = final_corpus is not None and not final_corpus["ok"]
    if (args.mode == "agent" and args.planner == "model"
            and (gate_failed or oracle_failed or corpus_failed)):
        import longscope_twoagent as _ta_fix
        fix_text = ""
        for _k in ("visible", "hidden"):
            _gk = gates.get(_k) or {}
            fix_text += "\n".join(str(x) for x in (_gk.get("tail") or [])) + "\n"
            if _gk.get("failed_test_src"):
                fix_text += str(_gk.get("failed_test_src")) + "\n"
        if final_oracle is not None:
            _fv = final_oracle.get("verdict") or {}
            fix_text += json.dumps(_fv, default=str)
            fix_text += _ta_fix.oracle_relation_api_hint(ws, oracle, _fv)
        fixed_imp = list(_ta_fix.fix_missing_local_imports(ws, fix_text) or [])
        if (_ta_fix.deterministic_fixers_enabled(task)
                and _aggressive_fixers_enabled(task)):
            fixed_imp += list(_ta_fix.fix_missing_module_exports(ws, fix_text) or [])
        if fixed_imp:
            _agent_log.log_action("executor", "Deterministic import/export fix (final)",
                                  text=json.dumps(fixed_imp, default=str))
            gates = run_gates(ws, task, args.mode, integrity=integ)
            result["gates"] = gates
            if _or is not None and oracle is not None:
                final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
                result["oracle_pre_repair"] = final_oracle["verdict"]
            if _or is not None and corpus is not None:
                final_corpus = _or.replay_corpus(ws, corpus, py=PY)
                result["corpus_pre_repair"] = {
                    "ok": final_corpus["ok"],
                    "regressions": final_corpus["regressions"]}
            gate_failed = (gates.get("hidden", {}).get("exit", 0) != 0
                           or gates.get("visible", {}).get("exit", 0) != 0)
            oracle_failed = final_oracle is not None and not final_oracle["verdict"]["ok"]
            corpus_failed = final_corpus is not None and not final_corpus["ok"]
    # self-repair: a failed hidden gate, a failed production relation or a golden
    # corpus regression earn one bounded executor pass.  Hidden test source is
    # never quoted; relation and corpus evidence describe behaviour.
    repair_needed = (args.mode == "agent" and args.planner == "model"
                     and (gate_failed or oracle_failed or corpus_failed))
    if repair_needed:
        if _deadline_hit():
            return _wall_stop("before_final_repair")
        if not _gpuq_acquire(reason="final repair"):
            result["repair_skipped"] = "gpuq acquire failed before final repair"
            _agent_log.log_error("validator", "GPU reacquire failed",
                                 text=result["repair_skipped"])
            repair_needed = False
    if repair_needed:
        import longscope_twoagent
        tail = hidden_failure_summary(gates.get("hidden"))
        # a failing *visible* test is part of the contract, so its failure tail
        # and source may be quoted; hidden tests are never quoted.
        if gates.get("visible", {}).get("exit", 0) != 0:
            tail += visible_gate_failure_text(ws, gates)
        try:
            _lost_base = longscope_twoagent.lost_symbols_against_baseline(ws, REPO)
        except Exception:
            _lost_base = []
        if _lost_base:
            tail += ("\n\nLOST EXISTING SYMBOLS (regressions from edits; restore them):\n"
                     + "\n".join(f"- {x['path']}: {', '.join(x['lost'])}"
                                 for x in _lost_base[:12]))
        if oracle_failed:
            v = final_oracle["verdict"]
            rel = [f"- invariant {f['id']} failed: {f.get('evidence', '')}"
                   for f in v.get("invariant_failures") or []]
            rel += [f"- delta {f['id']} failed: {f.get('evidence', '')}"
                    for f in v.get("delta_failures") or []]
            if rel:
                tail += "\n\nPRODUCTION RELATIONS (metamorphic oracle):\n" + "\n".join(rel)
            tail += oracle_failed_relation_sources(oracle, v)
            tail += longscope_twoagent.oracle_relation_api_hint(ws, oracle, v)
        if corpus_failed:
            tail += ("\n\nGOLDEN CORPUS REGRESSIONS (must reproduce the old behaviour):\n"
                     + "\n".join(f"- {c}" for c in final_corpus["regressions"]))
        log_name = f"ls2a-{task['id']}-repair" + (f"-a{attempt_idx + 1}" if total > 1 else "")
        result["gates_pre_repair"] = copy.deepcopy(gates)
        _pre_vis = (gates.get("visible") or {}).get("exit")
        _pre_hid = (gates.get("hidden") or {}).get("exit")
        _pre_oracle_ok = None if final_oracle is None else bool(final_oracle["verdict"].get("ok"))
        _pre_corpus_ok = None if final_corpus is None else bool(final_corpus.get("ok"))
        _backup_root = None
        _backup_ws = None
        try:
            _backup_root = Path(tempfile.mkdtemp(prefix="ls-prerepair-", dir=str(ws.parent)))
            _backup_ws = _backup_root / "ws"
            shutil.copytree(ws, _backup_ws, ignore=shutil.ignore_patterns(
                "__pycache__", ".pytest_cache", ".gate-phase.log", ".gate-final.log"))
        except Exception:
            if _backup_root is not None:
                shutil.rmtree(_backup_root, ignore_errors=True)
            _backup_root = _backup_ws = None
        t_repair = time.time()
        rep = longscope_twoagent.repair_once(ws, task, ROOT / "buildchain" / log_name,
                                             tail, gate=gate, runtime=runtime)
        bench["final_repair_model_s"] = round(time.time() - t_repair, 3)
        result["repair"] = rep
        if _deadline_hit():
            if _backup_root is not None:
                shutil.rmtree(_backup_root, ignore_errors=True)
            return _wall_stop("before_final_gates_after_repair")
        t_gates = time.time()
        _gpuq_yield_if_idle(runtime, reason="final gates / oracle (post-repair)")
        gates = run_gates(ws, task, args.mode, integrity=integ)
        bench["final_gates_after_repair_s"] = round(time.time() - t_gates, 3)
        if gates.get("integrity_tampered"):
            result["integrity_tamper"] = (result.get("integrity_tamper") or []) + gates.pop("integrity_tampered")
        if final_oracle is not None:
            t_eval = time.time()
            final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
            bench["final_oracle_eval_s"] = round(
                bench.get("final_oracle_eval_s", 0.0) + time.time() - t_eval, 3)
        if final_corpus is not None:
            t_corpus = time.time()
            final_corpus = _or.replay_corpus(ws, corpus, py=PY)
            bench["final_corpus_replay_s"] = round(
                bench.get("final_corpus_replay_s", 0.0) + time.time() - t_corpus, 3)
        _post_vis = (gates.get("visible") or {}).get("exit")
        _post_hid = (gates.get("hidden") or {}).get("exit")
        _post_oracle_ok = None if final_oracle is None else bool(final_oracle["verdict"].get("ok"))
        _post_corpus_ok = None if final_corpus is None else bool(final_corpus.get("ok"))
        _worse = ((_pre_vis == 0 and _post_vis != 0)
                  or (_pre_hid == 0 and _post_hid != 0)
                  or (_pre_oracle_ok is True and _post_oracle_ok is False)
                  or (_pre_corpus_ok is True and _post_corpus_ok is False))
        if _worse and _backup_ws is not None:
            try:
                _rb_before = _journal.workspace_manifest(ws)
                shutil.rmtree(ws)
                shutil.copytree(_backup_ws, ws, ignore=shutil.ignore_patterns(
                    "__pycache__", ".pytest_cache", ".gate-phase.log", ".gate-final.log"))
                _journal.record_tree_sync(ws, _rb_before, actor="harness",
                                          reason="final_repair_rollback")
                result["repair_rolled_back"] = True
                _agent_log.log_action(
                    "validator", "Final repair rolled back",
                    text="post-repair gates were worse than pre-repair gates; restored workspace")
                gates = run_gates(ws, task, args.mode, integrity=integ)
                result["gates_after_repair"] = gates
                if final_oracle is not None:
                    final_oracle = _or.evaluate(ws, oracle, py=PY, allow_unimplemented=False)
                if final_corpus is not None:
                    final_corpus = _or.replay_corpus(ws, corpus, py=PY)
            except Exception as exc:
                _agent_log.log_error("validator", "Final repair rollback failed",
                                     text=str(exc))
        if _backup_root is not None:
            shutil.rmtree(_backup_root, ignore_errors=True)
        result["gates_after_repair"] = gates
        # The post-repair gates are the authoritative gate state used by
        # compute_outcome(); keep result["gates"] in sync even when a repair
        # fixed (or worsened and rolled back) the pre-repair gates.
        result["gates"] = gates
        _agent_log.log_action(
            "validator", "Final gates (after repair)",
            text="\n".join(f"{k}: exit={v.get('exit')} tail={v.get('tail')}"
                            for k, v in gates.items() if isinstance(v, dict)),
            data=gates)
    if final_oracle is not None:
        result["oracle"] = {"gate": oracle["gate"], "final": final_oracle["verdict"],
                            "classification": oracle["classification"],
                            "results": final_oracle["results"]}
    if final_corpus is not None:
        result["corpus"] = {"ok": final_corpus["ok"],
                            "regressions": final_corpus["regressions"],
                            "deltas": final_corpus["deltas"],
                            "cases": len((corpus or {}).get("cases") or [])}
    oracle_final = (result.get("oracle") or {}).get("final")
    oracle_ok = (oracle_final.get("ok")
                 if isinstance(oracle_final, dict) else None)
    corpus_rec = result.get("corpus")
    corpus_ok = (corpus_rec.get("ok")
                 if isinstance(corpus_rec, dict) else None)
    result["oracle_ok"] = oracle_ok
    result["corpus_ok"] = corpus_ok
    result["red_expected"] = args.mode == "red"
    bench["attempt_wall_s"] = round(time.time() - t_attempt_start, 3)
    result["elapsed_s"] = round(time.time() - t0_attempt, 1)
    _finalize(result)
    if out_path:
        out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def _call_attempt_sync_done(attempt_sync, attempt_idx) -> None:
    _sync_lt_globals()
    if attempt_sync is None:
        return
    try:
        seen = getattr(attempt_sync, "_lt_task_done_ids", None)
        if seen is None:
            seen = set()
            try:
                setattr(attempt_sync, "_lt_task_done_ids", seen)
            except Exception:
                seen = None
        if seen is not None:
            if attempt_idx in seen:
                return
            seen.add(attempt_idx)
    except Exception:
        pass
    try:
        attempt_sync.done(attempt_idx)
    except Exception:
        pass


def _run_attempt(args, base_task: dict, task_dir: Path, planned_text: str,
                 clarifications: list[dict] | None, oracle_base: dict | None,
                 corpus_base: dict | None, attempt_idx: int, total: int,
                 runtime=None, attempt_sync=None) -> dict:
    """Run one attempt and always release its AttemptPhaseSync slot."""
    _sync_lt_globals()
    try:
        return _run_attempt_impl(
            args, base_task, task_dir, planned_text, clarifications,
            oracle_base, corpus_base, attempt_idx, total,
            runtime=runtime, attempt_sync=attempt_sync)
    finally:
        _call_attempt_sync_done(attempt_sync, attempt_idx)

# --- late-bound compatibility proxies (honour lt.* monkeypatches) ---
__phase_unresolved_reason_impl = _phase_unresolved_reason
_phase_unresolved_reason = CallProxy('_phase_unresolved_reason', __phase_unresolved_reason_impl, legacy_name=LEGACY_MODULE)
__describe_unresolved_phase_impl = _describe_unresolved_phase
_describe_unresolved_phase = CallProxy('_describe_unresolved_phase', __describe_unresolved_phase_impl, legacy_name=LEGACY_MODULE)
__unresolved_phase_info_impl = _unresolved_phase_info
_unresolved_phase_info = CallProxy('_unresolved_phase_info', __unresolved_phase_info_impl, legacy_name=LEGACY_MODULE)
__unresolved_phase_from_result_impl = _unresolved_phase_from_result
_unresolved_phase_from_result = CallProxy('_unresolved_phase_from_result', __unresolved_phase_from_result_impl, legacy_name=LEGACY_MODULE)
__agent_deadline_exceeded_impl = _agent_deadline_exceeded
_agent_deadline_exceeded = CallProxy('_agent_deadline_exceeded', __agent_deadline_exceeded_impl, legacy_name=LEGACY_MODULE)
__attempt_out_path_impl = _attempt_out_path
_attempt_out_path = CallProxy('_attempt_out_path', __attempt_out_path_impl, legacy_name=LEGACY_MODULE)
__run_attempt_impl_impl = _run_attempt_impl
_run_attempt_impl = CallProxy('_run_attempt_impl', __run_attempt_impl_impl, legacy_name=LEGACY_MODULE)
__call_attempt_sync_done_impl = _call_attempt_sync_done
_call_attempt_sync_done = CallProxy('_call_attempt_sync_done', __call_attempt_sync_done_impl, legacy_name=LEGACY_MODULE)
__run_attempt_impl = _run_attempt
_run_attempt = CallProxy('_run_attempt', __run_attempt_impl, legacy_name=LEGACY_MODULE)
