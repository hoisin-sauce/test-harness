"""Run/planning orchestration extracted from longscope_twoagent.

The public ``run`` entrypoint creates an explicit RunState/RunContext and
delegates each phase to harness.phase.executor.execute_phase with a
PhaseContext. Legacy globals are synchronized at entry for monkeypatch
compatibility during the incremental refactor.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from harness.config import HarnessConfig
from harness.context import PhaseContext, RunContext, RunState
from harness.phase import executor as _phase_executor
from harness.phase.scope import align_plan_to_task_phases
from harness.prompting.files import declared_targets_manifest

_OWN_NAMES = {
    "run", "_sync_legacy_globals", "_phase_executor", "PhaseContext",
    "RunContext", "RunState", "HarnessConfig", "sys", "time", "Path",
    "__name__", "__file__", "__package__",
}


def _sync_legacy_globals() -> None:
    """Refresh runtime globals from the legacy module (monkeypatch compat)."""
    legacy = sys.modules.get("longscope_twoagent")
    if legacy is None:
        return
    g = globals()
    for k, v in vars(legacy).items():
        if k in _OWN_NAMES or k.startswith("__"):
            continue
        g[k] = v


def run(ws: Path, task: dict, log: Path, max_phases: int | None = None,
        gate=None, n_plan: int = 1400, n_act: int = 2500,
        oracle: dict | None = None, protocol: str = "two-agent",
        clarifications: list[dict] | None = None,
        runtime: SharedRuntime | None = None,
        attempt_sync: AttemptPhaseSync | None = None,
        attempt_id: int | None = None) -> dict:
    # Per-attempt deadline beats the process-global env so parallel attempts
    # cannot race each other's HARNESS_DEADLINE_TS value.
    _sync_legacy_globals()
    run_state = RunState(task=task, phases=list((task or {}).get("phases") or []))
    run_ctx = RunContext.create(ws, task, log, config=HarnessConfig.from_env())
    run_state.started_at = time.time()
    run_state.extras["run_context"] = run_ctx
    run_state.extras["config"] = run_ctx.config.to_public_dict()
    try:
        _DEADLINE_LOCAL.ts = task.get("_deadline_ts")
    except Exception:
        pass
    # a survey answers with <=3 short questions; 1400 tokens was pure waste
    # (measured: every survey hit the cap, ~15 s per phase)
    _an = os.environ.get("HARNESS_ACT_N", "").strip()
    if _an.isdigit() and int(_an) > 0:
        n_act = int(_an)
    _rn = os.environ.get("HARNESS_REPAIR_N", "").strip()
    repair_n = int(_rn) if _rn.isdigit() and int(_rn) > 0 else n_act
    n_survey = int(os.environ.get("HARNESS_SURVEY_N", "400"))
    # plan/survey/planner turns accept ~3.4 tokens/step at depth 8; a shallow
    # draft per request avoids verifying tokens they will not accept
    _jd = os.environ.get("HARNESS_JSON_DRAFT_N", "0")
    draft_json = int(_jd) if _jd.isdigit() and int(_jd) > 0 else None
    kv = os.environ.get("HARNESS_KV", "q8_0")
    mtp = os.environ.get("HARNESS_MTP", "1") != "0"
    # Qwen4-only: planning always uses a transient slot on the same Qwen4
    # executor server; HARNESS_PLANNER=model (legacy Qwen3.5 planner) is ignored.
    # snapshot of the untouched workspace: agent-written tests must fail on it
    base_snap = None
    if gate is not None:
        try:
            bs = ws.parent / (ws.name + "-base")
            if bs.exists():
                shutil.rmtree(bs, ignore_errors=True)
            shutil.copytree(ws, bs, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            base_snap = bs
        except Exception:
            base_snap = None
    planner = "self"
    ctx = int(os.environ.get("HARNESS_CTX", str(DEFAULT_CTX)))
    npar = int(os.environ.get("HARNESS_NP", str(DEFAULT_NP)))
    plan_ngl = int(os.environ.get("HARNESS_PLANNER_NGL", "99"))
    plan_unload = os.environ.get("HARNESS_PLANNER_UNLOAD", "0") == "1"
    use_fork = (kv_unified_enabled()
                and os.environ.get("HARNESS_RADIX_FORK", "1") != "0")
    # Qwen4 planner calls use the thinking-enabled chat template by default
    # (the same path as the design stage); set HARNESS_PLANNER_THINKING=0 to
    # restore raw '{'-prefill JSON calls for phase directives/plans.
    planner_thinking = os.environ.get("HARNESS_PLANNER_THINKING", "1") != "0"
    planner_reasoning_extra = int(os.environ.get("HARNESS_PLANNER_REASONING_EXTRA", "1600"))
    own_runtime = None
    if runtime is None:
        own_runtime = SharedRuntime(ctx=ctx, npar=npar, planner=planner, log=log,
                                    kv=kv, mtp=mtp, plan_ngl=plan_ngl,
                                    plan_unload=plan_unload)
        own_runtime.start()
        runtime = own_runtime
    planner = runtime.planner
    port = runtime.port
    plan_port = port if planner == "self" else runtime.plan_port
    worker_lease = None
    out = {"protocol": ("design" if protocol == "design"
                        else "resume" if protocol == "resume" else "two-agent"),
           "calls": [], "phases": []}
    timings: dict = {"totals": {}, "subtotals": {}, "phases": []}
    timings_lock = threading.Lock()
    out["timings"] = timings
    run_prefetch_jobs: list[PrefetchJob] = []
    run_t0 = time.time()
    phase_wave = 0
    stage_barriers_on = os.environ.get("HARNESS_STAGE_BARRIER", "1") != "0"

    def _add_t(bucket: str, name: str, dt: float) -> float:
        with timings_lock:
            target = timings[bucket]
            target[name] = round(float(target.get(name, 0.0)) + float(dt), 3)
        return float(dt)

    _or = None
    if oracle:
        import oracle as _oracle_module
        _or = _oracle_module

    def plan_up():
        if planner == "self":
            return runtime.exec_proc
        proc = runtime.plan_up()
        out["planner_restarts"] = runtime.planner_restarts
        if runtime.planner_load_s is not None:
            out["planner_load_s"] = runtime.planner_load_s
        return proc

    def plan_down():
        """Free the planner's VRAM so the executor's weights can migrate back."""
        if planner == "model" and plan_unload:
            runtime.plan_down()

    worker_slot_ref: list[int | None] = [None]

    def planner_call(messages: list[dict], n_predict: int, draft_n: int | None = None,
                     *, design: bool = False, fallback_slot: int | None = None,
                     stage: str = "planner", role: str = "planner", phase=None) -> dict:
        def _self_call(pslot, msgs, n):
            if design:
                if (len(msgs) > 2
                        and os.environ.get("HARNESS_DESIGN_REASONING", "1") == "0"):
                    return chat_raw_transcript(port, msgs, n, draft_n=draft_n,
                                               slot=pslot)
                return chat_for_design(port, msgs, n,
                                       draft_n=draft_n, slot=pslot)
            if planner_thinking:
                return chat_reasoning(
                    port, msgs, max(1, int(n) + planner_reasoning_extra),
                    draft_n=draft_n, slot=pslot)
            if len(msgs) > 2:
                return chat_raw_transcript(port, msgs, n, draft_n=draft_n,
                                           slot=pslot)
            return chat(port, msgs, n, draft_n=draft_n, slot=pslot)

        if planner == "self":
            lease = None
            pslot = None
            try:
                # Prefer a free slot so the worker's cached executor prefix is
                # not disturbed.  With all N slots held by workers, fall back
                # to the caller's own worker slot: all 8 slots stay in use and
                # planner calls cannot deadlock waiting for a slot.
                lease = runtime.pool.acquire(timeout=0)
                pslot = lease.slot
            except TimeoutError:
                pslot = fallback_slot if fallback_slot is not None else worker_slot_ref[0]
            try:
                return chat_messages_with_tools(
                    ws, messages, n_predict,
                    lambda msgs, n: _self_call(pslot, msgs, n),
                    stage=stage, role=role, phase=phase)
            finally:
                if lease is not None:
                    lease.release()
        with runtime.planner_lock:
            plan_up()
            try:
                def _model_call(msgs, n):
                    if design:
                        if (len(msgs) > 2
                                and os.environ.get("HARNESS_DESIGN_REASONING", "1") == "0"):
                            return chat_raw_transcript(plan_port, msgs, n,
                                                       draft_n=draft_n)
                        return chat_for_design(plan_port, msgs, n, draft_n=draft_n)
                    if len(msgs) > 2:
                        return chat_raw_transcript(plan_port, msgs, n,
                                                   draft_n=draft_n)
                    return chat(plan_port, msgs, n, draft_n=draft_n)
                return chat_messages_with_tools(
                    ws, messages, n_predict, _model_call,
                    stage=stage, role=role, phase=phase)
            finally:
                plan_down()

    run_checkpoints: dict = {}
    all_checkpoints: list[Path] = []
    try:
        worker_lease = runtime.pool.acquire()
        exec_slot = worker_lease.slot
        worker_slot_ref[0] = exec_slot
        out["planner_mode"] = planner
        out["n_parallel"] = runtime.npar
        out["slot"] = exec_slot
        out["planner_ngl"] = plan_ngl
        out["planner_unload"] = plan_unload
        out["planner_thinking"] = bool(planner_thinking and planner == "self")
        out["planner_reasoning_extra"] = planner_reasoning_extra
        if deadline_passed():
            out["max_wall_exceeded"] = True
            out["exhausted_budget"] = True
            _events.emit("deadline", stage="before_planning")
            _agent_log.log_action(
                "harness", "Deadline exceeded before planning",
                text="HARNESS_DEADLINE_TS already passed; stopping before model calls",
                data={"max_wall_exceeded": True, "exhausted_budget": True})
            return out

        design_prime_holder = {"info": None}

        def design_prime_fn(messages, n_subagents):
            if planner != "self" or runtime is None or not use_fork:
                return None
            try:
                free = [s for s in runtime.pool.available if s != exec_slot]
                if not free:
                    return None
                t0 = time.time()
                # Prefill only: chat_for_design would add 1600 reasoning tokens.
                if os.environ.get("HARNESS_DESIGN_REASONING", "1") != "0":
                    reply = chat_reasoning(port, messages, 1, draft_n=draft_json, slot=exec_slot)
                else:
                    reply = chat(port, messages, 1, draft_n=draft_json, slot=exec_slot)
                forks = [{"slot": int(slot), **slot_fork(port, slot, exec_slot)}
                         for slot in free]
                info = {"ok": all(f.get("ok") for f in forks) if forks else True,
                        "template_slot": int(exec_slot),
                        "slots": [f["slot"] for f in forks],
                        "fork": forks,
                        "prompt_n": (reply.get("timings") or {}).get("prompt_n"),
                        "elapsed_s": round(time.time() - t0, 3)}
                design_prime_holder["info"] = info
                _add_t("subtotals", "design_prime", time.time() - t0)
                return info
            except Exception as exc:
                return {"ok": False, "error": str(exc)[:200]}
        prefix = pack(ws, pack_list(task))
        spec = "\n".join(task.get("spec", []))
        planned = planned_changes_block(task.get("planned_changes") or "")
        files_list = "\n".join(f"- {f}" for f in task.get("required_files", []))

        design = None
        if protocol == "resume":
            resume_phases = task.get("_resume_phases")
            if not isinstance(resume_phases, list) or not resume_phases:
                resume_phases = sorted(task.get("phases") or [], key=_phase_sort_key)
            planned = {"phases": resume_phases,
                       "invariants": task.get("_resume_invariants") or []}
            out["plan"] = planned
            out["resume_from_checkpoint"] = True
            out["calls"].append({"stage": "resume-plan", "role": "planner",
                                 "phases": [p.get("id") for p in resume_phases]})
            phases = sorted(planned["phases"], key=_phase_sort_key)
        elif protocol == "design":
            # design mode: D1 requirements -> D2 tests -> D3 phases, validated
            # by the adversarial loop before any code is touched
            import design as _design
            out["design_reasoning"] = os.environ.get("HARNESS_DESIGN_REASONING", "1") != "0"
            if out["design_reasoning"]:
                out["design_reasoning_extra"] = int(
                    os.environ.get("HARNESS_DESIGN_REASONING_EXTRA", "1600"))
            t_design = time.time()
            if planner == "model":
                # The 9B planner is a single-slot server; serialize its calls
                # across parallel attempts and keep it loaded for the stage.
                runtime.planner_lock.acquire()
                plan_up()
            try:
                if planner == "model":
                    def _design_model_call(m, nn):
                        if (len(m) > 2
                                and os.environ.get("HARNESS_DESIGN_REASONING", "1") == "0"):
                            return chat_raw_transcript(plan_port, m, nn,
                                                       draft_n=draft_json)
                        return chat_for_design(plan_port, m, nn,
                                               draft_n=draft_json)
                    design_chat = lambda msgs, n: chat_messages_with_tools(
                        ws, msgs, n, _design_model_call,
                        stage="design stage", role="designer")
                else:
                    design_chat = lambda msgs, n: planner_call(
                        msgs, n, draft_n=draft_json, design=True,
                        stage="design stage", role="designer")
                design_res = _design.run_design_stage(
                    ws, task,
                    design_chat,
                    supervisor=os.environ.get("HARNESS_DESIGN_SUPERVISOR", "1") != "0",
                    max_rounds=int(os.environ.get("HARNESS_DESIGN_ROUNDS", "3")),
                    clarifications=clarifications,
                    fanout=int(os.environ.get("HARNESS_DESIGN_FANOUT", "8")),
                    parallel_ok=lambda: (planner == "self"
                                         and len(runtime.pool.available) > 0),
                    prime_fn=design_prime_fn)
            finally:
                if planner == "model":
                    plan_down()
                    runtime.planner_lock.release()
            _add_t("totals", "design", time.time() - t_design)
            out["design"] = design_res
            if design_prime_holder["info"] is not None:
                out["design_prime"] = design_prime_holder["info"]
            design = design_res.get("design") if design_res.get("status") == "satisfied" else None
            planned = {"phases": (design or {}).get("phases") or [],
                       "invariants": (design or {}).get("invariants") or []}
            out["plan"] = planned
            out["calls"].append(
                {"stage": "design", "role": "planner",
                 "requirements": len((design or {}).get("requirements") or []),
                 "tests": len((design or {}).get("tests") or []),
                 "phases": len(planned["phases"]),
                 "status": design_res.get("status"), "rounds": design_res.get("rounds"),
                 "supervisor_kept": (design_res.get("supervisor") or {}).get("kept"),
                 "elapsed_s": design_res.get("elapsed_s")})
            if design_res.get("status") != "satisfied":
                out["plan_error"] = (
                    f"design {design_res.get('status')}: "
                    + "; ".join(f"{f.get('id')}:{str(f.get('evidence', ''))[:80]}"
                                for f in (design_res.get("failures") or [])[:3]))
                return out
            phases = sorted(planned["phases"], key=_phase_sort_key)
        else:
            # the planner writes the phase list, so it needs the module inventory too
            plan_ctx = module_manifest(ws)
            plan_ctx = declared_targets_manifest(ws, task) + plan_ctx
            plan_task_phases = task.get("phases") if isinstance(task.get("phases"), list) else []
            required_plan_phases = len(plan_task_phases) if plan_task_phases else 3
            if plan_task_phases:
                phase_ids = [p.get("id") for p in plan_task_phases
                             if isinstance(p, dict)]
                phase_req = (
                    f"Return a \"phases\" array with EXACTLY {required_plan_phases} "
                    f"phases using the supplied TASK PHASE ids {phase_ids} in the "
                    "same order, preserving each phase goal, files and depends_on.\n\n")
            else:
                phase_req = (
                    "Return a \"phases\" array with 3-5 ordered phases; each phase "
                    "must have id, goal, files and depends_on.\n\n")
            plan_msg = (phase_req + f"TASK:\n{spec}\n\n{task_phases_text(task)}\n\n{planned}{plan_ctx}"
                        f"FILES (task-required; include all, plus other existing modules from the manifest when needed):\n{files_list}")

            def _plan_validation_error(p) -> str | None:
                if not isinstance(p, dict):
                    return "plan JSON must be an object"
                phases = p.get("phases")
                if not isinstance(phases, list) or len(phases) < required_plan_phases:
                    return (f"plan JSON missing a >={required_plan_phases} "
                            "phase list")
                for item in phases:
                    if not isinstance(item, dict):
                        return "plan phase entry must be an object"
                    files = item.get("files")
                    if files is not None:
                        if not isinstance(files, list):
                            return "plan phase files must be a list"
                        for f in files:
                            if not isinstance(f, str) or not f.strip():
                                return "plan phase file path must be a non-empty string"
                            echo = is_template_echo_edit({"path": f})
                            if echo:
                                return f"plan contains template {echo}"
                    deps = item.get("depends_on")
                    if deps is not None and not isinstance(deps, list):
                        return "plan phase depends_on must be a list"
                return None

            def plan_ok(p) -> bool:
                return _plan_validation_error(p) is None

            n_plan_phases = max(n_plan, 2000)   # a 4-phase plan truncates at 1400
            t_planning = time.time()
            rp = _safe_model_reply(
                planner_call,
                [{"role": "system", "content": PLAN_PHASES_SYS},
                 {"role": "user", "content": plan_msg}],
                n_plan_phases, draft_n=draft_json,
                stage="Phase plan (initial)", role="planner")
            tp = rp.get("timings", {})
            planned = json_obj_lenient(rp.get("content") or "")
            _agent_log.log_model(
                "planner", "Phase plan (initial)", rp.get("content") or "",
                reasoning=rp.get("reasoning") or "", prompt_chars=len(PLAN_PHASES_SYS) + len(plan_msg),
                timings=tp, extra={"parsed_ok": plan_ok(planned)})
            if not plan_ok(planned):
                # a reply that parses but has no phases is still a failed plan: say
                # exactly what shape is required instead of silently using task.json
                rp = _safe_model_reply(
                    planner_call,
                    [{"role": "system", "content": PLAN_PHASES_SYS},
                     {"role": "user", "content": plan_msg +
                      "\n\nYour previous reply was not a plan. It must have a \"phases\""
                      f" array with at least {required_plan_phases} objects."
                      + (" TASK PHASES were supplied: keep exactly those phases, ids, goals,"
                         " file ownership, dependencies and order."
                         if plan_task_phases else "")
                      + " Reply with ONLY this shape:\n"
                      '{"phases":[{"id":1,"goal":"short goal","files":["relative/path.py"],'
                      '"depends_on":[]}],"invariants":["one line"]}'
                      "\nKeep every goal to 6 words and at most 2 files."}],
                    n_plan_phases, draft_n=draft_json)
                planned = json_obj_lenient(rp.get("content") or "")
                tp = rp.get("timings", tp)
                _agent_log.log_model(
                    "planner", "Phase plan — retry after invalid shape",
                    rp.get("content") or "", reasoning=rp.get("reasoning") or "",
                    prompt_chars=len(PLAN_PHASES_SYS) + len(plan_msg), timings=tp,
                    extra={"parsed_ok": plan_ok(planned), "retry": True})
            out["goal_plan_raw"] = (rp.get("content") or "")[:400]
            plan_valid = plan_ok(planned)
            out["plan_error"] = _plan_validation_error(planned) if not plan_valid else None
            planned = planned if (isinstance(planned, dict) and plan_valid) else {}
            if planned and plan_task_phases:
                planned, _plan_aligned = align_plan_to_task_phases(
                    planned, plan_task_phases)
                out["plan_normalized"] = bool(_plan_aligned)
                if _plan_aligned:
                    out["plan_normalization"] = "aligned_to_task_phases"
            out["plan"] = planned
            out["calls"].append({"stage": "plan-phases", "role": "planner",
                                 "prompt_n": tp.get("prompt_n"), "predicted_n": tp.get("predicted_n"),
                                 "ok": bool(planned)})
            phases = sorted(planned.get("phases", []) or [],
                            key=_phase_sort_key)
            if not phases:
                phases = sorted(task.get("phases", []) or [],
                                key=_phase_sort_key)
                out["plan_fallback"] = True
                _agent_log.log_action("validator", "Phase plan invalid; fell back to task phases",
                                      data={"plan_error": out.get("plan_error")})
            _add_t("totals", "planning", time.time() - t_planning)
        if max_phases and protocol != "design":
            # the validated design is the authority on its phase count
            phases = phases[:max_phases]
        plan_down()   # executor owns the whole GPU from here on this phase

        req_by = {str(r.get("id")): r for r in (design or {}).get("requirements") or []
                  if isinstance(r, dict)}
        test_by = {str(t.get("id")): t for t in (design or {}).get("tests") or []
                   if isinstance(t, dict)}

        def design_phase_text(ph: dict) -> str:
            if not design:
                return ""
            lines = []
            contract = design.get("api_contract")
            if isinstance(contract, dict) and contract.get("exports"):
                lines.append("DESIGN API CONTRACT (binding):")
                try:
                    lines.append(json.dumps(contract, separators=(",", ":"))[:4000])
                except Exception:
                    pass
            invs = design.get("invariants")
            if isinstance(invs, list) and invs:
                lines.append("DESIGN INVARIANTS (binding):")
                for inv in invs[:12]:
                    if isinstance(inv, dict):
                        refs = inv.get("contract_refs") or inv.get("covers") or []
                        lines.append(
                            f"- {inv.get('id', '')}: {inv.get('statement') or inv.get('text') or ''}"
                            + (f" [api: {', '.join(str(x) for x in refs)}]" if refs else ""))
                    elif isinstance(inv, str) and inv.strip():
                        lines.append(f"- {inv.strip()}")
            clauses = [str(c) for c in (ph.get("clauses") or [])]
            if clauses:
                lines.append("DESIGN CLAUSES:")
                for c in clauses:
                    lines.append(f"- {c}: {(req_by.get(c) or {}).get('text', '')}")
            tids = [str(t) for t in (ph.get("tests") or [])]
            if tids:
                lines.append("DESIGNED TESTS (implement exactly these):")
                for t in tids:
                    d = test_by.get(t) or {}
                    lines.append(f"- {t} [{d.get('kind', '')}] (requires {d.get('requirement', '')}) "
                                 f"target={d.get('target', '')}: {d.get('assertion', '')}")
            return ("\n".join(lines) + "\n") if lines else ""

        _events.emit("plan", source=("design" if design else "plan-phases"),
                     phases=[{"id": p.get("id"), "goal": p.get("goal")} for p in phases])
        def build_common_base(ws_snapshot, ph=None, phases=None):
            t_ctx = time.time()
            common = build_common_context(ws_snapshot, task, spec, planned,
                                          phase=ph, phases=phases)
            _add_t("totals", "context_build", time.time() - t_ctx)
            return common

        def build_phase_base(common, ph):
            base = common + f"PHASE {ph.get('id')}: {ph.get('goal')}\n"
            if design:
                base += design_phase_text(ph)
            return base

        run_checkpoints["last_good"] = snapshot_workspace_checkpoint(ws, "initial-good")
        all_checkpoints.append(run_checkpoints["last_good"])
        # Run-scoped: once any turn invents a bad path, keep the path-restricted
        # edit grammar active for the rest of the run (not just that phase).
        bad_path_seen = False

        def execute_phase(ph, ws, exec_slot, base, stage_gate=None,
                          next_phase=None, prefetched=None, checkpoints=None):
            nonlocal bad_path_seen
            pc = PhaseContext(phase_id=ph.get("id"),
                              phase_paths=list(ph.get("files") or []))
            run_state.timings = timings
            run_state.results.setdefault("phase_contexts", {})[str(pc.phase_id)] = pc
            run_state.shared.update({
                "run_checkpoints": run_checkpoints,
                "all_checkpoints": all_checkpoints,
                "task": task,
                "phases": phases,
                "protocol": protocol,
                "n_act": n_act,
                "timings_lock": timings_lock,
                "timings": timings,
                "runtime": runtime,
                "port": port,
                "design": design,
                "n_survey": n_survey,
                "draft_json": draft_json,
                "_add_t": _add_t,
                "planner_call": planner_call,
                "spec": spec,
                "planned": planned,
                "n_plan": n_plan,
                "oracle": oracle,
                "gate": gate,
                "run_prefetch_jobs": run_prefetch_jobs,
                "build_phase_base": build_phase_base,
                "build_common_base": build_common_base,
                "base_snap": base_snap,
                "_or": _or,
                "out": out,
                "repair_n": repair_n,
                "test_by": test_by,
                "done_ids": done_ids,
                "bad_path_seen": bad_path_seen,
                "req_by": req_by,
            })
            res = _phase_executor.execute_phase(
                ph, ws, exec_slot, base, stage_gate=stage_gate,
                next_phase=next_phase, prefetched=prefetched,
                checkpoints=checkpoints, run_state=run_state, phase_ctx=pc)
            bad_path_seen = bool(run_state.shared.get("bad_path_seen", bad_path_seen))
            if isinstance(res, dict) and res.get("phase") is not None:
                run_state.results.setdefault("phases", {})[str(ph.get("id"))] = res["phase"]
            return res

        def _merge_phase_result(res):
            out["calls"].extend(res.get("calls") or [])
            for key in ("agent_tests", "oracle_phases", "corpus_phases",
                        "mutation", "mutation_strengthened"):
                if res.get(key):
                    out.setdefault(key, []).extend(res[key])
            authored = (res.get("phase") or {}).get("harness_authored")
            if authored:
                out.setdefault("harness_authored", []).extend(authored)
            gfd = (res.get("phase") or {}).get("gate_fix_diagnostics")
            if gfd:
                out.setdefault("gate_fix_diagnostics", []).extend(gfd)
            out["phases"].append(res["phase"])

        _branch_snapshot = branch_snapshot
        _copy_branch_changes = merge_branch_changes
        _validate_merged_tree = validate_merged_tree
        impl_branch_cap = max(1, int(os.environ.get("HARNESS_IMPL_BRANCHES", "8")))
        parent_mode = bool(use_fork and runtime is not None
                           and getattr(runtime, "parent_slot", None) is not None)
        done_ids: set[str] = set()
        pending = list(phases)
        outer_prefetch_state: dict = {"handoff": None}

        def _next_phase_for(ph):
            rem = [p for p in pending if p is not ph
                   and p.get("id") != ph.get("id")]
            if not rem:
                return None
            satisfied = set(done_ids) | {str(ph.get("id"))}
            ready_rem = [p for p in rem
                         if all(str(d) in satisfied
                                for d in (p.get("depends_on") or []))]
            cand = ready_rem or rem
            if os.environ.get("HARNESS_PHASE_SORT", "1") != "0":
                def _key(p):
                    fs = sorted(str(f).replace("\\", "/")
                                for f in (p.get("files") or []) if str(f).strip())
                    first = fs[0] if fs else ""
                    dirp = first.rsplit("/", 1)[0] if "/" in first else ""
                    return (dirp, first, int(p.get("id", 0) or 0))
                cand = sorted(cand, key=_key)
            return cand[0] if cand else None

        def _promote_last_good(ph, rec) -> Path | None:
            rec = rec or {}
            if (rec.get("unresolved") or rec.get("repair_aborted")
                    or rec.get("merge_conflicts")
                    or rec.get("merge_validation_errors")
                    or rec.get("merge_skipped")):
                return None
            gate_rec = rec.get("gate")
            if isinstance(gate_rec, dict) and gate_rec.get("exit", 0) != 0:
                return None
            oracle_rec = rec.get("oracle")
            if isinstance(oracle_rec, dict) and not oracle_rec.get("ok", True):
                return None
            root = snapshot_workspace_checkpoint(ws, f"phase{ph.get('id')}-good")
            all_checkpoints.append(root)
            old = run_checkpoints.get("last_good")
            run_checkpoints["last_good"] = root
            _events.emit("checkpoint_promoted", phase=ph.get("id"),
                         reason="phase_green")
            _agent_log.log_action(
                "harness", f"Phase {ph.get('id')} last_good checkpoint updated",
                text=str(root.name), phase=ph.get("id"))
            if old is not None and old != root:
                try:
                    all_checkpoints.remove(old)
                except ValueError:
                    pass
                cleanup_workspace_checkpoint(old)
            return root

        def _post_phase(ph, res, promote_good: bool = True) -> bool:
            """Record phase metrics, fail-fast and deadline stopping."""
            h = res.get("prefetch_handoff")
            if h is not None:
                old = outer_prefetch_state.get("handoff")
                if old is not None and old.get("job") is not h.get("job"):
                    _discard_prefetch_job(old.get("job"), wait_grace=0.0)
                outer_prefetch_state["handoff"] = h
            rec = res.get("phase") or {}
            if rec.get("prefetch"):
                out.setdefault("prefetch_metrics", []).append(
                    {"phase": ph.get("id"), **rec["prefetch"]})
            if promote_good:
                _promote_last_good(ph, rec)
            if rec.get("unresolved"):
                if fail_fast_phase_enabled():
                    info = {
                        "phase": ph.get("id"),
                        "gate_exit": (rec.get("gate") or {}).get("exit"),
                        "oracle_ok": (rec.get("oracle") or {}).get("ok"),
                        "reason": (rec.get("reason") or
                                   rec.get("repair_aborted") or
                                   "phase still failing after repair budget"),
                    }
                    out["unresolved_phase"] = info
                    _events.emit("unresolved_phase", **info)
                    _agent_log.log_action(
                        "harness", "Fail-fast: stopping remaining phases",
                        text=json.dumps(info), data=info)
                    return True
            if deadline_passed() or out.get("max_wall_exceeded"):
                out["max_wall_exceeded"] = True
                out["exhausted_budget"] = True
                _events.emit("deadline", stage="after_phase", phase=ph.get("id"))
                _agent_log.log_action(
                    "harness", "Deadline exceeded after phase",
                    text=f"phase {ph.get('id')} deadline passed; stopping pending phases",
                    data={"phase": ph.get("id"), "max_wall_exceeded": True})
                return True
            return False

        def _begin_wave(n_branches: int):
            nonlocal phase_wave
            if attempt_sync is None or attempt_id is None:
                return None
            attempt_sync.begin_wave(attempt_id, phase_wave, n_branches)
            adapter = (_AttemptStageAdapter(attempt_sync, attempt_id, phase_wave)
                       if stage_barriers_on else None)
            phase_wave += 1
            return adapter

        while pending:
            if deadline_passed():
                out["max_wall_exceeded"] = True
                out["exhausted_budget"] = True
                _events.emit("deadline", stage="before_phase",
                             pending=[p.get("id") for p in pending])
                _agent_log.log_action(
                    "harness", "Deadline exceeded before phase",
                    text=f"pending phases stopped: {[p.get('id') for p in pending]}",
                    data={"pending": [p.get("id") for p in pending],
                          "max_wall_exceeded": True})
                break
            ready = [p for p in pending
                     if all(str(d) in done_ids for d in (p.get("depends_on") or []))]
            if not ready:
                ready = [pending[0]]
            if os.environ.get("HARNESS_PHASE_SORT", "1") != "0":
                ready = sorted(ready, key=_phase_ready_sort_key)
            free_now = len(runtime.pool.available) if runtime is not None else 0
            slot_cap = (1 + free_now) if (parent_mode or not use_fork) else free_now
            max_branches = max(1, min(impl_branch_cap, slot_cap, len(ready)))
            batch = []
            used_files: set[str] = set()
            for p in ready:
                if len(batch) >= max_branches:
                    break
                files = {str(f).replace("\\", "/") for f in (p.get("files") or []) if str(f).strip()}
                if batch and (files & used_files):
                    continue
                batch.append(p)
                used_files |= files
            if not batch:
                batch = [ready[0]]
            if len(batch) == 1:
                ph = batch[0]
                common = build_common_base(ws, ph)
                wave_gate = _begin_wave(1)
                handoff_in = outer_prefetch_state.get("handoff")
                outer_prefetch_state["handoff"] = None
                try:
                    res = execute_phase(ph, ws, exec_slot,
                                        build_phase_base(common, ph),
                                        stage_gate=wave_gate,
                                        next_phase=_next_phase_for(ph),
                                        prefetched=handoff_in,
                                        checkpoints=run_checkpoints)
                except BaseException:
                    if handoff_in is not None:
                        _discard_prefetch_job(handoff_in.get("job"), wait_grace=0.0)
                    if wave_gate is not None:
                        wave_gate.abort()
                    raise
                _merge_phase_result(res)
                done_ids.add(str(ph.get("id")))
                pending.remove(ph)
                if _post_phase(ph, res):
                    break
                continue
            if outer_prefetch_state.get("handoff") is not None:
                _discard_prefetch_job(outer_prefetch_state["handoff"].get("job"),
                                      wait_grace=0.0)
                outer_prefetch_state["handoff"] = None
            extra_leases = []
            basefile = None
            branches = []
            slots = []
            fork_infos = []
            restore_infos = []
            used_fork_here = False
            stop_after_parallel = False
            try:
                need_leases = (len(batch) - 1) if (parent_mode or not use_fork) else len(batch)
                for _ in range(need_leases):
                    try:
                        extra_leases.append(runtime.pool.acquire(timeout=0))
                    except TimeoutError:
                        break
                if len(extra_leases) < need_leases:
                    if parent_mode or not use_fork:
                        batch = batch[:1 + len(extra_leases)]
                    else:
                        batch = batch[:len(extra_leases)]
                if len(batch) <= 1:
                    for lease in extra_leases:
                        lease.release()
                    extra_leases = []
                    if not batch:
                        ph = ready[0]
                    else:
                        ph = batch[0]
                    common = build_common_base(ws, ph)
                    wave_gate = _begin_wave(1)
                    handoff_in = outer_prefetch_state.get("handoff")
                    outer_prefetch_state["handoff"] = None
                    try:
                        res = execute_phase(ph, ws, exec_slot,
                                            build_phase_base(common, ph),
                                            stage_gate=wave_gate,
                                            next_phase=_next_phase_for(ph),
                                            prefetched=handoff_in,
                                            checkpoints=run_checkpoints)
                    except BaseException:
                        if handoff_in is not None:
                            _discard_prefetch_job(handoff_in.get("job"), wait_grace=0.0)
                        if wave_gate is not None:
                            wave_gate.abort()
                        raise
                    _merge_phase_result(res)
                    done_ids.add(str(ph.get("id")))
                    pending.remove(ph)
                    stop_after_phase = _post_phase(ph, res)
                    if stop_after_phase:
                        break
                    continue
                common = build_common_base(ws, None, batch)
                basefile = (f"base_{hashlib.sha256(common.encode('utf-8')).hexdigest()[:16]}"
                            f"_{batch[0].get('id')}.bin")
                prime_prompt = (EXECUTOR_SYS.strip() + "\n\n" + common).strip()
                t_prime = time.time()
                template_slot = exec_slot
                try:
                    lru_fn = getattr(runtime, "lru_evict_idle_slots", None)
                    if callable(lru_fn):
                        lru_info = lru_fn(pinned_slots={exec_slot, template_slot})
                        if lru_info.get("evicted"):
                            _events.emit("lru_evict", phase=[p.get("id") for p in batch],
                                         evicted=lru_info.get("evicted"))
                except Exception:
                    pass
                if parent_mode:
                    used_fork_here = True
                    template_slot = runtime.parent_slot
                    slots = [exec_slot] + [lease.slot for lease in extra_leases]
                    fan = runtime.prime_and_fork_from_parent(slots, prime_prompt, basefile)
                elif use_fork:
                    used_fork_here = True
                    slots = [lease.slot for lease in extra_leases]
                    fan = prime_base_for_slots(port, template_slot, slots, prime_prompt,
                                               basefile, use_fork=True)
                else:
                    slots = [exec_slot] + [lease.slot for lease in extra_leases]
                    fan = prime_base_for_slots(port, exec_slot, slots[1:], prime_prompt,
                                               basefile, use_fork=False)
                prime_res = fan["prime"]
                mode = fan["mode"]
                fork_infos = fan["fork"]
                restore_infos = fan["restore"]
                _add_t("subtotals", "primed_base", time.time() - t_prime)
                _events.emit("primed_base", phases=[p.get("id") for p in batch],
                             mode=mode, slots=slots, template_slot=template_slot,
                             cache_hit=fan.get("cache_hit"),
                             ok=bool(prime_res.get("ok")),
                             prime_s=prime_res.get("prime_s"),
                             save_s=prime_res.get("save_s"),
                             restore_s=[r.get("elapsed_s") for r in restore_infos],
                             fork_s=[f.get("elapsed_s") for f in fork_infos],
                             prompt_n=prime_res.get("prompt_n"),
                             error=prime_res.get("error"))
                _agent_log.log_action(
                    "harness", "Primed base context",
                    text=(f"phases={[p.get('id') for p in batch]} slots={slots} "
                          f"mode={mode} cache_hit={fan.get('cache_hit')} "
                          f"ok={prime_res.get('ok')} "
                          f"prime_s={prime_res.get('prime_s')} "
                          f"save_s={prime_res.get('save_s')}"),
                    data={"phases": [p.get("id") for p in batch], "slots": slots,
                          "mode": mode, "template_slot": template_slot,
                          "cache_hit": fan.get("cache_hit"),
                          "prime": prime_res, "fork": fork_infos,
                          "restore": restore_infos})
                branch_base_snapshot = _branch_snapshot(ws)
                for p in batch:
                    bdir = Path(tempfile.mkdtemp(prefix=ws.name + "-ph-", dir=str(ws.parent))) / "ws"
                    shutil.copytree(ws, bdir, ignore=shutil.ignore_patterns(
                        "__pycache__", ".pytest_cache"))
                    branches.append(bdir)

                stage_gate = _begin_wave(len(batch))
                if stage_gate is None and stage_barriers_on and len(batch) > 1:
                    stage_gate = StageGate(len(batch), timeout=float(
                        os.environ.get("HARNESS_STAGE_BARRIER_TIMEOUT", "600")))

                def _run_branch(item):
                    p, bws, slot = item
                    try:
                        return execute_phase(
                            p, bws, slot, build_phase_base(common, p),
                            stage_gate=stage_gate,
                            checkpoints={"last_good": run_checkpoints.get("last_good")})
                    except BaseException:
                        if stage_gate is not None:
                            stage_gate.abort()
                        raise

                with ThreadPoolExecutor(max_workers=len(batch)) as ex:
                    results = list(ex.map(_run_branch, zip(batch, branches, slots)))
                if stage_gate is not None:
                    summary = stage_gate.summary()
                    out.setdefault("stage_barriers", []).append(
                        {"phases": [p.get("id") for p in batch], **summary})
                    _events.emit("stage_barrier", phases=[p.get("id") for p in batch],
                                 **summary)
                all_branches_resolved = True
                for p, bws, res in zip(batch, branches, results):
                    phase_rec = res.setdefault("phase", {})
                    unresolved_branch = bool(phase_rec.get("unresolved"))
                    merge_unresolved = os.environ.get(
                        "HARNESS_MERGE_UNRESOLVED", "0").strip().lower() in (
                            "1", "true", "yes", "on")
                    if unresolved_branch and not merge_unresolved:
                        phase_rec["merge_skipped"] = "branch phase unresolved"
                        merge_info = {"copied": [], "deleted": [],
                                      "conflicts": [], "skipped": "unresolved_branch"}
                    else:
                        merge_info = _copy_branch_changes(bws, ws, branch_base_snapshot)
                    phase_rec["merged_files"] = merge_info["copied"]
                    phase_rec["merged_deleted"] = merge_info.get("deleted") or []
                    if merge_info.get("conflicts"):
                        phase_rec["merge_conflicts"] = merge_info["conflicts"]
                        phase_rec["unresolved"] = True
                        phase_rec["reason"] = (
                            "parallel merge conflict: "
                            + ", ".join(c["path"] for c in merge_info["conflicts"][:6]))
                    merged_problems = _validate_merged_tree(ws)
                    if merged_problems:
                        phase_rec["merge_validation_errors"] = merged_problems
                        phase_rec["unresolved"] = True
                        phase_rec["reason"] = (
                            phase_rec.get("reason") or
                            "merged workspace validation failed: "
                            + "; ".join(merged_problems[:4]))
                    if phase_rec.get("unresolved"):
                        all_branches_resolved = False
                    _merge_phase_result(res)
                    if _post_phase(p, res, promote_good=False):
                        stop_after_parallel = True
                    shutil.rmtree(bws.parent, ignore_errors=True)
                if (all_branches_resolved
                        and not any((r.get("phase") or {}).get("unresolved")
                                    for r in results)):
                    _promote_last_good(
                        batch[-1],
                        {"gate": {"exit": 0}, "oracle": {"ok": True}})
                for p in batch:
                    done_ids.add(str(p.get("id")))
                    pending.remove(p)
            finally:
                if used_fork_here and runtime is not None:
                    # release branch sequence references; shared prefix cells stay
                    # owned by the template/worker slot until it is overwritten.
                    for slot in slots:
                        try:
                            slot_action(port, slot, "erase", "", timeout=60.0)
                        except Exception:
                            pass
                for lease in extra_leases:
                    lease.release()
                if basefile and runtime is not None and not parent_mode:
                    try:
                        (runtime.slot_save_dir / basefile).unlink()
                    except OSError:
                        pass
                for bdir in branches:
                    shutil.rmtree(bdir.parent, ignore_errors=True)
            if stop_after_parallel:
                break
        # cleanup any speculative prefetch slots still held and summarize metrics
        for job in list(run_prefetch_jobs):
            if isinstance(job, PrefetchJob) and not job.cleaned:
                _discard_prefetch_job(job, wait_grace=0.0)
        ho = outer_prefetch_state.get("handoff")
        if ho is not None:
            _discard_prefetch_job(ho.get("job"), wait_grace=0.0)
            outer_prefetch_state["handoff"] = None
        if out.get("prefetch_metrics"):
            pm = out["prefetch_metrics"]
            out["prefetch_summary"] = {
                "phases": len(pm),
                "cancelled": sum(int(p.get("prefetch_cancelled") or 0) for p in pm),
                "wait_s": round(sum(float(p.get("prefetch_wait_s") or 0.0) for p in pm), 3),
                "saved_est_s": round(sum(float(p.get("prefetch_saved_est_s") or 0.0)
                                         for p in pm), 3),
                "hits": sum(1 for p in pm if p.get("prefetch_prefix_hit")),
            }
        out["phase_waves"] = phase_wave
        if getattr(runtime, "request_broker", None) is not None:
            out["request_queue"] = runtime.request_broker.summary()
        timings["run_wall_s"] = round(time.time() - run_t0, 3)
        return out
    finally:
        for job in list(run_prefetch_jobs):
            if isinstance(job, PrefetchJob) and not job.cleaned:
                try:
                    _discard_prefetch_job(job, wait_grace=0.0)
                except Exception:
                    pass
        if attempt_sync is not None and attempt_id is not None:
            attempt_sync.done(attempt_id)
            try:
                out["attempt_sync"] = attempt_sync.summary()
            except Exception:
                pass
        for _ckroot in list(all_checkpoints):
            cleanup_workspace_checkpoint(_ckroot)
        all_checkpoints.clear()
        if worker_lease is not None:
            worker_lease.release()
        if own_runtime is not None:
            own_runtime.stop()
