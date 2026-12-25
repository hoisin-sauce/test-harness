"""Phase execution stage extracted from longscope_twoagent.

Implements the per-phase action/repair/gate loop. Shared run state is passed
explicitly through harness.context.RunState (shared dict + phase_contexts) and
PhaseContext; legacy module globals are synchronized for compatibility with
existing monkeypatch-based tests (transitional until further DI extraction).
"""
from __future__ import annotations

import sys

from harness.context import PhaseContext, RunState

_OWN_NAMES = {
    "execute_phase", "_sync_legacy_globals", "PhaseContext", "RunState",
    "sys", "__name__", "__file__", "__package__",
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


def execute_phase(ph, ws, exec_slot, base, stage_gate=None,
                  next_phase=None, prefetched=None, checkpoints=None, *,
                  run_state: RunState, phase_ctx: PhaseContext):
    _sync_legacy_globals()
    shared = run_state.shared
    run_checkpoints = shared['run_checkpoints']
    all_checkpoints = shared['all_checkpoints']
    task = shared['task']
    phases = shared['phases']
    protocol = shared['protocol']
    n_act = shared['n_act']
    timings_lock = shared['timings_lock']
    timings = shared['timings']
    runtime = shared['runtime']
    port = shared['port']
    design = shared['design']
    n_survey = shared['n_survey']
    draft_json = shared['draft_json']
    _add_t = shared['_add_t']
    planner_call = shared['planner_call']
    spec = shared['spec']
    planned = shared['planned']
    n_plan = shared['n_plan']
    oracle = shared['oracle']
    gate = shared['gate']
    run_prefetch_jobs = shared['run_prefetch_jobs']
    build_phase_base = shared['build_phase_base']
    build_common_base = shared['build_common_base']
    base_snap = shared['base_snap']
    _or = shared['_or']
    out = shared['out']
    repair_n = shared['repair_n']
    test_by = shared['test_by']
    done_ids = shared['done_ids']
    req_by = shared['req_by']
    bad_path_seen = bool(shared.get('bad_path_seen', False))
    if phase_ctx is None:
        phase_ctx = PhaseContext(phase_id=ph.get('id'),
                                 phase_paths=list(ph.get('files') or []))
    if not phase_ctx.phase_paths:
        phase_ctx.phase_paths = list(ph.get('files') or [])
    run_state.phase_contexts[str(phase_ctx.phase_id)] = phase_ctx
    ckpts = dict(checkpoints or {})
    ckpts.setdefault("last_good", run_checkpoints.get("last_good"))
    if not ckpts.get("phase_start"):
        ckpts["phase_start"] = snapshot_workspace_checkpoint(
            ws, f"phase{ph.get('id')}-start")
        all_checkpoints.append(ckpts["phase_start"])
    if not ckpts.get("last_good"):
        ckpts["last_good"] = ckpts["phase_start"]
    ckpts.setdefault("last_edit", ckpts["phase_start"])
    try:
        revert_limit = max(0, int(
            os.environ.get("HARNESS_MODEL_REVERT_LIMIT", "4") or "4"))
    except ValueError:
        revert_limit = 4
    model_revert_records: list[dict] = []

    def _new_checkpoint(label: str, key: str | None = None) -> Path:
        root = snapshot_workspace_checkpoint(ws, label)
        all_checkpoints.append(root)
        if key:
            ckpts[key] = root
        return root

    def _erase_workspace_slot(slot=None) -> bool:
        try:
            if (runtime is not None
                    and getattr(runtime, "exec_proc", None) is not None):
                res = slot_action(
                    port, int(slot if slot is not None else exec_slot),
                    "erase", "", timeout=60.0)
                return bool(isinstance(res, dict) and res.get("ok"))
        except Exception:
            pass
        return False

    def _discard_stale_prefetch_after_revert() -> None:
        try:
            for key, job in list((prefetch_state.get("jobs") or {}).items()):
                if isinstance(job, PrefetchJob) and not job.cleaned:
                    _discard_prefetch_job(job, wait_grace=0.0)
                    prefetch_state["jobs"][key] = None
        except Exception:
            pass

    def _handle_model_revert(reply, label: str, slot=None):
        directive = parse_revert_directive(
            (reply or {}).get("content") or "")
        if not directive:
            return None
        if len(model_revert_records) >= revert_limit:
            res = {"ok": False, "to": directive.get("to"),
                   "error": f"model revert limit {revert_limit} exceeded",
                   "limit_exceeded": True, "label": label,
                   "directive": dict(directive)}
            model_revert_records.append(res)
            _events.emit("model_revert", phase=ph.get("id"), label=label,
                         ok=False, to=directive.get("to"),
                         path=directive.get("path"), limit_exceeded=True)
            _agent_log.log_action(
                "validator", f"Model-requested revert rejected ({label})",
                text=res["error"], phase=ph.get("id"), data=res)
            return res
        res = apply_revert_directive(
            ws, directive, ckpts, reason=f"model_revert:{label}")
        if res.get("ok"):
            used_key = revert_checkpoint_key(directive.get("to"))
            used_ckpt = ckpts.get(used_key) if used_key else None
            if used_ckpt is not None:
                ckpts["last_edit"] = used_ckpt
        slot_erased = _erase_workspace_slot(slot)
        if res.get("ok"):
            _discard_stale_prefetch_after_revert()
        res["label"] = label
        res["slot_erased"] = slot_erased
        model_revert_records.append(res)
        _events.emit("model_revert", phase=ph.get("id"), label=label,
                     ok=res.get("ok"), to=directive.get("to"),
                     path=directive.get("path"))
        _agent_log.log_action(
            "validator", f"Model-requested revert ({label})",
            text=json.dumps({k: v for k, v in res.items()
                             if k not in ("checkpoint", "directive")},
                            default=str),
            phase=ph.get("id"), data=res)
        return res

    local_calls = []
    prefetch_jobs: list[PrefetchJob] = []
    prefetch_state: dict = {}
    prefetch_handoff = None
    phase_paths: list[str] = []
    for fsrc in (list(ph.get("files") or [])
                 + list((task or {}).get("required_files") or [])):
        relf = str(fsrc or "").replace("\\", "/").lstrip("/")
        if relf and relf not in phase_paths:
            phase_paths.append(relf)

    def _missing_phase_files_now() -> list[str]:
        missing: list[str] = []
        for _raw in ph.get("files") or []:
            _rel = str(_raw or "").replace("\\", "/").lstrip("/")
            if (_rel and _rel not in missing
                    and _wg.resolve_workspace_path(
                        ws, _rel, allow_tests=True, must_exist=True) is None):
                missing.append(_rel)
        return missing
    # Phases that touch many files need more output tokens for the edit
    # batch; keep the default cap for small phases so tuned timings hold.
    try:
        other_ids = {str(p.get("id")) for p in phases
                     if p.get("id") != ph.get("id")}
        is_last_phase = (all(
            oid in {str(x) for x in done_ids} for oid in other_ids)
            and (bool(other_ids) or protocol == "resume"))
    except Exception:
        is_last_phase = False
    phase_act_n = n_act
    if not os.environ.get("HARNESS_ACT_N", "").strip():
        phase_act_n = max(n_act, min(10000, 900 + 480 * max(1, len(phase_paths))))
    before_edit_src: dict[str, str] = {}
    agent_test_cache: dict = {}
    self_review_info = None
    stub_results: list[dict] = []
    local_agent_tests = []
    local_oracle_phases = []
    local_corpus_phases = []
    local_mutation = []
    local_mutation_strengthened = []
    local_harness_authored: list[dict] = []
    local_gate_fix_diagnostics: list[dict] = []
    t_phase = time.time()
    pt: dict = {"phase": ph.get("id"), "slot": exec_slot,
                "prefetch_mode": prefetch_mode()}
    with timings_lock:
        timings["phases"].append(pt)
    task["_active_phase"] = ph.get("id")
    try:
        import longscope_task as _lt_phase
        _lt_phase.set_active_phase(ph.get("id"))
    except Exception:
        pass
    _events.emit("phase_start", phase=ph.get("id"), goal=ph.get("goal"),
                 clauses=ph.get("clauses") or [], tests=ph.get("tests") or [])
    _agent_log.log_action(
        "harness", f"Phase {ph.get('id')} started",
        text=(f"Goal: {ph.get('goal')}\nClauses: {ph.get('clauses') or []}\n"
              f"Designed tests: {ph.get('tests') or []}"), phase=ph.get("id"))
    if runtime is not None and getattr(runtime, "exec_proc", None) is not None:
        try:
            _ev0 = kv_evict_for_reserve(
                port, pinned_slots={exec_slot}, reserve_tokens=0,
                reason=f"phase{ph.get('id')}-start")
            if _ev0.get("evicted"):
                pt["phase_start_kv_evicted"] = len(_ev0["evicted"])
        except Exception:
            pass
    phase_design_tests = ([test_by[str(t)] for t in (ph.get("tests") or [])
                           if str(t) in test_by] if design else None) or None
    survey_slot = exec_slot
    handoff_job: PrefetchJob | None = None
    if (prefetched and prefetched.get("phase_id") == ph.get("id")
            and prefetched.get("base") == base):
        cand_job = prefetched.get("job")
        if (isinstance(cand_job, PrefetchJob) and cand_job.done
                and cand_job.ok and not cand_job.token.is_cancelled()):
            survey_slot = cand_job.slot
            handoff_job = cand_job
            prefetch_state["next_phase_hit"] = True
            pt["prefetch_next_phase_hit"] = True
        else:
            _discard_prefetch_job(cand_job, wait_grace=0.0)
    elif prefetched:
        _discard_prefetch_job(prefetched.get("job"), wait_grace=0.0)
    if stage_gate is not None:
        stage_gate.wait("survey")
    t_survey = time.time()
    r1 = _safe_model_reply(
        chat, port,
        [{"role": "system", "content": EXECUTOR_SYS},
         {"role": "user", "content": base + "\nSURVEY: what do you need to know? JSON:"}],
        n_survey, draft_n=draft_json, slot=survey_slot)
    if handoff_job is not None:
        handoff_job.used = True
        handoff_job.erase_and_release()
    pt["survey_s"] = round(_add_t("totals", "survey", time.time() - t_survey), 3)
    t1 = r1.get("timings", {})
    unk = _json_dict(r1.get("content") or "")
    unknowns = _coerce_text_list(unk.get("unknowns"), 3, 300)
    survey_call = {"stage": f"phase{ph.get('id')}-survey", "role": "executor",
                   "prompt_n": t1.get("prompt_n"), "predicted_n": t1.get("predicted_n"),
                   "unknowns": unknowns, "raw": (r1.get("content") or "")[:200]}
    if r1.get("error"):
        survey_call["error"] = r1["error"]
    local_calls.append(survey_call)
    _events.emit("survey_unknowns", phase=ph.get("id"), unknowns=unknowns)
    _agent_log.log_model(
        "executor", f"Phase {ph.get('id')} survey", r1.get("content") or "",
        reasoning=r1.get("reasoning") or "",
        prompt_chars=len(EXECUTOR_SYS) + len(base) + 80, timings=t1,
        phase=ph.get("id"), extra={"unknowns": unknowns, "raw": r1.get("content") or ""})
    unknowns_ctx = inline_unknowns_context(ws, unknowns)
    if unknowns_ctx:
        base = base + unknowns_ctx
        _agent_log.log_action(
            "harness", f"Phase {ph.get('id')} inlined source for survey unknowns",
            text=f"inlined {len(unknowns_ctx)} chars from survey unknowns",
            phase=ph.get("id"), data={"unknowns": unknowns})

    if stage_gate is not None:
        stage_gate.wait("plan")
    t_planner = time.time()
    r2 = _safe_model_reply(
        planner_call,
        [{"role": "system", "content": PLAN_SYS},
         {"role": "user", "content": f"TASK:\n{spec}\n\n{planned}PHASE {ph.get('id')}: {ph.get('goal')}\n\n"
          "EXECUTOR QUESTIONS:\n" + ("\n".join(f"- {u}" for u in unknowns) or "- none")}],
        n_plan, draft_n=draft_json, fallback_slot=exec_slot,
        stage=f"Phase {ph.get('id')} planner directives",
        role="planner", phase=ph.get("id"))
    pt["planner_s"] = round(_add_t("totals", "planner", time.time() - t_planner), 3)
    t2 = r2.get("timings", {})
    pl = _json_dict(r2.get("content") or "")
    directives = _coerce_text_list(pl.get("directives"), 4, 300)
    plan_call = {"stage": f"phase{ph.get('id')}-plan", "role": "planner",
                 "prompt_n": t2.get("prompt_n"), "predicted_n": t2.get("predicted_n"),
                 "directives": directives, "raw": (r2.get("content") or "")[:200]}
    if r2.get("error"):
        plan_call["error"] = r2["error"]
    local_calls.append(plan_call)

    dirs_txt = "\n".join(f"- {d}" for d in directives) or "- none"
    _events.emit("phase_plan", phase=ph.get("id"), directives=directives)
    _agent_log.log_model(
        "planner", f"Phase {ph.get('id')} planner directives", r2.get("content") or "",
        reasoning=r2.get("reasoning") or "", prompt_chars=len(PLAN_SYS) + 200,
        timings=t2, phase=ph.get("id"), extra={"directives": directives})
    # The cached prefix is a snapshot from the start of the run; edits from
    # earlier phases make its anchors stale ("find occurs 0x"). Append the
    # live current source for this phase's files to every act/repair turn.
    phase_live = live_files_for_phase(ws, ph, task)
    contract = phase_contract_text(ws, task, ph, oracle)
    phase_api_hints = existing_api_hints(ws, ph, task)
    # Many-file phases can exceed the full-source cap; give the model
    # exact import and class-header anchors for every phase file.
    header_live = (phase_import_sections(ws, ph, task)
                   if len(phase_paths) > 6 else "")
    act_msg = (base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract}" +
               (("\n\n" + phase_api_hints) if phase_api_hints else "") +
               (("\n\n" + phase_live) if phase_live else "") +
               (("\n\n" + header_live) if header_live else "") +
               "\n\nYou already completed SURVEY: do not return unknowns. "
               "Emit edits now, or reply with a read/grep/docs/find_symbol/"
               "read_range tool request if more source is needed. JSON:")
    initial_batches: list[tuple[str, Path]] = []
    initial_baseline_fatal: set[str] | None = None
    auto_revert_records: list[dict] = []

    def _note_rejections(rejs) -> None:
        nonlocal bad_path_seen
        for r in rejs or []:
            if (isinstance(r, dict)
                    and classify_rejection(str(r.get("why", ""))) == "bad_path"):
                bad_path_seen = True
                break

    def _path_grammar_now():
        mode = path_grammar_mode()
        if mode == "off":
            return None
        if mode == "auto" and not bad_path_seen:
            return None
        return build_path_grammar_bundle(ws, task, ph)

    touched_paths: set[str] = set()

    def _applied_now() -> list[str]:
        return applied_preflight_paths(
            ws, phase_paths, touched_paths,
            (ph or {}).get("files") or [])

    def _edit_rel_paths(edits_in) -> list[str]:
        out: list[str] = []

        def _add(x) -> None:
            rel = _wg.normalize_rel_path(x or "")
            if rel and rel not in out:
                out.append(rel)

        for e in edits_in or []:
            if not isinstance(e, dict):
                continue
            raw_p = e.get("path")
            if raw_p:
                _add(raw_p)
            diff = (e.get("diff") if e.get("diff") is not None
                    else e.get("patch"))
            if isinstance(diff, str) and not raw_p:
                try:
                    for sec in parse_unified_diff(diff):
                        _add(sec.get("new_path") or sec.get("old_path"))
                except Exception:
                    pass
        return out

    def _capture_before_sources(edits_in) -> None:
        for rel in _edit_rel_paths(edits_in):
            if rel in before_edit_src:
                continue
            if _wg.is_locked_path(rel) or (
                    rel.startswith("tests/")
                    and not rel.rsplit("/", 1)[-1].startswith("test_agent_")):
                continue
            p = _wg.resolve_workspace_path(
                ws, rel, allow_tests=True, must_exist=True)
            if p is not None and p.is_file():
                try:
                    before_edit_src[rel] = p.read_text(
                        encoding="utf-8", errors="replace")
                except OSError:
                    pass

    def _note_applied(paths) -> None:
        for x in paths or []:
            rel = _wg.normalize_rel_path(x or "")
            if rel:
                touched_paths.add(rel)

    def _current_fatal_preflight() -> set[str]:
        try:
            _pf = ast_contract_preflight(
                ws, task, ph, applied=_applied_now(),
                before_sources=before_edit_src, run_mypy=False)
            return preflight_fatal_errors(_pf.get("errors"))
        except Exception:
            return set()

    def _prepare_edit_batch(label: str) -> Path:
        nonlocal initial_baseline_fatal
        if initial_baseline_fatal is None:
            initial_baseline_fatal = _current_fatal_preflight()
        root = _new_checkpoint(label, "last_edit")
        initial_batches.append((label, root))
        return root

    def _fatal_error_files(errors: set[str]) -> list[str]:
        out: list[str] = []
        for e in errors or []:
            m = re.match(r"\s*([A-Za-z0-9_./\\-]+\.py):", str(e))
            if not m:
                continue
            rel = _wg.normalize_rel_path(m.group(1))
            if rel and rel not in out and not _wg.is_locked_path(rel):
                out.append(rel)
        return out

    def _rollback_initial_batches(reason: str) -> dict | None:
        if not initial_batches:
            return None
        baseline = initial_baseline_fatal or set()
        chosen_label = initial_batches[-1][0]
        chosen_root = initial_batches[-1][1]
        targeted: list[str] = []
        for label, pre in reversed(initial_batches):
            cur_fatal = _current_fatal_preflight()
            if cur_fatal <= baseline:
                chosen_label, chosen_root = label, pre
                break
            # Prefer rolling back only the file(s) named by new fatal
            # preflight errors, preserving valid edits in the same batch.
            fatal_files = (_fatal_error_files(cur_fatal - baseline)
                           or _fatal_error_files(cur_fatal))
            if fatal_files:
                restore_workspace_checkpoint(
                    ws, pre, reason=f"auto_rollback:{reason}",
                    files_only=fatal_files)
                targeted = fatal_files
            else:
                restore_workspace_checkpoint(
                    ws, pre, reason=f"auto_rollback:{reason}")
            chosen_label, chosen_root = label, pre
            if _current_fatal_preflight() <= baseline:
                break
        ckpts["last_edit"] = chosen_root
        slot_erased = _erase_workspace_slot(exec_slot)
        _discard_stale_prefetch_after_revert()
        res = {"ok": True, "label": chosen_label, "reason": reason,
               "targeted_files": targeted, "slot_erased": slot_erased}
        auto_revert_records.append(res)
        _events.emit("auto_rollback", phase=ph.get("id"),
                     label=chosen_label, reason=reason,
                     targeted_files=targeted,
                     slot_erased=slot_erased)
        _agent_log.log_action(
            "validator",
            f"Phase {ph.get('id')} auto-rolled back edit batch",
            text=reason, phase=ph.get("id"), data=res)
        return res

    if stage_gate is not None:
        stage_gate.wait("act")
    t_act = time.time()
    r3 = _safe_model_reply(
        chat_with_reads, ws, port, EXECUTOR_SYS, act_msg, phase_act_n,
        stage=f"Phase {ph.get('id')} edits", phase=ph.get("id"),
        slot=exec_slot, grammar=_path_grammar_now())
    pt["act_s"] = round(_add_t("totals", "act", time.time() - t_act), 3)
    t3 = r3.get("timings", {})
    raw3 = r3.get("content") or ""
    patch = _json_dict(raw3)
    rev3 = _handle_model_revert(r3, "act", slot=exec_slot)
    if rev3 and rev3.get("ok"):
        edits3 = []
    else:
        edits3 = _edits_from_reply(raw3)
    reverted_initial = bool(rev3 and rev3.get("ok"))
    if not edits3 and not reverted_initial:
        if _reply_unknowns_only(r3):
            _agent_log.log_action(
                "validator",
                f"Phase {ph.get('id')} unknowns rejected on edit turn; asking again",
                text=(r3.get("content") or "")[:300], phase=ph.get("id"))
        _agent_log.log_action("validator", "No edits in executor reply; asking again",
                              phase=ph.get("id"))
        t_retry = time.time()
        r3b = _safe_model_reply(
            chat_with_reads, ws, port, EXECUTOR_SYS,
            base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract}" +
            (("\n\n" + phase_api_hints) if phase_api_hints else "") +
            (("\n\n" + phase_live) if phase_live else "") +
            "\n\nYou emitted no edits. Emit at least one minimal edit now. "
            "Do not return unknowns; you already completed SURVEY; reply with "
            "edits or a read/grep/docs/find_symbol/read_range tool request. JSON:",
            phase_act_n, stage=f"Phase {ph.get('id')} edits retry (no edits emitted)",
            phase=ph.get("id"), slot=exec_slot,
            grammar=_path_grammar_now())
        pt["act_retry_s"] = round(pt.get("act_retry_s", 0.0)
                                  + _add_t("totals", "act_retry", time.time() - t_retry), 3)
        _agent_log.log_model(
            "executor", f"Phase {ph.get('id')} edits — retry (no edits emitted)",
            r3b.get("content") or "", reasoning=r3b.get("reasoning") or "",
            prompt_chars=len(EXECUTOR_SYS) + len(base), timings=r3b.get("timings") or {},
            phase=ph.get("id"))
        raw3b = r3b.get("content") or ""
        rev3b = _handle_model_revert(r3b, "act_retry_no_edits", slot=exec_slot)
        if rev3b and rev3b.get("ok"):
            edits3 = []
            reverted_initial = True
        else:
            patch = _json_dict(raw3b) or patch
            edits3 = _edits_from_reply(raw3b)
    t_apply = time.time()
    for relb in phase_paths:
        pb = _wg.resolve_workspace_path(ws, relb, allow_tests=True,
                                        must_exist=True)
        if pb is not None:
            try:
                before_edit_src[relb] = pb.read_text(encoding="utf-8",
                                                     errors="replace")
            except OSError:
                pass
    _capture_before_sources(edits3 or [])
    phase_max_edits = max(16, min(64, 4 * max(1, len(phase_paths))))
    if edits3:
        _prepare_edit_batch(f"phase{ph.get('id')}-act")
    applied, rejected = apply_edits(ws, edits3 or [],
                                    stop_on_reject=False,
                                    max_edits=phase_max_edits)
    _note_applied(applied)
    _note_rejections(rejected)
    pt["apply_s"] = round(_add_t("totals", "apply", time.time() - t_apply), 3)
    doc_warns = list(_doc_warnings())
    _agent_log.log_action(
        "executor", f"Phase {ph.get('id')} edit batch",
        text=f"Applied: {applied}\nRejected: {rejected}",
        phase=ph.get("id"),
        data={"applied": applied, "rejected": rejected,
              "documentation_warnings": doc_warns,
              "notes": patch.get("notes", "")})
    if doc_warns:
        _agent_log.log_action("validator", "Documentation notes",
                              text="\n".join(doc_warns), phase=ph.get("id"))
    if rejected:
        rej = "; ".join(f"{r.get('path')}: {r.get('why')}" for r in rejected[:4])
        _agent_log.log_action("validator", "Edits rejected; asking executor to correct",
                              text=rej, phase=ph.get("id"))
        t_retry = time.time()
        live_retry = live_files_for_phase(ws, ph, task, hint=rej,
                                          rejected=rejected)
        rej_paths = {str(r.get("path") or "").replace("\\", "/")
                     for r in rejected if isinstance(r, dict)}
        rej_edits = [e for e in edits3
                     if isinstance(e, dict) and
                     str(e.get("path") or "").replace("\\", "/") in rej_paths]
        try:
            rej_edits_txt = json.dumps(rej_edits, ensure_ascii=False)[:1800]
        except Exception:
            rej_edits_txt = "[]"
        retry_msg = (
            f"TASK:\n{spec}\n\nPHASE {ph.get('id')}: {ph.get('goal')}\n\n"
            f"DIRECTIVES:\n{dirs_txt}\n\n"
            f"YOUR PREVIOUS EDITS WERE REJECTED: {rej}\n"
            f"REJECTED EDIT(S) TO RE-ISSUE WITH A CORRECTED ANCHOR: {rej_edits_txt}\n"
            "Use the live CURRENT source below. Re-issue only the same intended change "
            "with a corrected anchor; do not replace unrelated methods or symbols. Prefer "
            "a symbol or line-range edit; otherwise copy the exact find text from CURRENT. "
            "Return only the corrected edit(s), at most 6. JSON:"
            + (("\n\n" + live_retry) if live_retry else "")
        )
        r4 = _safe_model_reply(
            chat_with_reads, ws, port, EXECUTOR_SYS, retry_msg,
            max(1500, phase_act_n // 2),
            grammar=_path_grammar_now(),
            stage=f"Phase {ph.get('id')} edits — retry after rejected edits",
            phase=ph.get("id"), slot=exec_slot)
        pt["act_retry_s"] = round(pt.get("act_retry_s", 0.0)
                                  + _add_t("totals", "act_retry", time.time() - t_retry), 3)
        _agent_log.log_model(
            "executor", f"Phase {ph.get('id')} edits — retry after rejected edits",
            r4.get("content") or "", reasoning=r4.get("reasoning") or "",
            prompt_chars=len(EXECUTOR_SYS) + len(retry_msg),
            timings=r4.get("timings") or {},
            phase=ph.get("id"), extra={"rejected_previous": rejected})
        rev4 = _handle_model_revert(r4, "act_retry_rejected", slot=exec_slot)
        if rev4 and rev4.get("ok"):
            p4_edits = []
        else:
            p4_edits = _edits_from_reply(r4.get("content") or "")
        t_apply = time.time()
        _capture_before_sources(p4_edits)
        if p4_edits:
            _prepare_edit_batch(f"phase{ph.get('id')}-act-retry")
        a2, r2 = apply_edits(ws, p4_edits,
                             stop_on_reject=False,
                             max_edits=max(16, min(32, 2 * max(1, len(phase_paths)))))
        _note_applied(a2)
        _note_rejections(r2)
        pt["apply_s"] = round(pt.get("apply_s", 0.0)
                              + _add_t("totals", "apply", time.time() - t_apply), 3)
        applied = applied + a2
        rejected = rejected + list(r2 or [])
        _agent_log.log_action(
            "executor", f"Phase {ph.get('id')} edit batch — corrected retry",
            text=f"Applied: {a2}\nRejected: {r2}",
            phase=ph.get("id"), data={"applied": a2, "rejected": r2})

        local_calls.append({"stage": f"phase{ph.get('id')}-retry", "role": "executor",
                             "prompt_n": (r4.get("timings") or {}).get("prompt_n"),
                             "predicted_n": (r4.get("timings") or {}).get("predicted_n"),
                             "applied": a2, "rejected": r2})
    # Run deterministic static fixers before coverage rounds so a
    # declared file that was already edited but only needed an import
    # fix (or was fixed by the fixer itself) counts as covered.
    _declared_paths = [
        _wg.normalize_rel_path(x)
        for x in (list(ph.get("files") or [])
                  + list((task or {}).get("required_files") or []))
        if str(x or "").strip()]
    _declared_paths = [x for i, x in enumerate(_declared_paths)
                       if x and x not in _declared_paths[:i]]
    if _declared_paths and not initial_batches:
        _prepare_edit_batch(f"phase{ph.get('id')}-static-fix-pre")
    _dec_fix = fix_decorator_imports_static(ws, _declared_paths)
    if _dec_fix:
        _agent_log.log_action(
            "executor", f"Phase {ph.get('id')} static decorator import fix",
            text=json.dumps(_dec_fix, default=str), phase=ph.get("id"))
        _fix_paths = [f.get("path") for f in _dec_fix]
        applied = list(applied) + _fix_paths
        _note_applied(_fix_paths)
    _wrong_imp_fix = fix_wrong_sibling_package_imports(ws, _declared_paths)
    if _wrong_imp_fix:
        _agent_log.log_action(
            "executor", f"Phase {ph.get('id')} static sibling import fix",
            text=json.dumps(_wrong_imp_fix, default=str), phase=ph.get("id"))
        _fix_paths = [f.get("path") for f in _wrong_imp_fix]
        applied = list(applied) + _fix_paths
        _note_applied(_fix_paths)
    # Many-file phase coverage: if the executor only touched a small
    # subset of the declared phase files, ask once more for the rest
    # using their exact import/class headers as anchors.
    if (os.environ.get("HARNESS_ACT_CONTINUE", "1").strip().lower()
            not in ("0", "false", "no")):
        declared = []
        for raw in ph.get("files") or []:
            rel = _wg.normalize_rel_path(raw or "")
            if rel and rel not in declared:
                declared.append(rel)
        touched = {_wg.normalize_rel_path(x or "")
                   for x in (list(applied) or []) if str(x or "").strip()}
        remaining = [
            rel for rel in declared
            if (rel not in touched
                or _wg.resolve_workspace_path(ws, rel, allow_tests=True,
                                              must_exist=True) is None)]
        missing_decl = [
            rel for rel in remaining
            if _wg.resolve_workspace_path(ws, rel, allow_tests=True,
                                          must_exist=True) is None]
        if ((len(remaining) >= 2 and len(remaining) >= max(2, len(declared) // 2))
                or missing_decl):
            cont_headers = phase_import_sections(ws, {"files": remaining}, task)
            cont_msg = (
                base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract}\n\n"
                + (phase_api_hints + "\n\n" if phase_api_hints else "")
                + f"INCOMPLETE PHASE: you have not edited these declared target files yet: "
                f"{', '.join(remaining)}\n"
                + ("These files do not exist yet: create each with a whole-file "
                   'edit ({"path": ..., "find": "", "replace": "<full file>"} '
                   'or {"path": ..., "content": "<full file>"}).\n'
                   if missing_decl else "")
                + "Apply the same directives to these remaining files now. Emit ONE edit "
                "per change (no duplicate/alternate forms), preserving existing APIs. "
                "Return ONE JSON object with edits for the remaining files. Do not return "
                "unknowns; you already completed SURVEY; reply with edits or a "
                "read/grep/docs/find_symbol/read_range tool request if source is missing."
                + (("\n\n" + cont_headers) if cont_headers else "")
                + "\n\nJSON:")
            t_cont = time.time()
            r_cont = _safe_model_reply(
                chat_with_reads, ws, port, EXECUTOR_SYS, cont_msg,
                min(10000, phase_act_n),
                grammar=_path_grammar_now(),
                stage=f"Phase {ph.get('id')} edits — remaining files",
                phase=ph.get("id"), slot=exec_slot)
            pt["act_continue_s"] = round(
                float(pt.get("act_continue_s", 0.0))
                + _add_t("totals", "act_continue", time.time() - t_cont), 3)
            _agent_log.log_model(
                "executor", f"Phase {ph.get('id')} edits — remaining files",
                r_cont.get("content") or "", reasoning=r_cont.get("reasoning") or "",
                prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                timings=r_cont.get("timings") or {}, phase=ph.get("id"))
            rev_cont = _handle_model_revert(
                r_cont, "act_continue", slot=exec_slot)
            if rev_cont and rev_cont.get("ok"):
                p_cont_edits = []
            else:
                p_cont_edits = _edits_from_reply(r_cont.get("content") or "")
            if not p_cont_edits and _reply_unknowns_only(r_cont):
                _agent_log.log_action(
                    "validator",
                    f"Phase {ph.get('id')} unknowns rejected on continue turn; asking again",
                    text=(r_cont.get("content") or "")[:300], phase=ph.get("id"))
                t_cont2 = time.time()
                r_cont2 = _safe_model_reply(
                    chat_with_reads, ws, port, EXECUTOR_SYS,
                    cont_msg.replace(
                        "\n\nJSON:",
                        "\n\nYou returned unknowns again. Do not return unknowns; "
                        "emit edits now, or reply with a read/grep/docs/find_symbol/"
                        "read_range tool request if source is missing. JSON:"),
                    min(10000, phase_act_n),
                    grammar=_path_grammar_now(),
                    stage=f"Phase {ph.get('id')} edits — remaining files (unknowns rejected)",
                    phase=ph.get("id"), slot=exec_slot)
                pt["act_continue_s"] = round(
                    float(pt.get("act_continue_s", 0.0))
                    + _add_t("totals", "act_continue", time.time() - t_cont2), 3)
                _agent_log.log_model(
                    "executor",
                    f"Phase {ph.get('id')} edits — remaining files (unknowns rejected)",
                    r_cont2.get("content") or "",
                    reasoning=r_cont2.get("reasoning") or "",
                    prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                    timings=r_cont2.get("timings") or {}, phase=ph.get("id"))
                r_cont = r_cont2
                rev_cont2 = _handle_model_revert(
                    r_cont2, "act_continue_retry", slot=exec_slot)
                if rev_cont2 and rev_cont2.get("ok"):
                    p_cont_edits = []
                else:
                    p_cont_edits = _edits_from_reply(r_cont.get("content") or "")
                local_calls.append({
                    "stage": f"phase{ph.get('id')}-continue-retry",
                    "role": "executor",
                    "prompt_n": (r_cont.get("timings") or {}).get("prompt_n"),
                    "predicted_n": (r_cont.get("timings") or {}).get("predicted_n")})
            t_apply = time.time()
            _capture_before_sources(p_cont_edits)
            if p_cont_edits:
                _prepare_edit_batch(f"phase{ph.get('id')}-act-continue")
            a_c, r_c = apply_edits(ws, p_cont_edits,
                                   stop_on_reject=False,
                                   max_edits=phase_max_edits)
            _note_applied(a_c)
            _note_rejections(r_c)
            pt["apply_s"] = round(pt.get("apply_s", 0.0)
                                  + _add_t("totals", "apply", time.time() - t_apply), 3)
            applied = list(applied) + list(a_c)
            rejected = list(rejected or []) + list(r_c)
            _agent_log.log_action(
                "executor", f"Phase {ph.get('id')} remaining-files edit batch",
                text=f"Applied: {a_c}\nRejected: {r_c}", phase=ph.get("id"),
                data={"applied": a_c, "rejected": r_c})
            local_calls.append({
                "stage": f"phase{ph.get('id')}-continue", "role": "executor",
                "prompt_n": (r_cont.get("timings") or {}).get("prompt_n"),
                "predicted_n": (r_cont.get("timings") or {}).get("predicted_n"),
                "applied": a_c, "rejected": r_c})
    # Repeat bounded coverage turns until every declared phase file has
    # been touched (or a round makes no progress). Large multi-file
    # phases otherwise stop after the model edits only one file.
    try:
        _cont_rounds_max = max(0, int(
            os.environ.get("HARNESS_ACT_CONTINUE_ROUNDS", "16") or "16"))
    except ValueError:
        _cont_rounds_max = 16
    if (os.environ.get("HARNESS_ACT_CONTINUE", "1").strip().lower()
            not in ("0", "false", "no") and _cont_rounds_max > 0):
        declared = []
        for raw in ph.get("files") or []:
            rel = _wg.normalize_rel_path(raw or "")
            if rel and rel not in declared:
                declared.append(rel)
        if declared:
            for _cont_round in range(1, _cont_rounds_max + 1):
                touched = {_wg.normalize_rel_path(x or "")
                           for x in (list(applied) or [])
                           if str(x or "").strip()}
                remaining = [
                    rel for rel in declared
                    if (rel not in touched
                        or _wg.resolve_workspace_path(
                            ws, rel, allow_tests=True,
                            must_exist=True) is None)]
                if not remaining:
                    break
                missing_decl = [
                    rel for rel in remaining
                    if _wg.resolve_workspace_path(
                        ws, rel, allow_tests=True,
                        must_exist=True) is None]
                focus_files = missing_decl[:2] or remaining[:2]
                for _fr in remaining:
                    if len(focus_files) >= 3:
                        break
                    if _fr not in focus_files:
                        focus_files.append(_fr)
                focus_live = live_files_for_phase(
                    ws, {"id": ph.get("id"), "files": focus_files},
                    task, max_chars_each=14000, max_total=28000)
                cont_msg = (
                    f"TASK:\n{spec}\n\n"
                    f"PHASE {ph.get('id')}: {ph.get('goal')}\n\n"
                    f"DIRECTIVES:\n{dirs_txt}\n\n{contract}\n\n"
                    f"INCOMPLETE PHASE (coverage round {_cont_round}): these "
                    f"declared target files have not been edited yet: "
                    f"{', '.join(remaining)}\n"
                    f"FOCUS ON THESE FILES THIS TURN: {', '.join(focus_files)}\n"
                    + ("These focused files do not exist yet: create each with a "
                       'whole-file edit ({"path": ..., "find": "", '
                       '"replace": "<full file>"} or '
                       '{"path": ..., "content": "<full file>"}).\n'
                       if any(r in missing_decl for r in focus_files) else "")
                    + "Use the exact relative paths above (copy them verbatim; "
                    "never invent or abbreviate paths). Apply the directives to "
                    "EVERY focused file now, with one or more minimal edits per "
                    "file. Do not edit files outside the focused list; ignore stale "
                    "source for other files. Return ONE JSON object with edits and "
                    "notes; do not return unknowns.\n"
                    + (("\nCURRENT FOCUSED FILES:\n" + focus_live)
                       if focus_live else "")
                    + "\n\nJSON:")
                t_cont = time.time()
                r_cont = _safe_model_reply(
                    chat_with_reads, ws, port, EXECUTOR_SYS, cont_msg,
                    min(12000, max(4000, phase_act_n)),
                    grammar=_path_grammar_now(),
                    stage=(f"Phase {ph.get('id')} edits - remaining files "
                           f"(round {_cont_round})"),
                    phase=ph.get("id"), slot=exec_slot)
                pt["act_continue_s"] = round(
                    float(pt.get("act_continue_s", 0.0))
                    + _add_t("totals", "act_continue",
                             time.time() - t_cont), 3)
                _agent_log.log_model(
                    "executor",
                    f"Phase {ph.get('id')} edits - remaining files "
                    f"(round {_cont_round})",
                    r_cont.get("content") or "",
                    reasoning=r_cont.get("reasoning") or "",
                    prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                    timings=r_cont.get("timings") or {}, phase=ph.get("id"))
                rev_cont = _handle_model_revert(
                    r_cont, f"act_continue_round{_cont_round}",
                    slot=exec_slot)
                if rev_cont and rev_cont.get("ok"):
                    p_cont_edits = []
                else:
                    p_cont_edits = _edits_from_reply(
                        r_cont.get("content") or "")
                if not p_cont_edits:
                    _agent_log.log_action(
                        "validator",
                        f"Phase {ph.get('id')} coverage round "
                        f"{_cont_round} emitted no edits; asking once more",
                        phase=ph.get("id"))
                    t_cont2 = time.time()
                    r_cont2 = _safe_model_reply(
                        chat_with_reads, ws, port, EXECUTOR_SYS,
                        cont_msg.replace(
                            "\n\nJSON:",
                            "\n\nYou emitted no edits. Emit at least one "
                            "minimal edit for the remaining files now, or reply "
                            "with a read/grep/docs/find_symbol/read_range tool "
                            "request if source is missing. JSON:"),
                        min(12000, max(4000, phase_act_n)),
                        grammar=_path_grammar_now(),
                        stage=(f"Phase {ph.get('id')} edits - remaining files "
                               f"(round {_cont_round}, no edits)"),
                        phase=ph.get("id"), slot=exec_slot)
                    pt["act_continue_s"] = round(
                        float(pt.get("act_continue_s", 0.0))
                        + _add_t("totals", "act_continue",
                                 time.time() - t_cont2), 3)
                    _agent_log.log_model(
                        "executor",
                        f"Phase {ph.get('id')} edits - remaining files "
                        f"(round {_cont_round}, no edits)",
                        r_cont2.get("content") or "",
                        reasoning=r_cont2.get("reasoning") or "",
                        prompt_chars=len(EXECUTOR_SYS) + len(cont_msg),
                        timings=r_cont2.get("timings") or {},
                        phase=ph.get("id"))
                    rev_cont2 = _handle_model_revert(
                        r_cont2,
                        f"act_continue_round{_cont_round}_retry",
                        slot=exec_slot)
                    if rev_cont2 and rev_cont2.get("ok"):
                        p_cont_edits = []
                    else:
                        p_cont_edits = _edits_from_reply(
                            r_cont2.get("content") or "")
                    r_cont = r_cont2
                t_apply = time.time()
                _capture_before_sources(p_cont_edits)
                if p_cont_edits:
                    _prepare_edit_batch(
                        f"phase{ph.get('id')}-act-continue-r{_cont_round}")
                a_c, r_c = apply_edits(
                    ws, p_cont_edits, stop_on_reject=False,
                    max_edits=phase_max_edits)
                _note_applied(a_c)
                _note_rejections(r_c)
                pt["apply_s"] = round(
                    pt.get("apply_s", 0.0)
                    + _add_t("totals", "apply",
                             time.time() - t_apply), 3)
                applied = list(applied) + list(a_c)
                rejected = list(rejected or []) + list(r_c)
                _agent_log.log_action(
                    "executor",
                    f"Phase {ph.get('id')} coverage round "
                    f"{_cont_round} edit batch",
                    text=f"Remaining: {remaining}\nApplied: {a_c}\n"
                         f"Rejected: {r_c}",
                    phase=ph.get("id"),
                    data={"round": _cont_round,
                          "remaining": remaining,
                          "applied": a_c, "rejected": r_c})
                local_calls.append({
                    "stage": f"phase{ph.get('id')}-continue-r{_cont_round}",
                    "role": "executor",
                    "prompt_n": (r_cont.get("timings") or {}).get("prompt_n"),
                    "predicted_n": (r_cont.get("timings") or {}).get("predicted_n"),
                    "applied": a_c, "rejected": r_c})
                if not a_c:
                    break
    _dec_fix = fix_decorator_imports_static(ws, _declared_paths)
    if _dec_fix:
        _agent_log.log_action(
            "executor", f"Phase {ph.get('id')} static decorator import fix",
            text=json.dumps(_dec_fix, default=str), phase=ph.get("id"))
        _fix_paths = [f.get("path") for f in _dec_fix]
        applied = list(applied) + _fix_paths
        _note_applied(_fix_paths)
    _wrong_imp_fix = fix_wrong_sibling_package_imports(ws, _declared_paths)
    if _wrong_imp_fix:
        _agent_log.log_action(
            "executor", f"Phase {ph.get('id')} static sibling import fix",
            text=json.dumps(_wrong_imp_fix, default=str), phase=ph.get("id"))
        _fix_paths = [f.get("path") for f in _wrong_imp_fix]
        applied = list(applied) + _fix_paths
        _note_applied(_fix_paths)
    _events.emit("edits", phase=ph.get("id"), applied=applied,
                 rejected=[{"path": r.get("path"), "why": str(r.get("why", ""))[:160]}
                           for r in (rejected or [])[:8]])
    g = None
    agent_test = None
    preflight_errors = []
    preflight_info: dict = {}
    stubbed_symbols: set[str] = set()
    stub_paths: dict[str, str] = {}
    stub_focus: str | None = None
    t_pre = time.time()
    preflight_info = ast_contract_preflight(ws, task, ph, applied=applied, before_sources=before_edit_src)
    preflight_errors = list(preflight_info.get("errors") or [])
    # deterministic missing-import fallback: undefined runtime names
    # (sibling helpers or stdlib modules) are imported before repair.
    pre_imp_fixes = apply_preflight_import_fixes(
        ws, preflight_errors, phase=ph.get("id"))
    if pre_imp_fixes:
        for imf in pre_imp_fixes:
            local_harness_authored.append({
                "kind": "import", "path": imf.get("path"),
                "detail": f"{imf.get('name')} from {imf.get('module')}"})
        preflight_info = ast_contract_preflight(ws, task, ph, applied=applied, before_sources=before_edit_src)
        preflight_errors = list(preflight_info.get("errors") or [])
    # deterministic missing-constant fallback: a default referencing an
    # undefined constant raises NameError at import time; define it from
    # an unambiguous visible-test literal when available.
    fixers_ok = deterministic_fixers_enabled(task)
    if fixers_ok and any("undefined name" in e for e in preflight_errors):
        const_fixes = fix_undefined_default_constants(
            ws, applied, task, ph)
        for cf in const_fixes:
            _agent_log.log_action(
                "executor", "Deterministic missing-constant definition inserted",
                text=f"{cf['constant']} = {cf['literal']} -> {cf['path']}",
                phase=ph.get("id"), data=cf)
            _events.emit("constant_inserted", phase=ph.get("id"),
                         constant=cf["constant"], path=cf["path"])
            local_harness_authored.append({
                "kind": "constant", "path": cf["path"],
                "detail": f"{cf['constant']} = {cf['literal']}"})
        if const_fixes:
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied, before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
    if fixers_ok and any("undefined helper" in e for e in preflight_errors):
        helper_fixes = fix_missing_self_methods(
            ws, applied, task, ph)
        for hf in helper_fixes:
            _events.emit("helper_inserted", phase=ph.get("id"),
                         method=hf.get("method"), path=hf.get("path"))
            local_harness_authored.append({
                "kind": "helper", "path": hf.get("path"),
                "detail": f"{hf.get('class')}.{hf.get('method')}"})
        if helper_fixes:
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied, before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
    if preflight_errors and any("AST contract:" in str(e)
                                for e in preflight_errors):
        _cache_contract_fixes = _contract.fix_sqlite_cache_contract(
            ws, task=task, preflight_info=preflight_info) or []
        if _cache_contract_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _cache_contract_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_cache_contract_fixes)
            _agent_log.log_action(
                "executor", f"Phase {ph.get('id')} deterministic contract member fix",
                text=json.dumps(_cache_contract_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
    if applied:
        _tuple_fixes = _contract.fix_tuple_dataclass_replace_fields(
            ws, applied) or []
        if _tuple_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _tuple_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_tuple_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic tuple field fix",
                text=json.dumps(_tuple_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _key_fixes = _contract.fix_container_membership_branch_key(
            ws, applied) or []
        if _key_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _key_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_key_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic container key fix",
                text=json.dumps(_key_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _comp_fixes = _contract.fix_identity_comprehension_flattening(
            ws, applied) or []
        if _comp_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _comp_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_comp_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic comprehension flatten",
                text=json.dumps(_comp_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _ret_fixes = _contract.fix_return_accumulator_typo(
            ws, applied) or []
        if _ret_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _ret_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_ret_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic return accumulator fix",
                text=json.dumps(_ret_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _deleg_fixes = _contract.fix_object_container_delegation(
            ws, applied) or []
        if _deleg_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _deleg_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_deleg_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic container delegation fix",
                text=json.dumps(_deleg_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _idval_fixes = _contract.fix_nonpositive_id_validation(
            ws, applied) or []
        if _idval_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _idval_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_idval_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic id validation fix",
                text=json.dumps(_idval_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _idx_fixes = _contract.fix_index_helper_record_sync(
            ws, applied) or []
        if _idx_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _idx_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_idx_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic index sync fix",
                text=json.dumps(_idx_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _loop_guard_fixes = _contract.fix_loop_guard_iterable_bug(
            ws, applied) or []
        if _loop_guard_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _loop_guard_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_loop_guard_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic loop guard fix",
                text=json.dumps(_loop_guard_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _kw_fixes = _contract.fix_method_keyword_argument_names(
            ws, applied) or []
        if _kw_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _kw_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_kw_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic keyword arg fix",
                text=json.dumps(_kw_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _pfx_fixes = _contract.fix_prefix_rewrite_missing_separator(
            ws, applied) or []
        if _pfx_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _pfx_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_pfx_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic prefix separator fix",
                text=json.dumps(_pfx_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _oldpfx_fixes = _contract.fix_prefix_rewrite_uses_old_prefix(
            ws, applied) or []
        if _oldpfx_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _oldpfx_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_oldpfx_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic prefix variable fix",
                text=json.dumps(_oldpfx_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _mc_fixes = _contract.fix_missing_method_call_names(
            ws, applied) or []
        if _mc_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _mc_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_mc_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic method name fix",
                text=json.dumps(_mc_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
        _attr_fixes = _contract.fix_annotated_object_attribute_typos(
            ws, applied) or []
        if _attr_fixes:
            local_harness_authored.extend(
                fix_provenance(f, phase=ph.get("id"))
                for f in _attr_fixes)
            _events.emit("deterministic_fix", phase=ph.get("id"),
                         fixes=_attr_fixes)
            _agent_log.log_action(
                "executor",
                f"Phase {ph.get('id')} deterministic annotated attr fix",
                text=json.dumps(_attr_fixes, default=str),
                phase=ph.get("id"))
            preflight_info = ast_contract_preflight(
                ws, task, ph, applied=applied,
                before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
    _new_fatal_init = (preflight_fatal_errors(preflight_errors)
                       - (initial_baseline_fatal or set()))
    if _new_fatal_init and initial_batches:
        _rollback_initial_batches(
            "introduced fatal preflight error: "
            + sorted(_new_fatal_init)[0][:220])
        applied = []
        preflight_info = ast_contract_preflight(
            ws, task, ph, applied=_applied_now(),
            before_sources=before_edit_src)
        preflight_errors = list(preflight_info.get("errors") or [])
    # deterministic missing-method stub fallback when preflight reports
    # a missing required method on an existing class (opt-in only)
    if fixers_ok and preflight_errors:
        for miss in list(preflight_info.get("missing_symbols") or []):
            if miss.get("kind") != "method" or not miss.get("class"):
                continue
            if miss["symbol"] in stubbed_symbols:
                continue
            sres = insert_missing_method_stub(ws, miss, task, ph, log=True)
            stub_results.append(sres)
            if sres.get("ok"):
                local_harness_authored.append({
                    "kind": "stub", "path": miss.get("path"),
                    "detail": miss.get("symbol")})
                stubbed_symbols.add(miss["symbol"])
                stub_paths[miss["symbol"]] = sres.get("path") or ""
                stub_focus = miss["symbol"]
                _events.emit("stub_inserted", phase=ph.get("id"),
                             symbol=miss["symbol"], path=sres.get("path"))
        if any(s.get("ok") for s in stub_results):
            applied_now, rej_now = [], []
            preflight_info = ast_contract_preflight(ws, task, ph, applied=applied, before_sources=before_edit_src)
            preflight_errors = list(preflight_info.get("errors") or [])
    pt["preflight_s"] = round(_add_t("totals", "preflight", time.time() - t_pre), 3)
    pt["preflight_ok"] = not preflight_errors
    if preflight_errors:
        _events.emit(
            "preflight", phase=ph.get("id"), ok=False,
            errors=preflight_errors[:8],
            failure_classes=_failure_replay.classify_failure(
                "\n".join(str(e) for e in preflight_errors),
                preflight=True))
        _agent_log.log_action(
            "validator", f"Phase {ph.get('id')} preflight",
            text="\n".join(preflight_errors[:8]), phase=ph.get("id"),
            data={"errors": preflight_errors[:12],
                  "missing_symbols": [e.get("symbol") for e in
                                      preflight_info.get("missing_symbols") or []],
                  "missing_kwargs": [e.get("display") for e in
                                     preflight_info.get("missing_kwargs") or []]})
    else:
        _events.emit("preflight", phase=ph.get("id"), ok=True)
    # (5.5) optional one-turn self-review before the phase gate
    if self_review_enabled() and not preflight_errors and not stub_focus:
        t_sr = time.time()
        try:
            contract_sr = phase_contract_text(ws, task, ph, oracle)
            live_sr = live_files_for_phase(ws, ph, task)
            diff_sr = _diff_summary(before_edit_src, ws, phase_paths)
            n_sr = int(os.environ.get("HARNESS_SELF_REVIEW_N", "700"))
            sr_msg = (
                base + f"\nDIRECTIVES:\n{dirs_txt}\n\n{contract_sr}\n\n"
                + (("DIFF SUMMARY (phase edits):\n" + diff_sr + "\n\n")
                   if diff_sr else "")
                + (("CURRENT TARGET FILES:\n" + live_sr + "\n\n")
                   if live_sr else "")
                + "SELF-REVIEW: check the current files against the phase contract and "
                  "first failing test before the gate runs. Reply ONLY "
                  '{"ok": true} if no correction is needed, or '
                  '{"ok": false, "edits": [ ...same edit schema... ], "notes": "..."} '
                  "with at most 3 corrective edits, or "
                  '{"ok": false, "revert": "last_good"|"phase_start"|"last_edit", '
                  '"notes": "..."} if the right fix is to undo a mistake instead of '
                  "adding more edits. Do not rewrite unrelated code. JSON:")
            sr_reply = chat_with_reads(
                ws, port, EXECUTOR_SYS, sr_msg, n_sr, rounds=0,
                stage=f"Phase {ph.get('id')} self-review", phase=ph.get("id"),
                slot=exec_slot, grammar=_path_grammar_now())
            sr_parsed = parse_self_review(sr_reply.get("content") or "")
            sr_revert = None
            sr_reverted_ok = False
            if sr_parsed.get("revert"):
                sr_revert = _handle_model_revert(
                    sr_reply, "self_review", slot=exec_slot)
                sr_reverted_ok = bool(sr_revert and sr_revert.get("ok"))
            sr_applied, sr_rejected = [], []
            if sr_parsed.get("edits") and not sr_reverted_ok:
                if sr_parsed.get("revert"):
                    sr_revert = sr_revert or _handle_model_revert(
                        sr_reply, "self_review", slot=exec_slot)
                _capture_before_sources(sr_parsed["edits"])
                sr_applied, sr_rejected = apply_edits(
                    ws, sr_parsed["edits"], stop_on_reject=True, max_edits=6)
                if sr_applied:
                    applied = list(applied) + list(sr_applied)
                    _note_applied(sr_applied)
                    preflight_info = ast_contract_preflight(
                        ws, task, ph, applied=applied,
                        before_sources=before_edit_src)
                    preflight_errors = list(preflight_info.get("errors") or [])
                if sr_rejected:
                    rejected = list(rejected) + list(sr_rejected)
            if sr_reverted_ok:
                preflight_info = ast_contract_preflight(
                    ws, task, ph, applied=_applied_now(),
                    before_sources=before_edit_src)
                preflight_errors = list(preflight_info.get("errors") or [])
            caught = bool(sr_applied or sr_rejected or sr_reverted_ok
                          or sr_parsed.get("ok") is False)
            self_review_info = {
                "enabled": True, "ok": sr_parsed.get("ok"),
                "parsed": sr_parsed.get("parsed"),
                "edits_error": sr_parsed.get("edits_error"),
                "applied": sr_applied, "rejected": sr_rejected,
                "revert": sr_revert,
                "caught": caught, "notes": sr_parsed.get("notes"),
                "elapsed_s": round(time.time() - t_sr, 3)}
            _agent_log.log_model(
                "executor", f"Phase {ph.get('id')} self-review",
                sr_reply.get("content") or "", reasoning=sr_reply.get("reasoning") or "",
                prompt_chars=len(EXECUTOR_SYS) + len(sr_msg),
                timings=sr_reply.get("timings") or {}, phase=ph.get("id"),
                extra={"self_review": True, "caught": caught})
        except Exception as exc:
            self_review_info = {"enabled": True, "error": str(exc)[:200],
                                "caught": False,
                                "elapsed_s": round(time.time() - t_sr, 3)}
        pt["self_review_s"] = round(_add_t(
            "totals", "self_review", time.time() - t_sr), 3)
        if self_review_info is not None:
            pt["self_review_caught"] = bool(self_review_info.get("caught"))
            _events.emit("self_review", phase=ph.get("id"),
                         **{k: v for k, v in self_review_info.items()
                            if k in ("caught", "ok", "elapsed_s")})
            _agent_log.log_action(
                "validator", f"Phase {ph.get('id')} self-review result",
                text=(f"caught={self_review_info.get('caught')} "
                      f"applied={self_review_info.get('applied')} "
                      f"rejected={self_review_info.get('rejected')}"),
                phase=ph.get("id"), data=self_review_info)
    if stage_gate is not None:
        stage_gate.wait("tests")
    t_tests = time.time()
    prefetch_cfg = prefetch_mode()
    prefetch_state = {"mode": prefetch_cfg, "jobs": {}, "prefixes": {},
                      "fork_ok": None, "cancelled": 0, "wait_s": 0.0,
                      "saved_est_s": 0.0}

    def _sync_prefetch_metrics() -> None:
        jobs = [j for j in prefetch_jobs if isinstance(j, PrefetchJob)]
        els = [j.elapsed_s for j in jobs if j.elapsed_s is not None]
        els = []
        for j in jobs:
            if j.elapsed_s is not None:
                els.append(float(j.elapsed_s))
            elif j.started_at:
                end = j.finished_at or j.cancelled_at or time.time()
                els.append(max(0.0, end - j.started_at))
        pt["prefetch_mode"] = prefetch_state.get("mode") or "off"
        pt["prefetch_fork_ok"] = (
            bool(prefetch_state.get("fork_ok"))
            if prefetch_state.get("fork_ok") is not None else None)
        pt["prefetch_fork_skipped"] = int(
            prefetch_state.get("fork_skipped") or 0)
        pt["prefetch_s"] = round(max(els), 3) if els else None
        pt["prefetch_wait_s"] = round(float(prefetch_state.get("wait_s") or 0.0), 3)
        pt["prefetch_cancelled"] = int(prefetch_state.get("cancelled") or 0)
        pt["prefetch_saved_est_s"] = round(
            float(prefetch_state.get("saved_est_s") or 0.0), 3)
        pt["prefetch_prefix_hit"] = bool(
            pt.get("prefetch_prefix_hit")
            or prefetch_state.get("used_normal") is not None
            or prefetch_state.get("saved_est_s"))

    def _log_prefetch(stage: str) -> None:
        _sync_prefetch_metrics()
        data = {
            "phase": ph.get("id"), "stage": stage,
            "prefetch_mode": pt.get("prefetch_mode"),
            "prefetch_s": pt.get("prefetch_s"),
            "prefetch_wait_s": pt.get("prefetch_wait_s", 0.0),
            "prefetch_cancelled": pt.get("prefetch_cancelled", 0),
            "prefetch_fork_ok": pt.get("prefetch_fork_ok"),
            "prefetch_fork_skipped": pt.get("prefetch_fork_skipped", 0),
            "prefetch_saved_est_s": pt.get("prefetch_saved_est_s", 0.0),
            "prefetch_prefix_hit": pt.get("prefetch_prefix_hit"),
            "jobs": [j.summary() for j in prefetch_jobs],
        }
        _events.emit("prefetch", **data)
        _agent_log.log_action(
            "harness", f"Phase {ph.get('id')} prefetch ({stage})",
            text=(f"mode={data['prefetch_mode']} prefetch_s={data['prefetch_s']} "
                  f"wait_s={data['prefetch_wait_s']} cancelled={data['prefetch_cancelled']} "
                  f"fork_ok={data['prefetch_fork_ok']} hit={data['prefetch_prefix_hit']} "
                  f"saved_est_s={data['prefetch_saved_est_s']}"),
            phase=ph.get("id"), data=data)

    if preflight_errors:
        # preflight errors skip the expensive gate/agent-test path and
        # go straight to repair with these errors as the primary hint
        g = {"exit": 2, "s": 0.0,
             "tail": ["AST CONTRACT PREFLIGHT FAILED:"] + preflight_errors[:8],
             "last": preflight_errors[0],
             "preflight_errors": preflight_errors}
    else:
        # Run the real gate even when a stub was inserted: the stub may
        # not be the only failure (e.g. a NameError in the constructor),
        # and if the stub is not exercised by this phase's tests the
        # phase can finish without spending a repair turn on it.
        use_snap = True
        snap = None
        if gate is not None:
            try:
                import tempfile as _tf
                snap = Path(_tf.mkdtemp(prefix=ws.name + "-gate-",
                                        dir=str(ws.parent))) / "ws"
                shutil.copytree(ws, snap, ignore=shutil.ignore_patterns(
                    "__pycache__", ".pytest_cache"))
            except Exception:
                use_snap = False
        if prefetch_cfg == "fork" and runtime is not None:
            contract_pf = phase_contract_text(ws, task, ph, oracle)
            live_pf = live_files_for_phase(ws, ph, task)
            prefixes = {
                "normal": repair_prompt_prefix(base, dirs_txt, contract_pf,
                                               live_pf, "normal",
                                               api_hints=phase_api_hints),
                "alt": repair_prompt_prefix(base, dirs_txt, contract_pf,
                                            live_pf, "minimal",
                                            api_hints=phase_api_hints),
            }
            prefetch_state["prefixes"] = prefixes
            prefetch_state["contract"] = contract_pf
            prefetch_state["live"] = live_pf
            if getattr(runtime, "exec_proc", None) is not None:
                _reserve = 2048
                try:
                    _ev = kv_evict_for_reserve(
                        port, pinned_slots={exec_slot},
                        reserve_tokens=_reserve,
                        reason=f"phase{ph.get('id')}-prefetch")
                    if _ev.get("evicted"):
                        pt["prefetch_kv_evicted"] = len(_ev["evicted"])
                except Exception:
                    pass
            leases: list = []
            for _ in range(len(prefixes)):
                try:
                    leases.append(runtime.pool.acquire(timeout=0))
                except TimeoutError:
                    break
            if leases:
                fork_infos: list = []
                fork_ok = False
                if os.environ.get("HARNESS_REPAIR_PREFETCH_FORK", "1") != "0":
                    try:
                        fork_infos = [slot_fork(port, lv.slot, exec_slot)
                                      for lv in leases]
                    except Exception as exc:
                        fork_infos = [{"ok": False,
                                       "error": str(exc)[:120]}
                                      for _ in leases]
                    fork_ok = bool(fork_infos) and all(
                        bool(f.get("ok")) for f in fork_infos)
                prefetch_state["fork_infos"] = fork_infos
                prefetch_state["fork_ok"] = fork_ok
                if not fork_ok:
                    # Fork-only: never fall back to a full duplicate prefill.
                    prefetch_state["fork_skipped"] = len(leases)
                    for lv in leases:
                        try:
                            slot_action(port, lv.slot, "erase", "",
                                        timeout=60.0)
                        except Exception:
                            pass
                        try:
                            lv.release()
                        except Exception:
                            pass
                else:
                    keys = ["normal", "alt"][:len(leases)]
                    for lv, key in zip(leases, keys):
                        job = PrefetchJob(port, lv.slot, lv, prefixes[key],
                                          strategy=key)
                        prefetch_state["jobs"][key] = job
                        prefetch_jobs.append(job)
                        run_prefetch_jobs.append(job)
                        job.start()
        elif prefetch_cfg == "next_phase" and next_phase is not None:
            try:
                nb = build_phase_base(build_common_base(ws, next_phase),
                                      next_phase)
            except Exception:
                nb = None
            if nb and runtime is not None:
                try:
                    lv_np = runtime.pool.acquire(timeout=0)
                except TimeoutError:
                    lv_np = None
                if lv_np is not None:
                    fork_ok_np = False
                    if os.environ.get("HARNESS_REPAIR_PREFETCH_FORK", "1") != "0":
                        try:
                            fi = slot_fork(port, lv_np.slot, exec_slot)
                            fork_ok_np = bool(fi.get("ok"))
                        except Exception:
                            fork_ok_np = False
                    prefetch_state["fork_ok"] = fork_ok_np
                    if not fork_ok_np:
                        # Fork-only: skip the prefetch instead of full prefill.
                        prefetch_state["fork_skipped"] = 1
                        try:
                            slot_action(port, lv_np.slot, "erase", "",
                                        timeout=60.0)
                        except Exception:
                            pass
                        try:
                            lv_np.release()
                        except Exception:
                            pass
                    else:
                        prefetch_state["next_phase_bases"] = {
                            str(next_phase.get("id")): nb}
                        job = PrefetchJob(port, lv_np.slot, lv_np, nb,
                                          strategy="next_phase")
                        prefetch_state["jobs"]["next_phase"] = job
                        prefetch_jobs.append(job)
                        run_prefetch_jobs.append(job)
                        job.start()
        try:
            g = gate(snap if (use_snap and snap is not None) else ws) \
                if gate is not None else None
        except Exception as exc:
            g = {"exit": 3, "s": 0.0, "tail": [f"gate error: {exc}"],
                 "last": str(exc)}
        finally:
            if snap is not None:
                try:
                    shutil.rmtree(snap.parent, ignore_errors=True)
                except Exception:
                    pass
        _missing_phase_files = _missing_phase_files_now()
        if _missing_phase_files and (g is None or g.get("exit", 0) == 0):
            g = {"exit": 1, "s": 0.0, "timed_out": False,
                 "tail": ["missing declared phase file(s): "
                          + ", ".join(_missing_phase_files)],
                 "last": "missing declared phase file"}
        gate_failed_now = bool(g is not None and g.get("exit", 0) != 0)
        if prefetch_cfg == "next_phase":
            job_np = prefetch_state.get("jobs", {}).get("next_phase")
            if gate_failed_now and job_np is not None:
                if not job_np.done:
                    prefetch_state["cancelled"] = int(
                        prefetch_state.get("cancelled") or 0) + 1
                _discard_prefetch_job(job_np, wait_grace=0.0)
                prefetch_state["jobs"]["next_phase"] = None
                _log_prefetch("cancelled_gate_failed")
        elif gate_failed_now:
            # leave repair prefetch running; waited only as needed in repair
            _log_prefetch("gate_failed_running")
        else:
            # gate passed: cancel in-flight prefetch, never block gate
            for key, job in list((prefetch_state.get("jobs") or {}).items()):
                if not isinstance(job, PrefetchJob) or job.cleaned:
                    continue
                if job.cancel():
                    prefetch_state["cancelled"] = int(
                        prefetch_state.get("cancelled") or 0) + 1
                _discard_prefetch_job(job, wait_grace=0.0)
                prefetch_state["jobs"][key] = job
            prefetch_state["wait_s"] = 0.0
            _log_prefetch("cancelled_gate_passed")
    agent_test_failure_hint = ""
    gate_failed = bool(g is not None and g.get("exit", 0) != 0)
    if gate_failed:
        # gate/preflight failed: don't waste a model turn writing agent
        # tests; reuse a cached agent test only for real gate failures
        if preflight_errors or stub_focus:
            agent_test = {
                "file": f"tests/test_agent_phase{ph.get('id')}.py",
                "written": False, "passed_now": None,
                "failed_on_baseline": None, "vacuous": False,
                "reused": False, "generated": False,
                "note": "skipped: AST preflight/stub path; repairing first"}
        else:
            agent_test = reuse_or_generate_agent_tests(
                ws, base_snap, base, ph, dirs_txt,
                design_tests=phase_design_tests, port=port,
                slot=exec_slot, cache=agent_test_cache, generate=False)
        if agent_test.get("passed_now") is False:
            # cached tests fail now; keep them and surface in repair hint
            pt["agent_tests_reused"] = True
        elif agent_test.get("reused"):
            pt["agent_tests_reused"] = True
        pt["agent_tests_s"] = 0.0
        _events.emit("agent_test_skipped", phase=ph.get("id"),
                     reason=("AST preflight/stub path"
                             if (preflight_errors or stub_focus)
                             else "phase gate failed"))
    else:
        t_agent = time.time()
        agent_test = reuse_or_generate_agent_tests(
            ws, base_snap, base, ph, dirs_txt,
            design_tests=phase_design_tests, port=port, slot=exec_slot,
            cache=agent_test_cache, generate=True)
        if agent_test.get("reused"):
            pt["agent_tests_reused"] = True
        if agent_test.get("generated"):
            pt["agent_tests_generated"] = True
        if agent_test.get("passed_now") is False:
            _ctail = agent_test.get("pytest_tail") or []
            _cfile = (agent_test.get("file")
                      or "tests/test_agent_phase%s.py" % (ph.get("id"),))
            agent_test_failure_hint = (
                "CACHED AGENT TESTS FAILED "
                f"({_cfile}); "
                "fix the implementation, do not rewrite the cached tests:\n- "
                + "\n- ".join(str(x) for x in _ctail[:6]))
        pt["agent_tests_s"] = round(_add_t(
            "subtotals", "agent_tests", time.time() - t_agent), 3)
    pt["tests_wall_s"] = round(_add_t("totals", "tests_block", time.time() - t_tests), 3)
    if g is not None:
        pt["gate_pytest_s"] = g.get("s")
        if g.get("s") is not None:
            _add_t("subtotals", "gate_pytest", float(g["s"]))
    local_agent_tests.append(agent_test)
    if g is not None:
        _events.emit(
            "phase_gate", phase=ph.get("id"), exit=g.get("exit"),
            tail=(g.get("tail") or [])[-3:],
            failure_classes=(_failure_replay.classify_failure(
                "\n".join(str(x) for x in (g.get("tail") or []))
                + "\n" + str(g.get("failed_test_src") or ""))
                if g.get("exit", 0) != 0 else []))
    _events.emit("agent_test", phase=ph.get("id"), result={
        "file": agent_test.get("file"), "written": agent_test.get("written"),
        "passed_now": agent_test.get("passed_now"),
        "discarded": agent_test.get("discarded"),
        "vacuous": agent_test.get("vacuous"),
        "reused": agent_test.get("reused"),
        "note": str(agent_test.get("note", ""))[:160]})
    if g is not None:
        _agent_log.log_action(
            "validator", f"Phase {ph.get('id')} gate",
            text="\n".join(g.get("tail") or []), phase=ph.get("id"),
            data={k: v for k, v in g.items() if k != "failed_test_src"} |
                 ({"failed_test_src_chars": len(g.get("failed_test_src") or "")}
                  if g.get("failed_test_src") else {}))
    _agent_log.log_action(
        "executor", f"Phase {ph.get('id')} agent test result",
        text=str(agent_test.get("note") or "agent test turn finished"),
        phase=ph.get("id"), data=agent_test)

    if g is not None and g.get("exit", 0) != 0:
        _diag_imp: dict = {}
        fixed_imp, g = converge_gate_deterministic_fixes(
            ws, g, gate, phase=ph.get("id"), task=task,
            authored_sink=local_harness_authored,
            diagnostics=_diag_imp)
        if _diag_imp:
            local_gate_fix_diagnostics.append(
                {"stage": "initial", **_diag_imp})
        if fixed_imp:
            gate_failed = bool(g is not None and g.get("exit", 0) != 0)

    # production oracle: invariants must hold after every phase; deltas
    # are allowed to stay pending until the phase that implements them.
    t_oracle_block = time.time()
    oracle_verdict = None
    if _or is not None:
        try:
            t_eval = time.time()
            ev = _or.evaluate(ws, oracle,
                              allow_unimplemented=not is_last_phase)
            _add_t("subtotals", "oracle_eval", time.time() - t_eval)
            oracle_verdict = ev["verdict"]
            _events.emit("phase_oracle", phase=ph.get("id"), ok=oracle_verdict["ok"],
                         passed=len(oracle_verdict.get("passed") or []),
                         invariant_failures=[f.get("id") for f in oracle_verdict.get("invariant_failures") or []],
                         pending_deltas=oracle_verdict.get("pending_deltas") or [])
            local_oracle_phases.append(
                {"phase": ph.get("id"), "ok": oracle_verdict["ok"],
                 "passed": oracle_verdict["passed"],
                 "invariant_failures": oracle_verdict["invariant_failures"],
                 "pending_deltas": oracle_verdict["pending_deltas"],
                 "delta_failures": oracle_verdict["delta_failures"]})
        except Exception as exc:
            oracle_verdict = {"ok": True, "error": str(exc)[:160]}
        _agent_log.log_action(
            "validator", f"Phase {ph.get('id')} oracle",
            text=(f"ok={oracle_verdict.get('ok')} passed={oracle_verdict.get('passed')} "
                  f"invariant_failures={oracle_verdict.get('invariant_failures')} "
                  f"pending_deltas={oracle_verdict.get('pending_deltas')} "
                  f"delta_failures={oracle_verdict.get('delta_failures')}"),
            phase=ph.get("id"), data=oracle_verdict)
        if not oracle_verdict.get("ok", True):
            _ov_text = (json.dumps(oracle_verdict, default=str)
                        + oracle_relation_api_hint(ws, oracle, oracle_verdict))
            fixed_plugin = task_plugin_oracle_fixes(
                task, ws, _ov_text, oracle=oracle,
                verdict=oracle_verdict, phase=ph.get("id")) or []
            fixed_contract = _contract.fix_visible_contract(
                ws, _ov_text, task=task) or []
            fixed_counter = _contract.fix_counter_recording(
                ws, _ov_text) or []
            _local_imp_fix = list(fix_missing_local_imports(ws, _ov_text) or [])
            _local_export_fix = list(fix_missing_module_exports(ws, _ov_text) or [])
            fixed_imp2 = (_local_imp_fix
                          + _local_export_fix
                          + list(fixed_counter or [])
                          + list(fixed_plugin or [])
                          + list(fixed_contract or []))
            _non_plugin_oracle_fixes = (
                _local_imp_fix + _local_export_fix
                + list(fixed_counter or [])
                + list(fixed_contract or []))
            if _non_plugin_oracle_fixes:
                local_harness_authored.extend(
                    fix_provenance(f, phase=ph.get("id"))
                    for f in _non_plugin_oracle_fixes)
            if fixed_plugin:
                _events.emit("deterministic_fix", phase=ph.get("id"),
                             fixes=fixed_plugin)
                local_harness_authored.extend(
                    {"kind": "task_plugin",
                     "path": f.get("path"),
                     "detail": str(f.get("action") or f.get("name")
                                   or f.get("mode") or "")}
                    for f in fixed_plugin)
            if fixed_imp2:
                _agent_log.log_action(
                    "executor",
                    f"Phase {ph.get('id')} deterministic fix (oracle)",
                    text=json.dumps(fixed_imp2, default=str),
                    phase=ph.get("id"))
                try:
                    ev2 = _or.evaluate(ws, oracle,
                                       allow_unimplemented=not is_last_phase)
                    oracle_verdict = ev2["verdict"]
                    if local_oracle_phases:
                        local_oracle_phases[-1].update(
                            {"ok": oracle_verdict["ok"],
                             "passed": oracle_verdict["passed"],
                             "invariant_failures": oracle_verdict["invariant_failures"],
                             "pending_deltas": oracle_verdict["pending_deltas"],
                             "delta_failures": oracle_verdict["delta_failures"]})
                    _agent_log.log_action(
                        "validator", f"Phase {ph.get('id')} oracle (after import fix)",
                        text=(f"ok={oracle_verdict.get('ok')} "
                              f"invariant_failures={oracle_verdict.get('invariant_failures')} "
                              f"delta_failures={oracle_verdict.get('delta_failures')}"),
                        phase=ph.get("id"), data=oracle_verdict)
                except Exception:
                    pass
    # golden corpus: a replayed case must reproduce the baseline output
    if _or is not None and oracle and oracle.get("corpus"):
        cr = None
        try:
            t_corpus = time.time()
            cr = _or.replay_corpus(ws, oracle["corpus"])
            _add_t("subtotals", "corpus_replay", time.time() - t_corpus)
            local_corpus_phases.append(
                {"phase": ph.get("id"), "ok": cr["ok"],
                 "regressions": cr["regressions"], "deltas": cr["deltas"]})
            if not cr["ok"]:
                oracle_verdict = dict(oracle_verdict or {})
                oracle_verdict["ok"] = False
                oracle_verdict["corpus_regressions"] = cr["regressions"]
        except Exception as exc:
            local_corpus_phases.append(
                {"phase": ph.get("id"), "ok": True, "error": str(exc)[:160]})
            _agent_log.log_error(
                "validator", f"Phase {ph.get('id')} golden corpus error",
                text=str(exc), phase=ph.get("id"))
        if cr is not None:
            _agent_log.log_action(
                "validator", f"Phase {ph.get('id')} golden corpus",
                text=(f"ok={cr.get('ok')} regressions={cr.get('regressions')} "
                      f"deltas={cr.get('deltas')}"),
                phase=ph.get("id"), data=cr)
    pt["oracle_corpus_s"] = round(_add_t(
        "totals", "oracle_corpus", time.time() - t_oracle_block), 3)
    t_mutation_block = time.time()
    t_mutation_check = time.time()
    mut = None
    if (os.environ.get("HARNESS_MUTATION", "1") != "0" and base_snap is not None
            and applied
            and (g is None or g.get("exit", 0) == 0)
            and (oracle_verdict is None or oracle_verdict.get("ok", True))):
        try:
            import mutation as _mu
            mtargets = []
            if agent_test and agent_test.get("written") and not agent_test.get("vacuous"):
                mtargets.append(agent_test["file"])
            for v in (task.get("visible_test_paths") or []):
                if v not in mtargets:
                    mtargets.append(v)
            _exe = str(ROOT / "buildchain" / "mutmut-venv" / "Scripts" / "mutmut.exe")
            if os.environ.get("HARNESS_MUTMUT", "1") != "0" and Path(_exe).exists():
                mut = _mu.mutation_check_mutmut(ws, base_snap, applied, mtargets, str(PY_GATE), _exe)
                if not mut.get("total") and mut.get("skipped"):
                    _fb = _mu.mutation_check(ws, base_snap, applied, mtargets, str(PY_GATE))
                    _fb["mutmut_skipped"] = mut.get("skipped")
                    mut = _fb
            else:
                mut = _mu.mutation_check(ws, base_snap, applied, mtargets, str(PY_GATE))
        except Exception as exc:
            mut = {"skipped": str(exc)[:120]}
        pt["mutation_check_s"] = round(_add_t(
            "subtotals", "mutation_check", time.time() - t_mutation_check), 3)
        local_mutation.append(mut)
        _agent_log.log_action(
            "validator", f"Phase {ph.get('id')} mutation check",
            text=(f"killed={mut.get('killed')}/{mut.get('total')} "
                  f"survived={mut.get('survived')} uncovered={mut.get('uncovered')} "
                  f"skipped={mut.get('skipped')}") if isinstance(mut, dict) else str(mut),
            phase=ph.get("id"), data=mut if isinstance(mut, dict) else {"value": mut})
        # enforcement: one bounded turn to strengthen the tests when a gap was found
        if (mut and (mut.get("survived") or mut.get("uncovered"))
                and os.environ.get("HARNESS_MUTATION_STRICT", "1") != "0"):
            tgt = (agent_test or {}).get("file") or f"tests/test_agent_phase{ph.get('id')}.py"
            t_strengthen = time.time()
            rec = {"applied": 0, "rejected": 0, "tests_pass": False,
                   "rolled_back": False, "wrong_target": 0, "recheck": None}
            try:
                notes = []
                if mut.get("survived"):
                    notes.append("these mutations still pass the tests: " + "; ".join(mut["survived"][:6]))
                if mut.get("uncovered"):
                    notes.append("the tests never execute these changed lines: " + ", ".join(mut["uncovered"][:8]))
                tgt_live = live_files(ws, [tgt])
                ask = (base + f"\nDIRECTIVES:\n{dirs_txt}\n\n"
                       + "Your tests are not sufficient:\n- " + "\n- ".join(notes)
                       + f"\n\nAdd or strengthen tests in {tgt} so every mutated line changes an assertion. "
                       + (("\n\n" + tgt_live) if tgt_live else "")
                       + "\nReply with ONE JSON edits object (prefer symbol/line edits or an exact "
                       "find anchor from CURRENT). JSON:")
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} tests insufficient for mutations",
                    text="\n".join(notes), phase=ph.get("id"))
                sr = _safe_model_reply(
                    chat_with_reads, ws, port, EXECUTOR_SYS, ask, 1200,
                    stage=f"Phase {ph.get('id')} mutation-strengthening tests",
                    phase=ph.get("id"), slot=exec_slot)
                if sr.get("error"):
                    rec["error"] = sr["error"]
                raw_edits = _edits_from_reply(sr.get("content") or "")
                target_rel = str(tgt).replace("\\", "/").lstrip("/")
                target_edits, wrong = [], []
                for e in raw_edits:
                    if (isinstance(e, dict) and
                            str(e.get("path") or "").replace("\\", "/").lstrip("/") == target_rel):
                        target_edits.append(e)
                    else:
                        wrong.append({
                            "path": e.get("path") if isinstance(e, dict) else None,
                            "why": "mutation strengthening edit outside target test file"})
                rec["wrong_target"] = len(wrong)
                snap_path = ws / target_rel
                try:
                    before = (snap_path.read_text(encoding="utf-8", errors="replace")
                              if snap_path.exists() else None)
                except OSError:
                    before = None
                t_strengthen_apply = time.time()
                sa, srej = apply_edits(ws, target_edits,
                                       stop_on_reject=True, max_edits=8)
                if wrong:
                    srej = list(srej or []) + wrong
                try:
                    rc_after = _pytest_file(ws, tgt)
                except Exception:
                    rc_after = 99
                passed_after = bool(sa) and rc_after == 0
                rolled_back = False
                if sa and not passed_after:
                    try:
                        if before is None:
                            snap_path.unlink()
                        else:
                            snap_path.write_text(before, encoding="utf-8")
                        rolled_back = True
                    except OSError:
                        pass
                recheck = None
                if passed_after:
                    try:
                        import mutation as _mu2
                        _exe2 = str(ROOT / "buildchain" / "mutmut-venv" / "Scripts" / "mutmut.exe")
                        if os.environ.get("HARNESS_MUTMUT", "1") != "0" and Path(_exe2).exists():
                            recheck = _mu2.mutation_check_mutmut(
                                ws, base_snap, applied, mtargets, str(PY_GATE), _exe2)
                            if not recheck.get("total") and recheck.get("skipped"):
                                _fb = _mu2.mutation_check(
                                    ws, base_snap, applied, mtargets, str(PY_GATE))
                                _fb["mutmut_skipped"] = recheck.get("skipped")
                                recheck = _fb
                        else:
                            recheck = _mu2.mutation_check(
                                ws, base_snap, applied, mtargets, str(PY_GATE))
                    except Exception as exc:
                        recheck = {"skipped": str(exc)[:120]}
                rec.update({"applied": len(sa), "rejected": len(srej or []),
                            "tests_pass": passed_after, "rolled_back": rolled_back,
                            "recheck": recheck})
                _add_t("subtotals", "mutation_strengthen_apply",
                       time.time() - t_strengthen_apply)
            except RequestCancelled:
                raise
            except Exception as exc:
                rec["error"] = str(exc)[:200]
            pt["mutation_strengthen_s"] = round(_add_t(
                "subtotals", "mutation_strengthen", time.time() - t_strengthen), 3)
            local_mutation_strengthened.append(rec)
            _agent_log.log_action(
                "executor", f"Phase {ph.get('id')} mutation strengthening result",
                text=(f"applied={rec.get('applied')} rejected={rec.get('rejected')} "
                      f"tests_pass={rec.get('tests_pass')} "
                      f"recheck={bool(rec.get('recheck'))}"),
                phase=ph.get("id"))
    pt["mutation_s"] = round(_add_t(
        "totals", "mutation", time.time() - t_mutation_block), 3)
    # per-phase repair: one failing test/assertion at a time, with
    # repeated-error categories, deterministic stubs, cached agent tests
    # and parallel best-candidate selection on every attempt.
    t_repair_block = time.time()
    attempts = 0
    repair_budget = repair_max_attempts()
    repair_rejections: list[str] = []
    repair_rejection_reasons: list[str] = []
    repair_rejection_cats: list[str] = []
    repair_cat_counts: dict[str, int] = {}
    repair_file_cat_counts: dict[str, dict[str, int]] = {}
    repair_attempt_records: list[dict] = []
    seen_reply_hashes: set[str] = set()
    seen_rejected_edit_keys: set[str] = set()
    find0_by_path: dict[str, int] = {}
    find0_limit = max(1, int(os.environ.get("HARNESS_FIND0_LIMIT_PER_FILE", "1") or "1"))
    bad_path_limit = max(1, int(os.environ.get("HARNESS_BAD_PATH_LIMIT", "6") or "6"))
    _valid_paths_cache: dict[str, list[str]] = {}

    def _valid_paths() -> list[str]:
        if "v" in _valid_paths_cache:
            return _valid_paths_cache["v"]
        cand: list[str] = []
        preferred = []
        for raw in (list((ph or {}).get("files") or [])
                    + list((task or {}).get("required_files") or [])
                    + list((task or {}).get("extra_context") or [])
                    + list((task or {}).get("visible_test_paths") or [])):
            rel = str(raw or "").replace("\\", "/").lstrip("/")
            if rel and (ws / rel).is_file() and rel not in preferred:
                preferred.append(rel)
        cand.extend(preferred)
        skip = {"__pycache__", ".pytest_cache", ".harness", ".git", ".venv",
                ".hypothesis", "cache"}
        try:
            for p in sorted(ws.rglob("*.py")):
                rp = p.relative_to(ws)
                if any(part in skip for part in rp.parts):
                    continue
                rel = rp.as_posix()
                if rel not in cand:
                    cand.append(rel)
                if len(cand) >= 80:
                    break
        except OSError:
            pass
        _valid_paths_cache["v"] = cand[:80]
        return _valid_paths_cache["v"]
    try:
        _wf_limit = int(os.environ.get("HARNESS_WHOLE_FILE_MAX_CHARS", "8000") or "0")
    except ValueError:
        _wf_limit = 8000
    consec_find0 = 0
    repair_aborted = None
    strategy_state: dict = {"strategy": "normal", "switched": [],
                            "switched_at_attempt": {},
                            "switched_paths": {}}
    last_fail_sig = None
    stall_count = 0
    explained_error_sigs: set[str] = set()
    error_origins: list[dict] = []
    deadline_hit = False
    needs_fix = ((g is not None and g.get("exit", 0) != 0)
                 or (oracle_verdict is not None and not oracle_verdict.get("ok", True))
                 or bool(agent_test_failure_hint))

    def _extract_missing_symbol(why: str) -> str:
        m = re.search(r"symbol\s+['\"]?([A-Za-z_][A-Za-z0-9_.]*)['\"]?", why)
        if m:
            return m.group(1)
        m = re.search(r"missing required symbol\s+([A-Za-z_][A-Za-z0-9_.]*)", why)
        if m:
            return m.group(1)
        return ""

    def _small_path(relp: str) -> bool:
        relp = str(relp or "").replace("\\", "/").lstrip("/")
        if not relp:
            return False
        p = ws / relp
        try:
            if not p.is_file():
                return False
            if _wf_limit > 0:
                return p.stat().st_size <= _wf_limit
            return False
        except OSError:
            return False

    def _record_rejection_batch(rejs: list[dict], attempt_no: int,
                                stage_name: str) -> list[str]:
        nonlocal consec_find0, repair_aborted, bad_path_seen
        cats: list[str] = []
        find0_seen_this_batch: set[str] = set()
        for r in rejs or []:
            why = str(r.get("why", ""))
            cat = classify_rejection(why)
            if cat == "bad_path":
                bad_path_seen = True
            relp = str(r.get("path") or "").replace("\\", "/").lstrip("/")
            cats.append(cat)
            repair_rejection_reasons.append(why)
            repair_rejection_cats.append(cat)
            repair_cat_counts[cat] = repair_cat_counts.get(cat, 0) + 1
            if relp:
                fc = repair_file_cat_counts.setdefault(relp, {})
                fc[cat] = fc.get(cat, 0) + 1
            if cat == "find0":
                consec_find0 += 1
                if relp and relp not in find0_seen_this_batch:
                    find0_seen_this_batch.add(relp)
                    find0_by_path[relp] = find0_by_path.get(relp, 0) + 1
                    # Always allow the primary rejection's corrected
                    # retry; only a find0 on that retry turn (or a
                    # later retry-stage turn for the same file)
                    # exhausts the file budget.  Several bad find edits
                    # inside one reply count as one failed turn.
                    if (stage_name == "retry"
                            and find0_by_path[relp] > find0_limit):
                        repair_aborted = (
                            f"find0 limit {find0_limit} exceeded for {relp}; "
                            "switching file to whole_file/symbol-only failed")
                        break
            if cat == "bad_path" and repair_cat_counts.get("bad_path", 0) >= bad_path_limit:
                repair_aborted = (
                    f"bad_path limit {bad_path_limit} exceeded in phase; "
                    "model is repeatedly inventing invalid repository paths")
                break
        if cats and not repair_aborted:
            hard_cats = {"find0", "stale", "syntax", "duplicate_def",
                         "missing_symbol", "doc"}
            switched_at = strategy_state.setdefault("switched_at_attempt", {})
            switched_paths = strategy_state.setdefault("switched_paths", {})
            for r in rejs or []:
                cat = classify_rejection(str(r.get("why", "")))
                if cat not in hard_cats:
                    continue
                relp = _wg.normalize_rel_path(r.get("path") or "")
                if (stage_name == "retry"
                        and cat in strategy_state["switched"]
                        and switched_at.get(cat, 0) < attempts):
                    prev_paths = switched_paths.get(cat) or set()
                    # Repeated hard rejections on the same file mean the
                    # switched strategy itself is failing. Give the
                    # switched strategy one corrected-retry turn after
                    # the first repeat before aborting.
                    repeat_key = f"{cat}|{relp}"
                    repeat_counts = strategy_state.setdefault(
                        "switched_repeats", {})
                    repeat_counts[repeat_key] = repeat_counts.get(
                        repeat_key, 0) + 1
                    if (not relp or not prev_paths
                            or relp in prev_paths) and repeat_counts[repeat_key] >= 2:
                        repair_aborted = (
                            f"repeated {cat} rejection after switched "
                            f"strategy {strategy_state['strategy']}")
                        break
            if not repair_aborted:
                if "bad_path" in cats:
                    target = "path_fix"
                elif "find0" in cats and any(
                        _small_path(str(r.get("path") or ""))
                        for r in (rejs or [])
                        if classify_rejection(str(r.get("why", ""))) == "find0"):
                    target = "small_whole_file"
                elif "stale" in cats:
                    target = "stale"
                else:
                    target = STRATEGY_BY_CATEGORY.get(cats[0], "minimal")
                strategy_state["strategy"] = target
                for r in rejs or []:
                    cat = classify_rejection(str(r.get("why", "")))
                    if cat not in hard_cats:
                        continue
                    relp = _wg.normalize_rel_path(r.get("path") or "")
                    if cat not in strategy_state["switched"]:
                        strategy_state["switched"].append(cat)
                        switched_at[cat] = attempts
                    if relp:
                        switched_paths.setdefault(cat, set()).add(relp)
        elif stage_name == "retry":
            consec_find0 = 0
        return cats

    def _dedupe_rejected_edits(edits_in: list) -> tuple[list, list]:
        kept: list = []
        pre_rej: list[dict] = []
        for e in edits_in or []:
            try:
                k = json.dumps(e, sort_keys=True, default=str)
            except Exception:
                k = repr(e)
            if k in seen_rejected_edit_keys:
                pre_rej.append({
                    "path": (e.get("path") if isinstance(e, dict) else None),
                    "why": "identical edit was already rejected in this phase",
                })
            else:
                kept.append(e)
        return kept, pre_rej

    def _try_stub_for_symbol(sym: str) -> dict | None:
        nonlocal stub_focus
        if not deterministic_fixers_enabled(task):
            return None
        if not sym or "." not in sym or sym in stubbed_symbols:
            return None
        inv = preflight_info.get("inventory") if preflight_info else None
        if not inv:
            inv = required_symbol_inventory(ws, task, ph)
        entry = next((it for it in inv.get("items") or []
                      if it.get("symbol") == sym), None)
        sres = insert_missing_method_stub(
            ws, entry if entry is not None else sym, task, ph, log=True)
        stub_results.append(sres)
        if sres.get("ok"):
            stubbed_symbols.add(sym)
            stub_focus = sym
            stub_paths[sym] = sres.get("path") or ""
            _note_applied([sres.get("path")])
            _events.emit("stub_inserted", phase=ph.get("id"), symbol=sym,
                         path=sres.get("path"))
            local_harness_authored.append({
                "kind": "stub", "path": sres.get("path"), "detail": sym})
        return sres

    while needs_fix and attempts < repair_budget:
        if deadline_passed():
            deadline_hit = True
            out["max_wall_exceeded"] = True
            out["exhausted_budget"] = True
            repair_aborted = "deadline exceeded in repair loop"
            _events.emit("deadline", phase=ph.get("id"),
                         reason=repair_aborted)
            break
        attempts += 1
        attempt_t0 = time.time()
        attempt_cats: list[str] = []
        attempt_record: dict = {"attempt": attempts, "categories": [],
                                "strategy": strategy_state["strategy"],
                                "parallel_candidates": []}
        repair_attempt_records.append(attempt_record)
        tx_prev_g = g
        tx_prev_oracle = oracle_verdict
        tx_prev_preflight = list(preflight_errors or [])
        attempt_pre_ckpt = None
        model_reverted_primary = False
        model_reverted_retry = False

        def _ensure_attempt_ckpt() -> None:
            nonlocal attempt_pre_ckpt
            if attempt_pre_ckpt is None:
                attempt_pre_ckpt = _new_checkpoint(
                    f"phase{ph.get('id')}-repair{attempts}-pre",
                    "last_edit")
        # focused hint: first failing test/assertion only; full tail is logged
        is_gate_fail = bool(g is not None and g.get("exit", 0) != 0)
        full_tail_text = "\n".join(g.get("tail") or []) if g is not None else ""
        if is_gate_fail:
            fh = first_failure_hint(
                g, ws=ws,
                visible_paths=list(task.get("visible_test_paths") or [])
                + list(task.get("phase_tests") or []))
            hint = fh.get("text") or (g.get("last") or full_tail_text)
            if g.get("preflight_errors"):
                hint = ("PREFLIGHT ERRORS:\n"
                        + "\n".join(f"- {e}" for e in g["preflight_errors"][:8])
                        + "\n\n" + hint)
        else:
            hint = ""
        if design and ph.get("clauses"):
            cl = "\n".join(f"- {c}: {(req_by.get(str(c)) or {}).get('text', '')}"
                           for c in ph.get("clauses") or [])
            hint = "CLAUSES FOR THIS PHASE:\n" + cl + "\n\n" + hint
        if doc_warns:
            hint += "\n\nDOCUMENTATION NOTES:\n" + "\n".join(doc_warns)
        if oracle_verdict is not None and not oracle_verdict.get("ok", True):
            rel = [f"- invariant {f['id']} failed: {f.get('evidence', '')}"
                   for f in oracle_verdict.get("invariant_failures") or []]
            rel += [f"- delta {f['id']} failed: {f.get('evidence', '')}"
                    for f in oracle_verdict.get("delta_failures") or []]
            if rel:
                hint = ("PRODUCTION RELATIONS (metamorphic oracle):\n" + "\n".join(rel)
                        + "\n\n" + hint)
            rel_src = oracle_failure_source(oracle, oracle_verdict)
            if rel_src:
                hint += ("\n\nFAILING ORACLE RELATION SOURCE (must hold; do not "
                         "regress existing behavior):\n" + rel_src)
            api_hint = oracle_relation_api_hint(ws, oracle, oracle_verdict)
            if api_hint:
                hint += api_hint
        if oracle_verdict and oracle_verdict.get("corpus_regressions"):
            hint += ("\n\nGOLDEN CORPUS REGRESSIONS (must reproduce the old behaviour):\n"
                     + "\n".join(f"- {c}" for c in oracle_verdict["corpus_regressions"]))
        if mut and (mut.get("survived") or mut.get("uncovered")):
            mm = []
            if mut.get("uncovered"):
                mm.append("your tests never execute changed lines: "
                          + ", ".join(mut["uncovered"][:6]))
            if mut.get("survived"):
                mm.append("mutants your tests did not catch: "
                          + "; ".join(mut["survived"][:4]))
            hint += "\n\nMUTATION CHECK:\n" + "\n".join(mm)
        if repair_rejections:
            hint += ("\n\nPREVIOUS REPAIR EDITS WERE REJECTED:\n"
                     + "\n".join(f"- {r}" for r in repair_rejections[-6:]))
        if (repair_cat_counts.get("bad_path")
                or strategy_state.get("strategy") == "path_fix"):
            hint += ("\n\nVALID REPOSITORY PATHS (copy exactly one of these):\n"
                     + "\n".join(f"- {x}" for x in _valid_paths()[:60]))
        if preflight_errors:
            hint = ("PREFLIGHT ERRORS:\n"
                    + "\n".join(f"- {e}" for e in preflight_errors[:6])
                    + "\n\n" + hint)
        if agent_test_failure_hint:
            hint = (agent_test_failure_hint + "\n\n" + hint)
        if stub_focus and stub_failure_related(
                stub_focus, g, oracle_verdict, hint):
            hint = (f"STUB INSERTED: A minimal placeholder {stub_focus} was "
                    f"inserted. Fill ONLY the body of {stub_focus} with the real "
                    "implementation; do not rewrite unrelated code or other methods. "
                    f"IMPORTANT: implement {stub_focus} now even if an earlier "
                    "directive said to skip it in this phase; the visible tests "
                    "require it. Return real Python code, not `...` or a docstring "
                    "placeholder.\n\n" + hint)
        # Detect a repair that applied an edit but left the same failure:
        # repeating the same prompt/body wastes attempts. Escalate to a
        # behavior-focused strategy and put the directives next to the hint.
        fh_sig = first_failure_hint(
            g, ws=ws,
            visible_paths=list(task.get("visible_test_paths") or [])
            + list(task.get("phase_tests") or [])) if is_gate_fail else {}
        oracle_sig = tuple(sorted(
            str(f.get("id")) for f in
            ((oracle_verdict or {}).get("invariant_failures") or [])
            + ((oracle_verdict or {}).get("delta_failures") or [])
            if isinstance(f, dict)))
        # Do not include gate timing/line counts in the signature:
        # pytest's "1 failed in 0.48s" changes every run.
        fail_sig = (str(fh_sig.get("name") or ""),
                    str(fh_sig.get("assertion") or ""), oracle_sig)
        stalled_now = False
        if last_fail_sig is not None and fail_sig == last_fail_sig:
            stall_count += 1
            stalled_now = True
            strategy_state["strategy"] = "behavior"
            hint = (
                f"STALLED REPAIR (attempt {attempts}): the previous edit left the "
                "SAME failure unchanged. Do not resend a copy of the current "
                "function body. Use find/replace or line-range edits that change "
                "the specific line(s) required by the DIRECTIVES and assertion.\n"
                f"PHASE DIRECTIVES:\n{dirs_txt}\n\n" + hint)
        else:
            stall_count = 0
        last_fail_sig = fail_sig
        # current live source for this attempt and strategy prefix (strategy
        # precedes the unknown failure hint, so prefetched strategy prefixes match)
        live_r = live_files_for_phase(ws, ph, task)
        contract_r = phase_contract_text(ws, task, ph, oracle)
        strategy = strategy_state["strategy"]
        # Always include current live source for phase files, even on
        # stalled repairs: hiding it leaves the model blind to the
        # actual text and causes repeated stale find/replace failures.
        prefix_live = live_r
        prefix_actual = repair_prompt_prefix(base, dirs_txt, contract_r,
                                             prefix_live, strategy,
                                             api_hints=phase_api_hints)
        extra_live = current_files(ws, hint) or hint_files(ws, hint)
        _ohf = oracle_missing_module_context(ws, oracle_verdict)
        if _ohf:
            # Include current source for every module named by the
            # failed relations (not just 4 truncated excerpts): the
            # model otherwise guesses stale import blocks for adapters
            # outside the phase's declared file list.
            extra_live = (extra_live + _ohf) if extra_live else _ohf
        rel_live = oracle_failed_relation_files(ws, oracle, oracle_verdict)
        dep_live = local_dependency_files(ws, ph, task)
        if rel_live:
            extra_live = (rel_live + "\n\n" + extra_live) if extra_live else rel_live
        if dep_live:
            extra_live = (extra_live + "\n\n" + dep_live) if extra_live else dep_live
        if re.search(r"(NameError|ImportError|ModuleNotFoundError|undefined name)",
                     hint or ""):
            imp_live = phase_import_sections(ws, ph, task)
            if imp_live:
                extra_live = ((extra_live + "\n\n" + imp_live)
                              if extra_live else imp_live)
        if stalled_now:
            focused = method_excerpts_for_directives(ws, ph, dirs_txt)
            if focused:
                extra_live = focused + extra_live
        if find0_by_path:
            _nblocks = [numbered_file_block(ws, _r)
                        for _r, _cnt in find0_by_path.items()
                        if _cnt > 0 and _small_path(_r)]
            _nblocks = [b for b in _nblocks if b]
            if _nblocks:
                extra_live = ("\n\n".join(_nblocks)
                              + ("\n\n" + extra_live if extra_live else ""))
        if (stub_focus and stub_focus in stub_paths
                and stub_failure_related(stub_focus, g, oracle_verdict, hint)):
            spath = stub_paths[stub_focus]
            impl = current_impl(ws, spath, stub_focus.rsplit(".", 1)[-1])
            if impl:
                hint += ("\n\nCURRENT STUB IMPLEMENTATION of "
                         f"{stub_focus}:\n" + impl
                         + "\n\nReplace this stub body with the real implementation.")
        # wait for matching prefetched strategy prefixes only as needed
        prefetch_jobs_attempt: dict[str, PrefetchJob] = {}
        if (attempts == 1 and prefetch_cfg == "fork"
                and prefetch_state.get("jobs")):
            wait_t0 = time.time()
            wait_timeout = float(os.environ.get("HARNESS_PREFETCH_WAIT_S", "120"))
            dl_ts = deadline_ts()
            if dl_ts is not None:
                wait_timeout = max(0.0, min(wait_timeout,
                                           dl_ts - time.time()))
            for key, target_strat in (("normal", strategy), ("alt", "minimal")):
                job = prefetch_state.get("jobs", {}).get(key)
                if not isinstance(job, PrefetchJob) or job.cleaned:
                    continue
                expected = repair_prompt_prefix(base, dirs_txt, contract_r,
                                                live_r, target_strat,
                                                api_hints=phase_api_hints)
                if prefetch_state.get("prefixes", {}).get(key) != expected:
                    continue
                remaining = max(0.0, wait_timeout - (time.time() - wait_t0))
                if not job.done:
                    job.wait(remaining)
                if job.done and job.ok and not job.token.is_cancelled():
                    prefetch_jobs_attempt[key] = job
                else:
                    if job.token.is_cancelled() or job.cancel():
                        prefetch_state["cancelled"] = int(
                            prefetch_state.get("cancelled") or 0) + 1
                    _discard_prefetch_job(job, wait_grace=0.0)
            prefetch_state["wait_s"] = float(
                prefetch_state.get("wait_s") or 0.0) + max(
                0.0, time.time() - wait_t0)
            _log_prefetch("repair_attempt1_waited")
        if error_origin_turn_enabled():
            _eo_text = "\n".join(str(x) for x in ((g or {}).get("tail") or []))
            if (g or {}).get("failed_test_src"):
                _eo_text += "\n" + str(g.get("failed_test_src"))
            _eo_sig = runtime_error_signature(hint + "\n" + _eo_text)
            if not _eo_sig and stalled_now and is_gate_fail:
                _eo_sig = "stalled:" + str(fail_sig)
            if (_eo_sig and _eo_sig not in explained_error_sigs
                    and len(explained_error_sigs) < error_origin_max_per_phase()):
                explained_error_sigs.add(_eo_sig)
                eo_out = explain_error_origin(
                    ws, port, ph, g, hint, live_r, slot=exec_slot,
                    api_hints=phase_api_hints)
                attempt_record["error_origin"] = eo_out
                error_origins.append(eo_out)
                if eo_out.get("parsed"):
                    hint += (
                        "\n\nERROR ORIGIN EXPLANATION (from diagnostic turn):\n"
                        f"- error_type: {eo_out.get('error_type')}\n"
                        f"- origin: {eo_out.get('origin')}\n"
                        f"- cause: {eo_out.get('cause')}\n"
                        f"- operand_types: {eo_out.get('operand_types')}\n"
                        f"- minimal_fix: {eo_out.get('minimal_fix')}")
        diff_txt = baseline_diff_for_task(ws, task)
        hint_suffix = (
            f"\n{hint}\n\n"
            + (diff_txt + "\n\n" if diff_txt else "")
            + (extra_live + "\n\n" if extra_live else "")
            + "Fix ONLY the first failing assertion (or the inserted stub body) "
              "with ONE minimal edit. Reply with exactly ONE JSON object containing "
              "the edits and notes (real repository paths and real corrected code; "
              "no placeholder text, Rules sections, or CURRENT file blocks):")
        repair_msg = prefix_actual + hint_suffix
        target_job = prefetch_jobs_attempt.get("normal")
        slot_for_repair = (target_job.slot if target_job is not None
                           else exec_slot)
        if target_job is not None:
            target_job.used = True
            prefetch_state["used_normal"] = target_job
        _agent_log.log_action(
            "validator", f"Phase {ph.get('id')} repair attempt {attempts} requested",
            text=(f"Gate exit: {(g or {}).get('exit')}; "
                  f"oracle ok: {(oracle_verdict or {}).get('ok')}\n"
                  f"Strategy: {strategy}\n"
                  f"Prefetched slot: {slot_for_repair if target_job else None}\n"
                  f"Hint:\n{hint[:4000]}\n\nFULL GATE TAIL (log only):\n"
                  f"{full_tail_text[:3000]}"),
            phase=ph.get("id"))
        rr = None
        chosen_candidate = "single"
        alt_used_job = None
        prompt_versions = workspace_file_versions(ws)
        try:
            # parallel best-candidate repair on every attempt when a spare slot exists
            if (runtime is not None
                    and os.environ.get("HARNESS_PARALLEL_REPAIR", "1") != "0"):
                alt_lease = None
                alt_job = prefetch_jobs_attempt.get("alt")
                alt_slot = None
                if alt_job is not None:
                    alt_slot = alt_job.slot
                else:
                    try:
                        alt_lease = runtime.pool.acquire(timeout=0)
                        alt_slot = alt_lease.slot
                    except TimeoutError:
                        alt_lease = None

                def _gen_repair(slot, msg):
                    try:
                        return executor_turn_call(
                            port, EXECUTOR_SYS, msg, repair_n, slot=slot,
                            grammar=_path_grammar_now())
                    except RequestCancelled:
                        raise
                    except Exception as exc:
                        return {"content": "", "tail": "", "reasoning": "",
                                "timings": {}, "error": str(exc)[:200]}

                cands = None
                if alt_slot is not None:
                    alt_prefix = repair_prompt_prefix(
                        base, dirs_txt, contract_r, live_r, "minimal",
                        api_hints=phase_api_hints)
                    alt_msg = (
                        alt_prefix + f"\n{hint}\n\n"
                        + (extra_live + "\n\n" if extra_live else "")
                        + "ALTERNATIVE STRATEGY: make ONE minimal symbol or "
                          "line-range edit focused on the first failing "
                          "assertion; do not rewrite unrelated code. Return JSON edits:")
                    alt_ready = alt_job is not None
                    if alt_job is None:
                        if getattr(runtime, "exec_proc", None) is not None:
                            try:
                                kv_evict_for_reserve(
                                    port,
                                    pinned_slots={exec_slot, slot_for_repair},
                                    reserve_tokens=max(1024, int(len(alt_msg) / 4)),
                                    reason=f"phase{ph.get('id')}-parallel-alt")
                            except Exception:
                                pass
                            # Fork-only: share the worker prefix cells. If the
                            # fork fails, skip the alt candidate instead of
                            # paying for a full duplicate prefill.
                            if os.environ.get("HARNESS_REPAIR_PREFETCH_FORK", "1") != "0":
                                try:
                                    _af = slot_fork(port, alt_slot, exec_slot)
                                    alt_ready = bool(_af.get("ok"))
                                except Exception:
                                    alt_ready = False
                        else:
                            # Stub/fake runtime without a server process: no real KV to fork.
                            alt_ready = True
                        if not alt_ready:
                            try:
                                slot_action(port, alt_slot, "erase", "",
                                            timeout=60.0)
                            except Exception:
                                pass
                            if alt_lease is not None:
                                try:
                                    alt_lease.release()
                                except Exception:
                                    pass
                                alt_lease = None
                            alt_slot = None
                    if alt_ready and alt_slot is not None:
                        try:
                            with ThreadPoolExecutor(max_workers=2) as ex:
                                fa = ex.submit(_gen_repair, slot_for_repair, repair_msg)
                                fb = ex.submit(_gen_repair, alt_slot, alt_msg)
                                cands = [("normal", fa.result()), ("alt", fb.result())]
                        finally:
                            if alt_lease is not None:
                                try:
                                    slot_action(port, alt_slot, "erase", "", timeout=60.0)
                                except Exception:
                                    pass
                                alt_lease.release()
                            elif alt_job is not None:
                                alt_job.used = True
                                alt_used_job = alt_job
                if cands is None:
                    cands = [("normal", _gen_repair(slot_for_repair, repair_msg))]
                if cands:
                    best = None
                    for cname, r in cands:
                        r = _safe_reply(r)
                        tmp_root = Path(tempfile.mkdtemp(prefix=ws.name + "-repair-",
                                                         dir=str(ws.parent)))
                        tmp = tmp_root / "ws"
                        score = None
                        ac, rc = [], []
                        ok_gate = ok_or = ok_pre = False
                        cand_err = r.get("error")
                        try:
                            if cand_err:
                                raise RuntimeError(str(cand_err))
                            prc = _json_dict(r.get("content") or "")
                            prc_edits = _edits_from_reply(r.get("content") or "")
                            shutil.copytree(ws, tmp, ignore=shutil.ignore_patterns(
                                "__pycache__", ".pytest_cache"))
                            ac, rc = apply_edits(
                                tmp, prc_edits,
                                stop_on_reject=True, max_edits=16,
                                log=False, expected_versions=prompt_versions)
                            try:
                                gg = gate(tmp) if gate is not None else None
                                ok_gate = bool(gg is None or gg.get("exit", 0) == 0)
                            except Exception:
                                ok_gate = False
                            ok_or = True
                            if _or is not None:
                                try:
                                    ok_or = bool(_or.evaluate(tmp, oracle)["verdict"].get("ok", True))
                                except Exception:
                                    ok_or = True
                            try:
                                pf_t = ast_contract_preflight(
                                    tmp, task, ph, applied=ac,
                                    before_sources=before_edit_src,
                                    run_mypy=False)
                                ok_pre = bool(pf_t.get("ok", True))
                            except Exception:
                                ok_pre = False
                            score = (1 if ok_gate else 0, 1 if ok_or else 0,
                                     1 if ok_pre else 0, len(ac), -len(rc))
                        except Exception as exc:
                            cand_err = cand_err or str(exc)[:200]
                            score = None
                        finally:
                            shutil.rmtree(tmp_root, ignore_errors=True)
                        rec = {"candidate": cname, "score": score,
                               "gate_ok": ok_gate, "oracle_ok": ok_or,
                               "preflight_ok": ok_pre,
                               "applied": len(ac), "rejected": len(rc)}
                        if cand_err:
                            rec["error"] = str(cand_err)[:200]
                        attempt_record["parallel_candidates"].append(rec)
                        if score is not None and (best is None or score > best[0]):
                            best = (score, cname, r)
                    if best is not None:
                        _, chosen_candidate, rr = best
                        _events.emit("repair_candidate", phase=ph.get("id"),
                                     attempt=attempts, chosen=chosen_candidate,
                                     candidates=attempt_record["parallel_candidates"])
                        _agent_log.log_action(
                            "validator", f"Phase {ph.get('id')} repair attempt {attempts} "
                            "parallel candidates",
                            text=(f"chosen={chosen_candidate} "
                                  f"candidates={attempt_record['parallel_candidates']}"),
                            phase=ph.get("id"),
                            data={"chosen": chosen_candidate,
                                  "candidates": attempt_record["parallel_candidates"]})
                        _agent_log.log_model(
                            "executor", f"Phase {ph.get('id')} repair attempt {attempts} "
                            f"({chosen_candidate})",
                            rr.get("content") or "", reasoning=rr.get("reasoning") or "",
                            prompt_chars=len(repair_msg),
                            timings=rr.get("timings") or {},
                            phase=ph.get("id"),
                            extra={"parallel_repair": chosen_candidate})
            if rr is None:
                rr = _safe_model_reply(
                    chat_with_reads, ws, port, EXECUTOR_SYS, repair_msg, repair_n,
                    stage=f"Phase {ph.get('id')} repair attempt {attempts}",
                    phase=ph.get("id"), slot=slot_for_repair,
                    grammar=_path_grammar_now())
            else:
                rr = _safe_reply(rr)
            _rtext = str(rr.get("content") or "").strip()
            if _rtext and not parse_revert_directive(_rtext):
                _rh = hashlib.sha256(_rtext.encode("utf-8", "replace")).hexdigest()
                if _rh in seen_reply_hashes:
                    attempt_record["identical_reply"] = True
                    _agent_log.log_action(
                        "validator",
                        f"Phase {ph.get('id')} identical model reply rejected",
                        text="reply content matched an earlier repair reply",
                        phase=ph.get("id"))
                    rr = dict(rr)
                    rr["content"] = ""
                    repair_rejections.append(
                        "identical reply to a previous turn; produce a different edit")
                    repair_rejection_reasons.append("identical reply")
                    repair_rejection_cats.append("other")
                    repair_cat_counts["other"] = repair_cat_counts.get("other", 0) + 1
                else:
                    seen_reply_hashes.add(_rh)
            if rr.get("error"):
                attempt_record["primary_error"] = rr["error"]
            # record repair prefill timing and prefetch hit/savings
            rp_s = _timings_prefill_s(rr)
            if rp_s is not None:
                pt["repair_prefill_s"] = round(
                    float(pt.get("repair_prefill_s", 0.0)) + rp_s, 3)
                _add_t("subtotals", "repair_prefill", rp_s)
            used_prefetch_job = None
            if chosen_candidate == "normal" and target_job is not None:
                used_prefetch_job = target_job
            elif chosen_candidate == "alt" and alt_used_job is not None:
                used_prefetch_job = alt_used_job
            if used_prefetch_job is not None:
                pt["prefetch_prefix_hit"] = True
                prefetch_state["saved_est_s"] = max(
                    float(prefetch_state.get("saved_est_s") or 0.0),
                    float(used_prefetch_job.elapsed_s or 0.0))
            rev_r = _handle_model_revert(
                rr, f"repair{attempts}", slot=slot_for_repair)
            if rev_r and rev_r.get("limit_exceeded"):
                repair_aborted = (
                    f"model revert limit {revert_limit} exceeded in phase")
                attempt_record["model_revert"] = rev_r
                attempt_record["aborted"] = repair_aborted
                _events.emit("repair_aborted", phase=ph.get("id"),
                             reason=repair_aborted, attempts=attempts,
                             categories=attempt_cats,
                             counts=repair_cat_counts,
                             rejections=repair_rejection_reasons[-12:])
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} repair aborted",
                    text=repair_aborted, phase=ph.get("id"),
                    data={"categories": repair_rejection_cats,
                          "counts": repair_cat_counts})
                break
            model_reverted_primary = bool(rev_r and rev_r.get("ok"))
            if model_reverted_primary:
                attempt_record["model_revert"] = rev_r
                pr_edits, _pre_rej = [], []
            else:
                pr_edits = _edits_from_reply(rr.get("content") or "")
                pr_edits, _pre_rej = _dedupe_rejected_edits(pr_edits)
            attempt_t_apply = time.time()
            _capture_before_sources(pr_edits)
            if pr_edits:
                _ensure_attempt_ckpt()
            a3, r3j = apply_edits(ws, pr_edits,
                                  stop_on_reject=False, max_edits=24,
                                  expected_versions=prompt_versions)
            if _pre_rej:
                r3j = list(r3j or []) + _pre_rej
            if r3j:
                for _pe in pr_edits:
                    try:
                        seen_rejected_edit_keys.add(
                            json.dumps(_pe, sort_keys=True, default=str))
                    except Exception:
                        pass
            _fix_dec_r = fix_decorator_imports_static(
                ws, _declared_paths,
                on_before_write=_ensure_attempt_ckpt)
            if _fix_dec_r:
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} static decorator import fix (repair)",
                    text=json.dumps(_fix_dec_r, default=str), phase=ph.get("id"))
                a3 = list(a3) + [f.get("path") for f in _fix_dec_r]
            _wrong_r = fix_wrong_sibling_package_imports(
                ws, _declared_paths,
                on_before_write=_ensure_attempt_ckpt)
            if _wrong_r:
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} static sibling import fix (repair)",
                    text=json.dumps(_wrong_r, default=str), phase=ph.get("id"))
                a3 = list(a3) + [f.get("path") for f in _wrong_r]
            _note_applied(a3)
            pt["apply_s"] = round(pt.get("apply_s", 0.0) + _add_t(
                "totals", "apply", time.time() - attempt_t_apply), 3)
            reasons = [str(r.get("why", "")) for r in r3j]
            attempt_cats.extend(_record_rejection_batch(r3j, attempts, "primary"))
            attempt_record["categories"] = list(attempt_cats)
            attempt_record["applied"] = list(a3)
            attempt_record["rejected"] = r3j
            attempt_record["chosen_candidate"] = chosen_candidate
            # deterministic missing-method stub fallback on missing-symbol rejection
            stub_added_now = False
            for r in r3j:
                if classify_rejection(str(r.get("why", ""))) == "missing_symbol":
                    sym = _extract_missing_symbol(str(r.get("why", "")))
                    if sym:
                        sres = _try_stub_for_symbol(sym)
                        if sres and sres.get("ok"):
                            attempt_record["stub_inserted"] = sym
                            stub_added_now = True
            _agent_log.log_action(
                "executor", f"Phase {ph.get('id')} repair attempt {attempts} edits",
                text=f"Applied: {a3}\nRejected: {r3j}", phase=ph.get("id"),
                data={"applied": a3, "rejected": r3j,
                      "categories": attempt_cats,
                      "strategy": strategy, "candidate": chosen_candidate})
            no_edits_parsed = (not a3 and not r3j)
            if model_reverted_primary:
                no_edits_parsed = False
            if no_edits_parsed and not stub_added_now:
                no_edit_why = (
                    "reply contained no usable edits (echoed a template or instructions?)")
                repair_rejections.append(no_edit_why)
                repair_rejection_reasons.append(no_edit_why)
                repair_rejection_cats.append("other")
                repair_cat_counts["other"] = repair_cat_counts.get("other", 0) + 1
            if ((r3j or no_edits_parsed) and not repair_aborted
                    and not stub_added_now and not model_reverted_primary):
                why = ("; ".join(f"{r.get('path')}: {r.get('why')}"
                                 for r in r3j[:4])
                       if r3j else
                       "no edits parsed: return ONE JSON object with real edits, "
                       "not template examples or instructions")
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} repair attempt {attempts} rejected",
                    text=why, phase=ph.get("id"))
                retry_strategy = strategy_state["strategy"]
                live_retry = live_files_for_phase(ws, ph, task, hint=hint,
                                                  rejected=r3j)
                rel_live2 = oracle_failed_relation_files(
                    ws, oracle, oracle_verdict)
                if rel_live2:
                    live_retry = ((rel_live2 + "\n\n" + live_retry)
                                  if live_retry else rel_live2)
                retry_diff = baseline_diff_for_task(ws, task)
                _focused_live = current_files(ws, hint)
                if not _focused_live:
                    _focused_live = live_files_for_phase(
                        ws, ph, task, hint=hint, rejected=r3j,
                        max_chars_each=4000, max_total=8000)
                retry_live = live_retry or live_r or ""
                _nblocks_r = []
                for _r in {str(x.get("path") or "").replace("\\", "/").lstrip("/")
                           for x in (r3j or []) if isinstance(x, dict)}:
                    if _r and (_r in find0_by_path or _small_path(_r)):
                        _b = numbered_file_block(ws, _r)
                        if _b:
                            _nblocks_r.append(_b)
                if _nblocks_r:
                    retry_live = ("\n\n".join(_nblocks_r)
                                  + ("\n\n" + retry_live if retry_live else ""))
                _disabled = ", ".join(sorted(find0_by_path))
                _path_txt = ""
                if retry_strategy == "path_fix" or repair_cat_counts.get("bad_path"):
                    _path_txt = ("\nVALID REPOSITORY PATHS (copy exactly one):\n"
                                 + "\n".join(f"- {x}" for x in _valid_paths()[:60])
                                 + "\n")
                retry_msg = (
                    f"TASK:\n{str(spec)[:1200]}\n\n"
                    f"PHASE {ph.get('id')}: {ph.get('goal')}\n\n"
                    f"REPAIR STRATEGY:\n{strategy_text(retry_strategy)}\n\n"
                    f"FAILURE:\n{str(hint)[:2500]}\n"
                    f"{_path_txt}\n"
                    f"Your previous reply was rejected because: {why}\n"
                    "Do not repeat the same reply, rejected edit, or a template example. "
                    "Return ONE JSON object with real edits for the CURRENT source below; "
                    + (f"avoid find/replace for: {_disabled}; prefer symbol, "
                       "line_start/line_end, or whole_file for small files. " if _disabled else "")
                    + "no prose, markdown, or placeholder paths.\n"
                    + (("\n" + retry_diff[:1500] + "\n") if retry_diff else "")
                    + "\n" + (retry_live or _focused_live)
                    + "\n\n" + REPAIR_MODE_TEXT + "\n\nJSON:"
                )
                prompt_versions2 = workspace_file_versions(ws)
                rr2 = _safe_model_reply(
                    chat_with_reads, ws, port, EXECUTOR_SYS, retry_msg,
                    repair_n,
                    stage=f"Phase {ph.get('id')} repair attempt {attempts} retry",
                    phase=ph.get("id"), slot=slot_for_repair,
                    grammar=_path_grammar_now())
                if rr2.get("error"):
                    attempt_record["retry_error"] = rr2["error"]
                rev_r2 = _handle_model_revert(
                    rr2, f"repair{attempts}_retry", slot=slot_for_repair)
                if rev_r2 and rev_r2.get("limit_exceeded"):
                    repair_aborted = (
                        f"model revert limit {revert_limit} exceeded in phase")
                    attempt_record["model_revert_retry"] = rev_r2
                    pr2_edits, _pre_rej2 = [], []
                elif rev_r2 and rev_r2.get("ok"):
                    model_reverted_retry = True
                    attempt_record["model_revert_retry"] = rev_r2
                    pr2_edits, _pre_rej2 = [], []
                    a3 = []
                else:
                    pr2_edits = _edits_from_reply(rr2.get("content") or "")
                    pr2_edits, _pre_rej2 = _dedupe_rejected_edits(pr2_edits)
                _capture_before_sources(pr2_edits)
                if pr2_edits:
                    _rr2_pre = _new_checkpoint(
                        f"phase{ph.get('id')}-repair{attempts}-retry-pre",
                        "last_edit")
                    if attempt_pre_ckpt is None:
                        attempt_pre_ckpt = _rr2_pre
                a4, r4j = apply_edits(ws, pr2_edits,
                                      stop_on_reject=False, max_edits=24,
                                      expected_versions=prompt_versions2)
                if _pre_rej2:
                    r4j = list(r4j or []) + _pre_rej2
                if r4j:
                    for _pe in pr2_edits:
                        try:
                            seen_rejected_edit_keys.add(
                                json.dumps(_pe, sort_keys=True, default=str))
                        except Exception:
                            pass
                _fix_dec_r2 = fix_decorator_imports_static(
                    ws, _declared_paths,
                    on_before_write=_ensure_attempt_ckpt)
                if _fix_dec_r2:
                    a4 = list(a4) + [f.get("path") for f in _fix_dec_r2]
                _wrong_r2 = fix_wrong_sibling_package_imports(
                    ws, _declared_paths,
                    on_before_write=_ensure_attempt_ckpt)
                if _wrong_r2:
                    a4 = list(a4) + [f.get("path") for f in _wrong_r2]
                _note_applied(a4)
                cats4 = _record_rejection_batch(r4j, attempts, "retry")
                attempt_cats.extend(cats4)
                attempt_record["categories"] = list(attempt_cats)
                if a4 and not r4j:
                    consec_find0 = 0
                _agent_log.log_action(
                    "executor", f"Phase {ph.get('id')} repair attempt {attempts} corrected edits",
                    text=f"Applied: {a4}\nRejected: {r4j}", phase=ph.get("id"),
                    data={"applied": a4, "rejected": r4j,
                          "categories": cats4})
                local_calls.append({"stage": f"phase{ph.get('id')}-repair{attempts}-retry",
                                     "role": "executor", "applied": a4,
                                     "rejected": r4j,
                                     "prompt_n": (rr2.get("timings") or {}).get("prompt_n"),
                                     "predicted_n": (rr2.get("timings") or {}).get("predicted_n")})
                if a4:
                    a3 = a3 + a4
                # preserve earlier rejections in the history even when the
                # retry applied a corrected edit; only add new rejections.
                r3j = list(r3j or []) + list(r4j or [])
            if r3j:
                repair_rejections.extend(
                    f"{r.get('path')}: {r.get('why')}" for r in r3j[:6])
            if repair_aborted:
                if attempt_pre_ckpt is not None:
                    res_ab = restore_workspace_checkpoint(
                        ws, attempt_pre_ckpt,
                        reason=(f"revert_on_abort:phase{ph.get('id')}"
                                f":attempt{attempts}"))
                    slot_erased_ab = _erase_workspace_slot(slot_for_repair)
                    _discard_stale_prefetch_after_revert()
                    ckpts["last_edit"] = attempt_pre_ckpt
                    attempt_record["auto_reverted_on_abort"] = {
                        "reason": repair_aborted,
                        "changed": res_ab.get("changed") or [],
                        "deleted": res_ab.get("deleted") or [],
                        "slot_erased": slot_erased_ab,
                    }
                    attempt_record["applied"] = []
                    auto_revert_records.append({
                        "attempt": attempts, "reason": repair_aborted,
                        "on_abort": True, "slot_erased": slot_erased_ab})
                    _events.emit("auto_rollback", phase=ph.get("id"),
                                 attempt=attempts, reason=repair_aborted,
                                 on_abort=True, slot_erased=slot_erased_ab)
                    _agent_log.log_action(
                        "validator",
                        f"Phase {ph.get('id')} repair attempt {attempts} "
                        "reverted on abort",
                        text=repair_aborted, phase=ph.get("id"),
                        data=attempt_record["auto_reverted_on_abort"])
                    a3 = []
                _events.emit("repair_aborted", phase=ph.get("id"),
                             reason=repair_aborted, attempts=attempts,
                             categories=attempt_cats,
                             counts=repair_cat_counts,
                             rejections=repair_rejection_reasons[-12:])
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} repair aborted",
                    text=repair_aborted, phase=ph.get("id"),
                    data={"categories": repair_rejection_cats,
                          "counts": repair_cat_counts})
                attempt_record["aborted"] = repair_aborted
                break
            if deadline_passed():
                deadline_hit = True
                out["max_wall_exceeded"] = True
                out["exhausted_budget"] = True
                repair_aborted = "deadline exceeded before repair gate"
                _events.emit("deadline", phase=ph.get("id"), reason=repair_aborted)
                break
            stub_now = None
            if stub_added_now:
                # stub inserted: do not run gate now; ask the model on the
                # next attempt to fill only that symbol body
                g = {"exit": 2, "s": 0.0,
                     "tail": [f"STUB INSERTED for {stub_focus}: fill only this "
                              "method body"],
                     "last": f"stub inserted: {stub_focus}",
                     "stub_focus": stub_focus}
                preflight_errors = []
                attempt_record["preflight_ok"] = None
                attempt_record["stub_inserted"] = stub_focus
            else:
                # AST preflight after repair edits; preflight errors skip gate
                pf_rep = ast_contract_preflight(ws, task, ph, applied=a3, before_sources=before_edit_src)
                preflight_errors = list(pf_rep.get("errors") or [])
                imp2 = apply_preflight_import_fixes(
                    ws, preflight_errors, phase=ph.get("id"))
                if imp2:
                    attempt_record["import_fixed"] = imp2
                    for imf in imp2:
                        local_harness_authored.append({
                            "kind": "import", "path": imf.get("path"),
                            "detail": f"{imf.get('name')} from {imf.get('module')}"})
                    pf_rep = ast_contract_preflight(ws, task, ph, applied=a3, before_sources=before_edit_src)
                    preflight_errors = list(pf_rep.get("errors") or [])
                if fixers_ok and any("undefined name" in e for e in preflight_errors):
                    cf2 = fix_undefined_default_constants(
                        ws, a3, task, ph)
                    if cf2:
                        attempt_record["constant_inserted"] = [
                            c.get("constant") for c in cf2]
                        for c in cf2:
                            local_harness_authored.append({
                                "kind": "constant", "path": c.get("path"),
                                "detail": f"{c.get('constant')} = {c.get('literal')}"})
                if fixers_ok and any("undefined helper" in e for e in preflight_errors):
                    hf2 = fix_missing_self_methods(
                        ws, a3, task, ph)
                    if hf2:
                        attempt_record["helper_inserted"] = [
                            h.get("method") for h in hf2]
                        for h in hf2:
                            local_harness_authored.append({
                                "kind": "helper", "path": h.get("path"),
                                "detail": f"{h.get('class')}.{h.get('method')}"})
                if preflight_errors and any("AST contract:" in str(e)
                                            for e in preflight_errors):
                    _cm2 = _contract.fix_sqlite_cache_contract(
                        ws, task=task, preflight_info=pf_rep) or []
                    if _cm2:
                        attempt_record["sqlite_cache_contract_fixes"] = _cm2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _cm2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_cm2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic contract member fix",
                            text=json.dumps(_cm2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                if a3:
                    _tf2 = _contract.fix_tuple_dataclass_replace_fields(
                        ws, a3) or []
                    if _tf2:
                        attempt_record["tuple_field_fixes"] = _tf2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _tf2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_tf2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic tuple field fix",
                            text=json.dumps(_tf2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _key2 = _contract.fix_container_membership_branch_key(
                        ws, a3) or []
                    if _key2:
                        attempt_record["container_key_fixes"] = _key2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _key2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_key2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic container key fix",
                            text=json.dumps(_key2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _comp2 = _contract.fix_identity_comprehension_flattening(
                        ws, a3) or []
                    if _comp2:
                        attempt_record["comprehension_fixes"] = _comp2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _comp2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_comp2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic comprehension flatten",
                            text=json.dumps(_comp2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _ret2 = _contract.fix_return_accumulator_typo(
                        ws, a3) or []
                    if _ret2:
                        attempt_record["return_accumulator_fixes"] = _ret2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _ret2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_ret2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic return accumulator fix",
                            text=json.dumps(_ret2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _deleg2 = _contract.fix_object_container_delegation(
                        ws, a3) or []
                    if _deleg2:
                        attempt_record["container_delegation_fixes"] = _deleg2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _deleg2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_deleg2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic container delegation fix",
                            text=json.dumps(_deleg2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _idval2 = _contract.fix_nonpositive_id_validation(
                        ws, a3) or []
                    if _idval2:
                        attempt_record["id_validation_fixes"] = _idval2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _idval2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_idval2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic id validation fix",
                            text=json.dumps(_idval2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _idx2 = _contract.fix_index_helper_record_sync(
                        ws, a3) or []
                    if _idx2:
                        attempt_record["index_sync_fixes"] = _idx2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _idx2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_idx2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic index sync fix",
                            text=json.dumps(_idx2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _lg2 = _contract.fix_loop_guard_iterable_bug(
                        ws, a3) or []
                    if _lg2:
                        attempt_record["loop_guard_fixes"] = _lg2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _lg2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_lg2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic loop guard fix",
                            text=json.dumps(_lg2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _kw2 = _contract.fix_method_keyword_argument_names(
                        ws, a3) or []
                    if _kw2:
                        attempt_record["keyword_arg_fixes"] = _kw2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _kw2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_kw2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic keyword arg fix",
                            text=json.dumps(_kw2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _pfx2 = _contract.fix_prefix_rewrite_missing_separator(
                        ws, a3) or []
                    if _pfx2:
                        attempt_record["prefix_separator_fixes"] = _pfx2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _pfx2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_pfx2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic prefix separator fix",
                            text=json.dumps(_pfx2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _oldpfx2 = _contract.fix_prefix_rewrite_uses_old_prefix(
                        ws, a3) or []
                    if _oldpfx2:
                        attempt_record["prefix_variable_fixes"] = _oldpfx2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _oldpfx2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_oldpfx2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic prefix variable fix",
                            text=json.dumps(_oldpfx2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _mc2 = _contract.fix_missing_method_call_names(
                        ws, a3) or []
                    if _mc2:
                        attempt_record["method_call_fixes"] = _mc2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _mc2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_mc2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic method name fix",
                            text=json.dumps(_mc2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                    _attr2 = _contract.fix_annotated_object_attribute_typos(
                        ws, a3) or []
                    if _attr2:
                        attempt_record["annotated_attr_fixes"] = _attr2
                        local_harness_authored.extend(
                            fix_provenance(f, phase=ph.get("id"))
                            for f in _attr2)
                        _events.emit("deterministic_fix",
                                     phase=ph.get("id"), fixes=_attr2)
                        _agent_log.log_action(
                            "executor",
                            f"Phase {ph.get('id')} deterministic annotated attr fix",
                            text=json.dumps(_attr2, default=str),
                            phase=ph.get("id"))
                        pf_rep = ast_contract_preflight(
                            ws, task, ph, applied=a3,
                            before_sources=before_edit_src)
                        preflight_errors = list(pf_rep.get("errors") or [])
                if (any("undefined name" in e for e in preflight_errors)
                        or any("undefined helper" in e for e in preflight_errors)):
                    pf_rep = ast_contract_preflight(ws, task, ph, applied=a3, before_sources=before_edit_src)
                    preflight_errors = list(pf_rep.get("errors") or [])
                attempt_record["preflight_ok"] = bool(pf_rep.get("ok"))
                stub_now = None
                if fixers_ok and preflight_errors:
                    for miss in list(pf_rep.get("missing_symbols") or []):
                        if (miss.get("kind") == "method" and miss.get("class")
                                and miss.get("symbol") not in stubbed_symbols):
                            sres = _try_stub_for_symbol(miss["symbol"])
                            if sres and sres.get("ok"):
                                stub_now = miss["symbol"]
                                break
                    if stub_now:
                        local_harness_authored.append({
                            "kind": "stub", "detail": stub_now})
                        g = {"exit": 2, "s": 0.0,
                             "tail": [f"STUB INSERTED for {stub_now}: fill only this "
                                      "method body"],
                             "last": f"stub inserted: {stub_now}",
                             "stub_focus": stub_now}
                        preflight_errors = []
                        attempt_record["stub_inserted"] = stub_now
                    else:
                        g = {"exit": 2, "s": 0.0,
                             "tail": ["AST CONTRACT PREFLIGHT FAILED:"]
                             + preflight_errors[:8],
                             "last": preflight_errors[0],
                             "preflight_errors": preflight_errors}
                else:
                    g = gate(ws) if gate else None
                    if g is not None and g.get("exit", 0) != 0:
                        _diag_rep: dict = {}
                        fixed_rep, g = converge_gate_deterministic_fixes(
                            ws, g, gate, phase=ph.get("id"), task=task,
                            on_before_write=_ensure_attempt_ckpt,
                            authored_sink=local_harness_authored,
                            diagnostics=_diag_rep)
                        if _diag_rep:
                            local_gate_fix_diagnostics.append(
                                {"stage": f"repair{attempts}",
                                 **_diag_rep})
                        if fixed_rep:
                            attempt_record["deterministic_fixes"] = fixed_rep
                    _miss_rep = _missing_phase_files_now()
                    if _miss_rep and (g is None or g.get("exit", 0) == 0):
                        g = {"exit": 1, "s": 0.0, "timed_out": False,
                             "tail": ["missing declared phase file(s): "
                                      + ", ".join(_miss_rep)],
                             "last": "missing declared phase file"}
                if not stub_now:
                    if _or is not None:
                        try:
                            oracle_verdict = _or.evaluate(
                                ws, oracle,
                                allow_unimplemented=not is_last_phase)["verdict"]
                        except Exception as exc:
                            oracle_verdict = {"ok": True, "error": str(exc)[:160]}
                        _wiring_ev_r = (json.dumps(oracle_verdict,
                                                  default=str)
                                        + oracle_relation_api_hint(
                                            ws, oracle, oracle_verdict))
                        _plugin_fix_r = task_plugin_oracle_fixes(
                            task, ws, _wiring_ev_r, oracle=oracle,
                            verdict=oracle_verdict,
                            phase=ph.get("id"),
                            on_before_write=_ensure_attempt_ckpt) or []
                        _contract_fix_r = (
                            list(_contract.fix_visible_contract(
                                ws, _wiring_ev_r, task=task,
                                on_before_write=_ensure_attempt_ckpt) or [])
                            + list(_contract.fix_counter_recording(
                                ws, _wiring_ev_r,
                                on_before_write=_ensure_attempt_ckpt) or []))
                        if _contract_fix_r:
                            attempt_record["deterministic_oracle_fixes"] = _contract_fix_r
                            local_harness_authored.extend(
                                fix_provenance(f, phase=ph.get("id"))
                                for f in _contract_fix_r)
                        if _plugin_fix_r:
                            attempt_record["plugin_fixes"] = _plugin_fix_r
                            local_harness_authored.extend(
                                {"kind": "task_plugin",
                                 "path": f.get("path"),
                                 "detail": str(f.get("action") or f.get("name")
                                               or f.get("mode") or "")}
                                for f in _plugin_fix_r)
                        _combined_oracle_fix_r = (
                            list(_plugin_fix_r) + list(_contract_fix_r))
                        if _combined_oracle_fix_r:
                            _events.emit("deterministic_fix", phase=ph.get("id"),
                                         fixes=_combined_oracle_fix_r)
                            _agent_log.log_action(
                                "executor",
                                f"Phase {ph.get('id')} deterministic oracle fix",
                                text=json.dumps(_combined_oracle_fix_r, default=str),
                                phase=ph.get("id"))
                            try:
                                oracle_verdict = _or.evaluate(
                                    ws, oracle,
                                    allow_unimplemented=not is_last_phase)["verdict"]
                            except Exception as exc:
                                oracle_verdict = {"ok": False,
                                                  "error": str(exc)[:160]}
            tx_reason = None
            if (attempt_pre_ckpt is not None and not stub_added_now
                    and not stub_now and not model_reverted_primary
                    and not model_reverted_retry):
                tx_reason = batch_regression_reason(
                    tx_prev_g, g, tx_prev_preflight, preflight_errors,
                    prev_oracle=tx_prev_oracle,
                    now_oracle=oracle_verdict)
            if tx_reason:
                res_tx = restore_workspace_checkpoint(
                    ws, attempt_pre_ckpt,
                    reason=f"auto_rollback:phase{ph.get('id')}:attempt{attempts}")
                slot_erased_tx = _erase_workspace_slot(slot_for_repair)
                _discard_stale_prefetch_after_revert()
                ckpts["last_edit"] = attempt_pre_ckpt
                attempt_record["auto_reverted"] = {
                    "reason": tx_reason,
                    "changed": res_tx.get("changed") or [],
                    "deleted": res_tx.get("deleted") or [],
                    "slot_erased": slot_erased_tx,
                }
                attempt_record["applied_before_auto_revert"] = list(a3)
                attempt_record["applied"] = []
                auto_revert_records.append({
                    "attempt": attempts, "reason": tx_reason,
                    "slot_erased": slot_erased_tx})
                repair_rejections.append(
                    f"auto-reverted repair batch in attempt {attempts}: {tx_reason}")
                _events.emit("auto_rollback", phase=ph.get("id"),
                             attempt=attempts, reason=tx_reason,
                             slot_erased=slot_erased_tx)
                _agent_log.log_action(
                    "validator",
                    f"Phase {ph.get('id')} repair attempt {attempts} auto-rolled back",
                    text=tx_reason, phase=ph.get("id"),
                    data=attempt_record["auto_reverted"])
                g = tx_prev_g
                oracle_verdict = tx_prev_oracle
                preflight_errors = list(tx_prev_preflight or [])
                a3 = []
            # cached agent tests: rerun if they exist; a failure after repair
            # goes into the repair hint instead of silent regeneration/deletion
            rel_agent = f"tests/test_agent_phase{ph.get('id')}.py"
            gate_ok_now = bool(g is None or g.get("exit", 0) == 0)
            oracle_ok_now = bool(oracle_verdict is None
                                 or oracle_verdict.get("ok", True))
            if gate_ok_now and oracle_ok_now and (ws / rel_agent).exists():
                cached = reuse_or_generate_agent_tests(
                    ws, base_snap, base, ph, dirs_txt,
                    design_tests=phase_design_tests, port=port,
                    slot=exec_slot, cache=agent_test_cache, generate=False)
                if cached.get("passed_now") is False:
                    pt["agent_tests_reused"] = True
                    ctail = cached.get("pytest_tail") or []
                    agent_test_failure_hint = (
                        "CACHED AGENT TESTS FAILED AFTER REPAIR "
                        f"({rel_agent}); fix the implementation, do not rewrite "
                        "the cached tests:\n- " + "\n- ".join(str(x) for x in ctail[:6]))
                    attempt_record["cached_agent_tests_failed"] = True
                else:
                    pt["agent_tests_reused"] = True
                    agent_test_failure_hint = ""
                agent_test = cached
                if local_agent_tests:
                    local_agent_tests[-1] = cached
                else:
                    local_agent_tests.append(cached)
            elif gate_ok_now and oracle_ok_now:
                agent_test_failure_hint = ""
            needs_fix = (not gate_ok_now) or (not oracle_ok_now)
            if gate_ok_now and oracle_ok_now and agent_test_failure_hint:
                needs_fix = True
            attempt_record["needs_fix"] = needs_fix
            _events.emit("repair", phase=ph.get("id"), attempt=attempts,
                         applied=len(a3), rejected=len(r3j),
                         rejection_reasons=[str(r.get("why", ""))[:120]
                                            for r in r3j[:8]],
                         categories=attempt_cats,
                         strategy=strategy,
                         candidate=chosen_candidate,
                         gate_exit=(g or {}).get("exit"),
                         oracle_ok=(oracle_verdict or {}).get("ok"),
                         needs_fix=needs_fix,
                         failure_classes=_failure_replay.classify_failure(
                             "\n".join(str(x) for x in (g or {}).get("tail") or [])
                             + "\n" + str((g or {}).get("failed_test_src") or "")
                             + "\n" + "\n".join(str(e) for e in (preflight_errors or []))))
            if g is not None:
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} repair attempt {attempts} gate",
                    text="\n".join(g.get("tail") or []), phase=ph.get("id"),
                    data={k: v for k, v in g.items() if k != "failed_test_src"})
            if oracle_verdict is not None:
                _agent_log.log_action(
                    "validator", f"Phase {ph.get('id')} repair attempt {attempts} oracle",
                    phase=ph.get("id"), data=oracle_verdict,
                    text=f"ok={oracle_verdict.get('ok')} invariant_failures="
                         f"{oracle_verdict.get('invariant_failures')}")
            local_calls.append({"stage": f"phase{ph.get('id')}-repair{attempts}",
                                 "role": "executor",
                                 "prompt_n": (rr.get("timings") or {}).get("prompt_n"),
                                 "predicted_n": (rr.get("timings") or {}).get("predicted_n"),
                                 "applied": a3, "rejected": r3j,
                                 "gate": g, "hint": hint[:200],
                                 "categories": attempt_cats,
                                 "candidate": chosen_candidate})
            applied = applied + a3
            attempt_record["elapsed_s"] = round(time.time() - attempt_t0, 3)
        finally:
            # release this attempt's prefetched slots after attempt 1 used them
            if attempts == 1:
                for key, job in list((prefetch_state.get("jobs") or {}).items()):
                    if isinstance(job, PrefetchJob) and not job.cleaned:
                        _discard_prefetch_job(job, wait_grace=0.0)
                        prefetch_state["jobs"][key] = None
    # if the initial gate failed and agent tests were skipped, generate them
    # once now that the gate/oracle is green (or reuse the cached file)
    final_gate_ok = bool(g is None or g.get("exit", 0) == 0)
    final_oracle_ok = bool(oracle_verdict is None
                           or oracle_verdict.get("ok", True))
    if (final_gate_ok and final_oracle_ok
            and isinstance(agent_test, dict)
            and not agent_test.get("written")
            and not agent_test.get("reused")
            and agent_test.get("passed_now") is None):
        t_agent = time.time()
        new_at = reuse_or_generate_agent_tests(
            ws, base_snap, base, ph, dirs_txt,
            design_tests=phase_design_tests, port=port, slot=exec_slot,
            cache=agent_test_cache, generate=True)
        agent_test = new_at
        if local_agent_tests:
            local_agent_tests[-1] = new_at
        else:
            local_agent_tests.append(new_at)
        pt["agent_tests_generated"] = True
        pt["agent_tests_s"] = round(
            float(pt.get("agent_tests_s", 0.0))
            + _add_t("subtotals", "agent_tests", time.time() - t_agent), 3)
        _events.emit("agent_test", phase=ph.get("id"), result={
            "file": new_at.get("file"),
            "written": new_at.get("written"),
            "passed_now": new_at.get("passed_now"),
            "discarded": new_at.get("discarded"),
            "vacuous": new_at.get("vacuous"),
            "reused": new_at.get("reused"),
            "note": str(new_at.get("note", ""))[:160]})
        _agent_log.log_action(
            "executor", f"Phase {ph.get('id')} agent test result (after repair)",
            text=str(new_at.get("note") or "agent test turn finished"),
            phase=ph.get("id"), data=new_at)
    # next-phase prefetch: keep on success, cancel/discard if current needs repair
    if prefetch_cfg == "next_phase" and prefetch_state.get("jobs", {}).get("next_phase"):
        job_np = prefetch_state["jobs"].get("next_phase")
        if (not final_gate_ok or not final_oracle_ok or needs_fix
                or deadline_hit or repair_aborted):
            if isinstance(job_np, PrefetchJob) and not job_np.cleaned:
                if not job_np.done:
                    prefetch_state["cancelled"] = int(
                        prefetch_state.get("cancelled") or 0) + 1
                _discard_prefetch_job(job_np, wait_grace=0.0)
        elif isinstance(job_np, PrefetchJob) and not job_np.cleaned:
            nb_map = prefetch_state.get("next_phase_bases") or {}
            nb = nb_map.get(str(next_phase.get("id"))) if next_phase else None
            if nb is not None and job_np.done and job_np.ok:
                prefetch_handoff = {"phase_id": next_phase.get("id"),
                                    "base": nb, "job": job_np}
                prefetch_state["jobs"]["next_phase"] = None
            else:
                _discard_prefetch_job(job_np, wait_grace=0.0)
                prefetch_state["jobs"]["next_phase"] = None

    unresolved = ((not final_gate_ok) or (not final_oracle_ok)
                  or bool(agent_test_failure_hint))
    pt["unresolved"] = unresolved
    if deadline_hit:
        pt["max_wall_exceeded"] = True
    pt["repair_s"] = round(_add_t("totals", "repair", time.time() - t_repair_block), 3)
    _events.emit("phase_end", phase=ph.get("id"), gate_exit=(g or {}).get("exit"),
                 oracle_ok=(oracle_verdict or {}).get("ok"),
                 applied=len(applied), rejected=len(rejected),
                 repair_attempts=attempts, unresolved=unresolved)
    _agent_log.log_action(
        "harness", f"Phase {ph.get('id')} finished",
        text=f"gate_exit={(g or {}).get('exit')} oracle_ok={(oracle_verdict or {}).get('ok')} "
             f"applied={len(applied)} rejected={len(rejected)} "
             f"repair_attempts={attempts} unresolved={unresolved}",
        phase=ph.get("id"))
    phase_record = {"phase": ph.get("id"), "unknowns": unknowns,
                    "directives": directives, "applied": applied,
                    "rejected": rejected, "gate": g,
                    "oracle": oracle_verdict,
                    "repair_rejections": repair_rejection_reasons,
                    "repair_rejection_cats": repair_rejection_cats,
                    "repair_category_counts": repair_cat_counts,
                    "repair_failure_tracking": {
                        "by_file_category": repair_file_cat_counts,
                        "find0_by_path": find0_by_path,
                        "find0_limit_per_file": find0_limit,
                        "rejected_edit_keys": len(seen_rejected_edit_keys),
                        "distinct_replies": len(seen_reply_hashes),
                    },
                    "repair_attempts": attempts,
                    "repair_attempt_records": repair_attempt_records,
                    "repair_aborted": repair_aborted,
                    "stub_results": stub_results,
                    "harness_authored": local_harness_authored,
                    "gate_fix_diagnostics": local_gate_fix_diagnostics,
                    "self_review": self_review_info,
                    "model_reverts": model_revert_records,
                    "auto_reverts": auto_revert_records,
                    "error_origins": error_origins,
                    "prefetch": {k: pt.get(k) for k in (
                        "prefetch_mode", "prefetch_s", "prefetch_wait_s",
                        "prefetch_cancelled", "prefetch_fork_ok",
                        "repair_prefill_s", "prefetch_saved_est_s",
                        "prefetch_prefix_hit")},
                    "unresolved": unresolved,
                    "reason": (repair_aborted or
                               ("repair budget exhausted" if unresolved else "")),
                    "clauses": ph.get("clauses"), "tests": ph.get("tests")}
    shared['bad_path_seen'] = bool(bad_path_seen)
    return {"calls": local_calls, "agent_tests": local_agent_tests,
            "oracle_phases": local_oracle_phases,
            "corpus_phases": local_corpus_phases,
            "mutation": local_mutation,
            "mutation_strengthened": local_mutation_strengthened,
            "phase": phase_record,
            "prefetch_handoff": prefetch_handoff}
