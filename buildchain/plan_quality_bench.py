"""Benchmark planner phase-plan quality for XXS vs XS with best-of-n sampling.

Builds the real harness planner phase-plan prompt (PLAN_PHASES_SYS + task spec +
task phases + module manifest + required files) for each longscope task, then
runs greedy and best-of-n sampled plans and evaluates them with deterministic
shape/coverage/dependency/invariant checks.

Outputs:
  buildchain/plan_quality_bench/result.json
  buildchain/plan_quality_bench/progress.jsonl
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"

OUT_DIR = BUILDCHAIN / "plan_quality_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / os.environ.get("PQB_OUT", "result.json")
PROGRESS_PATH = OUT_DIR / os.environ.get("PQB_PROGRESS", "progress.jsonl")
TASK_SET = os.environ.get("PQB_TASK_SET", "").strip()
TAG = os.environ.get("PQB_TAG", TASK_SET).strip()
RUNTIME_BASE = OUT_DIR / os.environ.get(
    "PQB_RUNTIME_DIR", f"runtime_{TAG}" if TAG else "runtime")
RUNTIME_BASE.mkdir(parents=True, exist_ok=True)

TASKS = [x.strip() for x in os.environ.get(
    "PQB_TASKS",
    "ls1,ls2,ls3,unseen-export,unseen-tags,unseen-ledger-budget-rollover,unseen-ledger-tag-retag",
).split(",") if x.strip()]
VARIANTS = [x.strip() for x in os.environ.get(
    "PQB_VARIANTS", "xxs_131k,xxs_96k,xs_96k,xs_65k").split(",") if x.strip()]
REPEATS = int(os.environ.get("PQB_REPEATS", "3"))
N_BEST = int(os.environ.get("PQB_N", "8"))
TEMP = float(os.environ.get("PQB_TEMP", "0.8"))
TOP_P = float(os.environ.get("PQB_TOP_P", "0.95"))
TOP_K = int(os.environ.get("PQB_TOP_K", "20"))
GREEDY = os.environ.get("PQB_GREEDY", "1") != "0"
N_PREDICT = int(os.environ.get("PQB_NPREDICT", "3600"))
DRAFT_N = int(os.environ.get("PQB_DRAFT_N", "6"))
BUDGET_S = float(os.environ.get("PQB_BUDGET_S", "2400"))
START_TIME = time.time()

os.environ.update({
    "HARNESS_EXE": str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_KV": "q8_0",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "GGML_KVC_ATTN": "1",
    "HARNESS_MTP": "1",
    "HARNESS_DRAFT_N": str(DRAFT_N),
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "1",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_NP": "10",
    "HARNESS_B": "16384",
    "HARNESS_WARMUP": "0",
    "LLAMA_MTP_SHARE_COMPUTE": "1",
    "HARNESS_EXEC_PORT": "8093",
    "HARNESS_SERVER_ARGS": (
        "-lv 4 --ctx-checkpoints 0 --spec-draft-type-k q8_0 "
        "--spec-draft-type-v q5_1 --spec-draft-n-ubatch 64"
    ),
})

sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

VARIANTS_MAP = {
    "xxs_131k": ("UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 131072),
    "xxs_96k": ("UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 98304),
    "xs_96k": ("UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 98304),
    "xs_65k": ("UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 65536),
}


def budget_left() -> float:
    return BUDGET_S - (time.time() - START_TIME)


def save_partial(result: dict) -> None:
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    tmp.replace(OUT_PATH)


def progress(entry: dict) -> None:
    entry = {"t_s": round(time.time() - START_TIME, 1), **entry}
    with open(PROGRESS_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
    print(json.dumps(entry, default=str), flush=True)


def norm_path(value: object) -> str:
    return str(value or "").strip().replace("\\", "/").lstrip("/")


def evaluate_plan(text: str, task: dict, ws: Path) -> dict:
    plan = ta.json_obj_lenient(text)
    checks = {
        "parse_ok": isinstance(plan, dict),
        "harness_shape_ok": False,
        "goals_ok": False,
        "unique_ids_ok": False,
        "paths_ok": False,
        "required_files_ok": False,
        "deps_ok": False,
        "deps_earlier_ok": False,
        "invariants_ok": False,
        "phase_count_ok": False,
        "task_files_ok": False,
        "task_order_ok": False,
        "task_dep_order_ok": False,
    }
    if not isinstance(plan, dict):
        return {"plan": None, "checks": checks, "harness_ok": False, "score": 0,
                "success": False, "strong_success": False,
                "complex_success": False}
    phases = plan.get("phases")
    harness_shape = True
    if not isinstance(phases, list) or len(phases) < 3:
        harness_shape = False
    phases = phases if isinstance(phases, list) else []
    for item in phases:
        if not isinstance(item, dict):
            harness_shape = False
            continue
        files = item.get("files")
        if files is not None:
            if not isinstance(files, list):
                harness_shape = False
            else:
                for f in files:
                    if not isinstance(f, str) or not f.strip():
                        harness_shape = False
                    elif ta.is_template_echo_edit({"path": f}):
                        harness_shape = False
        deps = item.get("depends_on")
        if deps is not None and not isinstance(deps, list):
            harness_shape = False
    checks["harness_shape_ok"] = harness_shape

    goals_ok = bool(phases) and all(
        isinstance(p, dict) and isinstance(p.get("goal"), str) and p.get("goal").strip()
        for p in phases)
    checks["goals_ok"] = goals_ok
    ids = []
    unique_ids_ok = True
    for p in phases:
        if not isinstance(p, dict):
            unique_ids_ok = False
            continue
        pid = p.get("id")
        if pid is None or isinstance(pid, (dict, list)):
            unique_ids_ok = False
        else:
            ids.append(str(pid))
    if len(set(ids)) != len(ids) or not ids:
        unique_ids_ok = False
    checks["unique_ids_ok"] = unique_ids_ok

    required = {norm_path(x) for x in (task.get("required_files") or [])}
    task_phase_files = []
    for p in task.get("phases") or []:
        if isinstance(p, dict):
            task_phase_files.append([norm_path(x) for x in (p.get("files") or [])])

    plan_files = set()
    paths_ok = bool(phases)
    for p in phases:
        if not isinstance(p, dict):
            paths_ok = False
            continue
        files = p.get("files")
        if not isinstance(files, list):
            paths_ok = False
            continue
        for f in files:
            if not isinstance(f, str) or not f.strip():
                paths_ok = False
                continue
            rel = norm_path(f)
            if not rel or ta.is_template_echo_edit({"path": rel}):
                paths_ok = False
                continue
            if rel not in required and not (ws / rel).exists():
                paths_ok = False
            plan_files.add(rel)
    checks["paths_ok"] = paths_ok
    checks["required_files_ok"] = required.issubset(plan_files)

    id_set = set(ids)
    deps_ok = True
    deps_earlier_ok = True
    pos = {pid: i for i, pid in enumerate(ids)}
    for i, p in enumerate(phases):
        if not isinstance(p, dict):
            deps_ok = False
            continue
        deps = p.get("depends_on")
        if deps is None:
            deps = []
        if not isinstance(deps, list):
            deps_ok = False
            continue
        for d in deps:
            if isinstance(d, (dict, list)) or str(d) not in id_set:
                deps_ok = False
                deps_earlier_ok = False
            elif pos.get(str(d), 9999) >= i:
                deps_earlier_ok = False
    checks["deps_ok"] = deps_ok
    checks["deps_earlier_ok"] = deps_ok and deps_earlier_ok

    inv = plan.get("invariants")
    checks["invariants_ok"] = (
        isinstance(inv, list) and bool(inv)
        and all(isinstance(x, str) and x.strip() for x in inv))
    checks["phase_count_ok"] = 3 <= len(phases) <= 4
    checks["task_files_ok"] = bool(task_phase_files) and all(
        set(files).issubset(plan_files) for files in task_phase_files if files)
    first_idx = []
    for files in task_phase_files:
        hits = []
        for f in files:
            for i, p in enumerate(phases):
                if isinstance(p, dict):
                    pf = {norm_path(x) for x in (p.get("files") or [])}
                    if f in pf:
                        hits.append(i)
        if hits:
            first_idx.append(min(hits))
    checks["task_order_ok"] = bool(first_idx) and all(
        first_idx[i] <= first_idx[i + 1] for i in range(len(first_idx) - 1))

    # Plan dependency ancestors by phase position (for task-phase dep chains).
    id_to_pos = {str(x): i for i, x in enumerate(ids)}
    ancestors: list[set[int]] = []
    for i, p in enumerate(phases):
        an: set[int] = set()
        if isinstance(p, dict) and isinstance(p.get("depends_on"), list):
            for d in p.get("depends_on") or []:
                if isinstance(d, (dict, list)):
                    continue
                j = id_to_pos.get(str(d))
                if j is not None and j < i:
                    an.add(j)
                    an |= ancestors[j]
        ancestors.append(an)
    plan_phase_files = [
        {norm_path(x) for x in (p.get("files") or [])}
        if isinstance(p, dict) and isinstance(p.get("files"), list) else set()
        for p in phases
    ]
    task_phases = task.get("phases") or []
    task_by_id = {str(p.get("id")): p for p in task_phases if isinstance(p, dict)}
    task_dep_ok = True
    for tp in task_phases:
        if not isinstance(tp, dict):
            continue
        pfiles = {norm_path(x) for x in (tp.get("files") or [])}
        p_idxs = [i for i, fs in enumerate(plan_phase_files) if fs & pfiles]
        for dep in tp.get("depends_on") or []:
            dp = task_by_id.get(str(dep))
            if not dp:
                continue
            qfiles = {norm_path(x) for x in (dp.get("files") or [])}
            q_idxs = [i for i, fs in enumerate(plan_phase_files) if fs & qfiles]
            if not p_idxs or not q_idxs:
                continue  # missing coverage is reported by task_files_ok
            for b in p_idxs:
                if not any(a == b or a in ancestors[b] for a in q_idxs):
                    task_dep_ok = False
    checks["task_dep_order_ok"] = bool(task_dep_ok)

    weights = {
        "parse_ok": 2, "harness_shape_ok": 2, "goals_ok": 1,
        "unique_ids_ok": 1, "paths_ok": 2, "required_files_ok": 2,
        "deps_ok": 1, "deps_earlier_ok": 1, "invariants_ok": 1,
        "phase_count_ok": 1, "task_files_ok": 2, "task_order_ok": 1,
        "task_dep_order_ok": 1,
    }
    score = sum(w for k, w in weights.items() if checks.get(k))
    success = bool(
        checks["parse_ok"] and checks["harness_shape_ok"] and checks["goals_ok"]
        and checks["paths_ok"] and checks["required_files_ok"]
        and checks["deps_ok"] and checks["invariants_ok"])
    strong_success = bool(success and checks["phase_count_ok"] and checks["task_files_ok"])
    complex_success = bool(
        success and checks["phase_count_ok"] and checks["task_files_ok"]
        and checks["task_order_ok"] and checks["task_dep_order_ok"])
    return {
        "plan": plan,
        "checks": checks,
        "harness_ok": bool(checks["parse_ok"] and checks["harness_shape_ok"]),
        "score": score,
        "success": success,
        "strong_success": strong_success,
        "complex_success": complex_success,
    }


def _load_bench_task(task_id: str) -> dict:
    if not TASK_SET:
        return lt.load_task(task_id)
    data = json.loads((OUT_DIR / f"{TASK_SET}_tasks.json").read_text(encoding="utf-8"))
    items = data.get("tasks") if isinstance(data, dict) else data
    for item in items or []:
        if isinstance(item, dict) and item.get("id") == task_id:
            task = dict(item)
            task.setdefault("spec", [])
            task.setdefault("phases", [])
            task.setdefault("required_files", [])
            return task
    raise KeyError(f"task {task_id} not found in {TASK_SET}_tasks.json")


def build_prompts() -> list[dict]:
    prompts = []
    for task_id in TASKS:
        task = _load_bench_task(task_id)
        repo = task.get("repo") or "whack-26"
        ws = ROOT.parent / repo
        spec = "\n".join(task.get("spec") or [])
        plan_ctx = ta.module_manifest(ws)
        files_list = "\n".join(f"- {f}" for f in task.get("required_files", []))
        plan_msg = (
            f"TASK:\n{spec}\n\n{ta.task_phases_text(task)}\n\n"
            f"{plan_ctx}FILES (task-required; include all, plus other existing modules "
            f"from the manifest when needed):\n{files_list}"
        )
        prompt = (ta.PLAN_PHASES_SYS.strip() + "\n\n" + plan_msg.strip() + "\n\n{").strip()
        prompts.append({
            "task": task_id,
            "task_obj": task,
            "ws": str(ws),
            "system_prompt": ta.PLAN_PHASES_SYS.strip(),
            "user_text": plan_msg.strip(),
            "prompt": prompt,
            "prompt_chars": len(prompt),
        })
    return prompts


def _native_chat(port: int, messages: list[dict], slots: int, temperature: float,
                 top_p: float | None, top_k: int, seed: int, max_tokens: int,
                 draft_n: int, timeout: float = 1800.0) -> dict:
    """Exact planner path: harness chat_reasoning -> /v1/chat/completions,
    thinking enabled, non-streaming, slot-pinned, speculative draft depth."""
    body = {
        "model": os.environ.get("HARNESS_CHAT_MODEL", "local-model"),
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_k": int(top_k),
        "seed": int(seed),
        "stream": False,
        "cache_prompt": True,
        "id_slot": int(slots),
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if top_p is not None:
        body["top_p"] = float(top_p)
    if draft_n > 0:
        body["speculative.n_max"] = int(draft_n)
    t0 = time.time()
    try:
        d = ta._http_json(port, "/v1/chat/completions", body, timeout)
    except Exception as exc:
        return {"content": "", "reasoning": "", "timings": {},
                "finish_reason": None, "wall_s": round(time.time() - t0, 3),
                "error": f"transport error: {exc}"[:240]}
    wall = time.time() - t0
    choices = d.get("choices") if isinstance(d, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, default=str)
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, default=str)
    return {"content": content, "reasoning": reasoning,
            "timings": d.get("timings", {}) if isinstance(d, dict) else {},
            "finish_reason": choice.get("finish_reason"),
            "wall_s": round(wall, 3),
            "error": (str(d.get("error"))[:240] if isinstance(d, dict) and d.get("error") else None)}


def run_one(port: int, system: str, user_text: str, slot: int, temperature: float,
            top_p: float | None, top_k: int, seed: int,
            task: dict, ws: Path, timeout: float = 1800.0) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
    ]
    live_index_holder: dict = {"index": None}
    total_pred = 0
    total_pred_ms = 0.0
    total_draft = 0
    total_accepted = 0
    total_prompt = 0
    total_wall = 0.0
    tool_requests = []
    content = ""
    reasoning_all = ""
    error = None
    finish_reason = None
    rounds_used = 0
    for round_i in range(3):
        res = _native_chat(port, messages, slot, temperature, top_p, top_k,
                           seed, N_PREDICT, DRAFT_N, timeout=timeout)
        rounds_used += 1
        total_wall += float(res.get("wall_s") or 0.0)
        content = res.get("content") or ""
        reasoning_all += res.get("reasoning") or ""
        tm = res.get("timings") or {}
        total_pred += int(tm.get("predicted_n") or 0)
        total_pred_ms += float(tm.get("predicted_ms") or 0.0)
        total_draft += int(tm.get("draft_n") or 0)
        total_accepted += int(tm.get("draft_n_accepted") or 0)
        total_prompt += int(tm.get("prompt_n") or 0)
        finish_reason = res.get("finish_reason")
        error = res.get("error")
        req = ta._tool_request_from_text(content)
        if not req or round_i >= 2 or error:
            break
        tool_requests.append(req)
        tool_text = ta._format_tool_blocks(ws, req, live_index_holder)
        if not tool_text.strip():
            break
        messages.append({"role": "assistant", "content": content})
        messages.append({
            "role": "user",
            "content": "TOOL RESULT:\n" + tool_text.strip()
                       + "\n\nReply with the final JSON object now.",
        })
    ev = evaluate_plan(content, task, ws)
    acc = (total_accepted / total_draft) if total_draft else None
    decode_tps = ((total_pred / (total_pred_ms / 1000.0))
                  if total_pred_ms > 0 and total_pred > 0 else None)
    return {
        "slot": slot,
        "seed": seed,
        "temperature": temperature,
        "wall_s": round(total_wall, 3),
        "rounds": rounds_used,
        "prompt_n": total_prompt,
        "predicted_n": total_pred,
        "predicted_ms": round(total_pred_ms, 1),
        "draft_n": total_draft,
        "draft_n_accepted": total_accepted,
        "draft_acceptance": round(acc, 4) if acc is not None else None,
        "decode_tok_s": round(decode_tps, 2) if decode_tps is not None else None,
        "reasoning_chars": len(reasoning_all),
        "tool_requests": len(tool_requests),
        "finish_reason": finish_reason,
        "error": error,
        "content_head": content[:240],
        **ev,
    }


def summarize_candidates(cands: list[dict]) -> dict:
    n = len(cands)
    if not n:
        return {}
    succ = [bool(c.get("success")) for c in cands]
    strong = [bool(c.get("strong_success")) for c in cands]
    cplx = [bool(c.get("complex_success")) for c in cands]
    harness = [bool(c.get("harness_ok")) for c in cands]
    scores = [int(c.get("score") or 0) for c in cands]
    best_idx = max(range(n), key=lambda i: (succ[i], bool(cplx[i]), strong[i], scores[i], -i))
    # best-of-7 leave-one-out success rate
    b7 = []
    b7_harness = []
    b7_cplx = []
    if n >= 8:
        for skip in range(n):
            sub = [succ[i] for i in range(n) if i != skip]
            b7.append(any(sub))
            subh = [harness[i] for i in range(n) if i != skip]
            b7_harness.append(any(subh))
            subc = [cplx[i] for i in range(n) if i != skip]
            b7_cplx.append(any(subc))
    # uniqueness on phases/invariants JSON
    sigs = set()
    for c in cands:
        plan = c.get("plan")
        if isinstance(plan, dict):
            sigs.add(json.dumps({
                "phases": plan.get("phases"),
                "invariants": plan.get("invariants"),
            }, sort_keys=True, default=str))
    decs = [float(c["decode_tok_s"]) for c in cands
            if isinstance(c.get("decode_tok_s"), (int, float))]
    waits = [float(c["wall_s"]) for c in cands
             if isinstance(c.get("wall_s"), (int, float))]
    return {
        "n": n,
        "harness_valid_count": sum(harness),
        "harness_pass1": round(sum(harness) / n, 4),
        "best_of_n_oracle_harness": any(harness),
        "best_of_n_selected_harness": bool(harness[best_idx]),
        "best_of_7_oracle_harness_rate": round(sum(b7_harness) / len(b7_harness), 4) if b7_harness else None,
        "length_cap_count": sum(1 for c in cands if c.get("finish_reason") == "length"),
        "error_count": sum(1 for c in cands if c.get("error")),
        "success_count": sum(succ),
        "strong_success_count": sum(strong),
        "complex_success_count": sum(cplx),
        "pass1_success": round(sum(succ) / n, 4),
        "pass1_strong": round(sum(strong) / n, 4),
        "pass1_complex": round(sum(cplx) / n, 4),
        "best_of_n_oracle_success": any(succ),
        "best_of_n_oracle_strong": any(strong),
        "best_of_n_oracle_complex": any(cplx),
        "best_of_n_selected_success": bool(succ[best_idx]),
        "best_of_n_selected_strong": bool(strong[best_idx]),
        "best_of_n_selected_complex": bool(cplx[best_idx]),
        "best_of_n_selected_idx": best_idx,
        "best_of_7_oracle_success_rate": round(sum(b7) / len(b7), 4) if b7 else None,
        "best_of_7_oracle_complex_rate": round(sum(b7_cplx) / len(b7_cplx), 4) if b7_cplx else None,
        "unique_plans": len(sigs),
        "unique_rate": round(len(sigs) / n, 4),
        "mean_score": round(statistics.mean(scores), 2),
        "mean_predicted_n": round(statistics.mean([int(c.get("predicted_n") or 0) for c in cands]), 1),
        "mean_wall_s": round(statistics.mean(waits), 2) if waits else None,
        "mean_delete_tok_s": None,
        "mean_decode_tok_s": round(statistics.mean(decs), 2) if decs else None,
        "mean_tool_requests": round(statistics.mean([int(c.get("tool_requests") or 0) for c in cands]), 2),
        "mean_acceptance": round(statistics.mean([
            float(c["draft_acceptance"]) for c in cands
            if c.get("draft_acceptance") is not None
        ]), 4) if any(c.get("draft_acceptance") is not None for c in cands) else None,
    }


def run_variant(name: str, prompts: list[dict], result: dict) -> dict:
    model_dir, model_stem, ctx = VARIANTS_MAP[name]
    for key in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(key, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{model_stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{model_stem}-00002-of-00002.gguf")
    log_base = RUNTIME_BASE / name
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / (f"slots_{TAG}_{name}" if TAG else f"slots_{name}")
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    out = {"variant": name, "ctx": ctx, "status": "starting", "tasks": []}
    result["variants"].append(out)
    save_partial(result)
    try:
        rt.start()
        pid = int(rt.exec_proc.pid)
        out["server_pid"] = pid
        out["status"] = "running"
        save_partial(result)
        progress({"variant": name, "stage": "loaded", "pid": pid})
        npar = int(os.environ.get("HARNESS_NP", "10"))
        n = max(1, min(N_BEST, npar - 1))
        template_slot = npar - 1
        branch_slots = list(range(n))
        for pidx, item in enumerate(prompts):
            if budget_left() < 90:
                out.setdefault("budget_skipped", []).append(item["task"])
                break
            task = item["task_obj"]
            ws = Path(item["ws"])
            t_entry = {
                "task": item["task"],
                "prompt_chars": item["prompt_chars"],
                "greedy": None,
                "batches": [],
            }
            # Prime the template slot with the exact native chat-template
            # planner prompt (same thinking template/kwargs as the harness).
            t0 = time.time()
            prime_msgs = [
                {"role": "system", "content": item["system_prompt"]},
                {"role": "user", "content": item["user_text"]},
            ]
            pr = _native_chat(rt.port, prime_msgs, template_slot, 0.0, None, 1, 0,
                              1, DRAFT_N, timeout=1800.0)
            ptm = pr.get("timings") or {}
            t_entry["prime"] = {
                "wall_s": round(time.time() - t0, 3),
                "prompt_n": ptm.get("prompt_n"),
                "prompt_per_second": ptm.get("prompt_per_second"),
                "error": pr.get("error"),
            }
            # Greedy single plan
            if GREEDY and budget_left() > 60:
                for s in branch_slots:
                    try:
                        ta.slot_action(rt.port, s, "erase", "", timeout=120.0)
                    except Exception:
                        pass
                forks = [ta.slot_fork(rt.port, s, template_slot, timeout=600.0)
                         for s in branch_slots]
                t_entry["greedy_fork_ok"] = all(f.get("ok") for f in forks)
                g = run_one(rt.port, item["system_prompt"], item["user_text"],
                            branch_slots[0], 0.0, None, 1, 0, task, ws)
                t_entry["greedy"] = g
                save_partial(result)
                progress({
                    "variant": name, "stage": "greedy", "task": item["task"],
                    "success": g["success"], "strong": g["strong_success"],
                    "harness_ok": g.get("harness_ok"), "score": g["score"],
                    "predicted_n": g.get("predicted_n"),
                    "wall_s": g.get("wall_s"),
                    "acceptance": g.get("draft_acceptance"),
                    "decode_tok_s": g.get("decode_tok_s"),
                })
            # Sampling batches
            for rep in range(REPEATS):
                if budget_left() < 60:
                    break
                for s in branch_slots:
                    try:
                        ta.slot_action(rt.port, s, "erase", "", timeout=120.0)
                    except Exception:
                        pass
                forks = [ta.slot_fork(rt.port, s, template_slot, timeout=600.0)
                         for s in branch_slots]
                seeds = [1000 + pidx * 100 + rep * 10 + i for i in range(n)]
                t_b = time.time()

                def worker(i: int) -> dict:
                    return run_one(rt.port, item["system_prompt"], item["user_text"],
                                   branch_slots[i], TEMP, TOP_P, TOP_K, seeds[i], task, ws)

                with ThreadPoolExecutor(max_workers=n) as ex:
                    cands = list(ex.map(worker, range(n)))
                for i, c in enumerate(cands):
                    c["candidate"] = i
                summary = summarize_candidates(cands)
                batch = {
                    "rep": rep,
                    "temperature": TEMP,
                    "top_p": TOP_P,
                    "top_k": TOP_K,
                    "fork_ok": all(f.get("ok") for f in forks),
                    "wall_s": round(time.time() - t_b, 2),
                    "candidates": cands,
                    "summary": summary,
                }
                t_entry["batches"].append(batch)
                save_partial(result)
                progress({
                    "variant": name, "stage": "batch", "task": item["task"],
                    "rep": rep, "wall_s": batch["wall_s"],
                    "summary": summary,
                })
            out["tasks"].append(t_entry)
            save_partial(result)
            progress({"variant": name, "stage": "task_done", "task": item["task"],
                      "greedy": (t_entry.get("greedy") or {}).get("success"),
                      "batches": len(t_entry["batches"])})
        out["status"] = "done"
        out["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"variant": name, "stage": "variant_done", "elapsed_s": out["elapsed_s"]})
    except Exception as exc:
        out["status"] = "error"
        out["error"] = str(exc)[:400]
        save_partial(result)
        progress({"variant": name, "stage": "error", "error": out["error"]})
    finally:
        try:
            rt.stop()
        except Exception as exc:
            out["stop_error"] = str(exc)[:200]
        save_partial(result)
    return out


def main() -> int:
    prompts = build_prompts()
    result = {
        "started_at": time.time(),
        "budget_s": BUDGET_S,
        "repeats": REPEATS,
        "n_best": N_BEST,
        "temperature": TEMP,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "n_predict": N_PREDICT,
        "path": "planner_thinking_native_chat",
        "task_set": TASK_SET or "longscope",
        "tag": TAG,
        "tasks": TASKS,
        "variants_requested": VARIANTS,
        "prompts": [{"task": x["task"], "prompt_chars": x["prompt_chars"]} for x in prompts],
        "variants": [],
    }
    PROGRESS_PATH.write_text("", encoding="utf-8")
    save_partial(result)
    try:
        for name in VARIANTS:
            if name not in VARIANTS_MAP:
                continue
            if budget_left() < 120:
                result.setdefault("budget_skipped_variants", []).append(name)
                save_partial(result)
                break
            run_variant(name, prompts, result)
    finally:
        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"stage": "all_done", "elapsed_s": result["elapsed_s"]})
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
