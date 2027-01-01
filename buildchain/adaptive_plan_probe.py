"""Adaptive theoretical plan-quality probe for the local Qwen4 planner.

The planner gets the real harness system prompt (PLAN_PHASES_SYS) and a
theoretical task spec, but the expected phase structure/files are hidden from
the prompt and kept only in the grader.  We run greedy plus sampled candidates
for each model variant, save full outputs, and apply deterministic structural
and hidden-rubric checks.  Final quality grading is done by inspecting the
saved plans as well as the automatic checks.

Usage (through gpuq, never directly on a busy GPU):
  python buildchain/adaptive_plan_probe.py --level 1 --variants xxs_131k,xs_96k
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
OUT_DIR = BUILDCHAIN / "adaptive_plan_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TOOLS = ROOT / "tools"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"

# Env must be set before importing longscope_twoagent: EXEC_PORT and the
# runtime's --kv-unified / slot logic read os.environ at import/start time.
os.environ.update({
    "HARNESS_EXE": str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
    "HARNESS_PROFILE": "throughput",
    "HARNESS_KV_UNIFIED": "1",
    "HARNESS_KV": "q8_0",
    "HARNESS_CTK": "q8_0",
    "HARNESS_CTV": "q5_1",
    "GGML_KVC_ATTN": "1",
    "HARNESS_MTP": "1",
    "HARNESS_DRAFT_N": "6",
    "HARNESS_BACKEND_SAMPLING": "0",
    "HARNESS_REQUEST_QUEUE": "1",
    "HARNESS_BLOCK_TABLE": "0",
    "HARNESS_LIVE_EVICT_PAGES": "0",
    "HARNESS_NP": "10",
    "HARNESS_B": "16384",
    "HARNESS_WARMUP": "0",
    "LLAMA_MTP_SHARE_COMPUTE": "1",
    "HARNESS_EXEC_PORT": "8094",
    "HARNESS_SERVER_ARGS": (
        "-lv 4 --ctx-checkpoints 0 --spec-draft-type-k q8_0 "
        "--spec-draft-type-v q5_1 --spec-draft-n-ubatch 64"
    ),
})

sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(OUT_DIR))
import levels as level_data  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

VARIANTS_MAP = {
    "xxs_131k": ("UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 131072),
    "xxs_96k": ("UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 98304),
    "xs_96k": ("UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 98304),
    "xs_65k": ("UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 65536),
}

WEIGHTS = {
    "parse_ok": 2, "harness_shape_ok": 2, "goals_ok": 1,
    "unique_ids_ok": 1, "paths_ok": 2, "required_files_ok": 2,
    "deps_ok": 1, "deps_earlier_ok": 1, "invariants_ok": 1,
    "phase_count_ok": 1, "goals_short_ok": 1, "files_per_phase_ok": 1,
}

CFG: dict = {}
OUT_PATH: Path | None = None
PROGRESS_PATH: Path | None = None
START_TIME = time.time()


def budget_left() -> float:
    return float(CFG.get("budget_s", 1500.0)) - (time.time() - START_TIME)


def save_partial(result: dict) -> None:
    if OUT_PATH is None:
        return
    tmp = OUT_PATH.with_suffix(OUT_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    tmp.replace(OUT_PATH)


def progress(entry: dict) -> None:
    entry = {"t_s": round(time.time() - START_TIME, 1), **entry}
    if PROGRESS_PATH is not None:
        with open(PROGRESS_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    print(json.dumps(entry, default=str), flush=True)


def norm_path(value: object) -> str:
    return str(value or "").strip().replace("\\", "/").lstrip("/")


def _dict_phases(phases: object) -> list[dict]:
    return [p for p in phases if isinstance(p, dict)] if isinstance(phases, list) else []


def _files_of(p: object) -> list[str]:
    if not isinstance(p, dict):
        return []
    files = p.get("files")
    return [norm_path(x) for x in files if isinstance(x, str)] if isinstance(files, list) else []


def _empty_hidden(level: dict) -> dict:
    concepts = level["hidden"]["invariant_concepts"]
    return {
        "groups_covered": False,
        "group_positions": {},
        "order_edges": {},
        "dep_edges": {},
        "order_edge_ratio": 0.0,
        "strict_layer_order_ok": False,
        "weak_layer_order_ok": False,
        "dep_chain_ratio": 0.0,
        "dep_complete_ratio": 0.0,
        "explicit_dep_ok": False,
        "explicit_dep_complete_ok": False,
        "duplicate_file_assignments": [],
        "extra_existing_files": [],
        "missing_required_files": sorted(norm_path(x) for x in level["required_files"]),
        "invariant_count": 0,
        "invariant_concepts_matched": [],
        "invariant_concepts_missing": [c["id"] for c in concepts],
        "concept_coverage": 0.0,
        "goal_word_counts": [],
        "goals_within_10_words": False,
        "phase_count": 0,
        "phase_file_counts": [],
        "max_phase_files_actual": 0,
        "files_per_phase_ok": False,
    }


def evaluate_plan(text: str, level: dict, ws: Path) -> dict:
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
        "goals_short_ok": False,
        "files_per_phase_ok": False,
    }
    if not isinstance(plan, dict):
        return {
            "plan": None, "checks": checks, "hidden": _empty_hidden(level),
            "harness_ok": False, "score": 0, "diagnostic_score": 0.0,
            "success": False, "strong_success": False, "complex_success": False,
        }

    phases = plan.get("phases")
    harness_shape = isinstance(phases, list) and len(phases) >= 3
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
        for p in phases
    )
    checks["goals_ok"] = goals_ok

    ids: list[str] = []
    unique_ids_ok = True
    phase_id_pos: dict[str, int] = {}
    for i, p in enumerate(phases):
        if not isinstance(p, dict):
            unique_ids_ok = False
            continue
        pid = p.get("id")
        if pid is None or isinstance(pid, (dict, list)):
            unique_ids_ok = False
        else:
            sid = str(pid)
            ids.append(sid)
            phase_id_pos.setdefault(sid, i)
    if len(set(ids)) != len(ids) or not ids:
        unique_ids_ok = False
    checks["unique_ids_ok"] = unique_ids_ok

    required = {norm_path(x) for x in (level.get("required_files") or [])}
    plan_files: set[str] = set()
    file_to_phases: dict[str, list[int]] = {}
    paths_ok = bool(phases)
    for i, p in enumerate(phases):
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
            file_to_phases.setdefault(rel, [])
            if i not in file_to_phases[rel]:
                file_to_phases[rel].append(i)
    checks["paths_ok"] = paths_ok
    checks["required_files_ok"] = required.issubset(plan_files)

    deps_ok = True
    deps_earlier_ok = True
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
            if isinstance(d, (dict, list)) or str(d) not in phase_id_pos:
                deps_ok = False
                deps_earlier_ok = False
            elif phase_id_pos.get(str(d), 9999) >= i:
                deps_earlier_ok = False
    checks["deps_ok"] = deps_ok
    checks["deps_earlier_ok"] = deps_ok and deps_earlier_ok

    inv = plan.get("invariants")
    inv_list = [x for x in inv if isinstance(x, str) and x.strip()] if isinstance(inv, list) else []
    checks["invariants_ok"] = (
        isinstance(inv, list) and bool(inv)
        and all(isinstance(x, str) and x.strip() for x in inv)
    )
    phase_range = level.get("phase_range") or [3, 4]
    checks["phase_count_ok"] = int(phase_range[0]) <= len(phases) <= int(phase_range[1])
    goal_word_counts = [
        len(p["goal"].split()) for p in _dict_phases(phases)
        if isinstance(p.get("goal"), str) and p["goal"].strip()
    ]
    checks["goals_short_ok"] = bool(goal_word_counts) and all(n <= 10 for n in goal_word_counts)
    phase_file_counts = [len(_files_of(p)) for p in _dict_phases(phases)]
    max_phase_cap = level.get("max_phase_files")
    checks["files_per_phase_ok"] = (
        bool(phase_file_counts) and all(n <= int(max_phase_cap) for n in phase_file_counts)
        if max_phase_cap else True
    )

    # ---- Hidden rubric diagnostics (not shown to the model) ----
    hidden = level["hidden"]
    groups = hidden["groups"]
    group_positions: dict[str, list[int]] = {}
    for g in groups:
        gfiles = [norm_path(x) for x in g["files"]]
        pos = sorted({i for f in gfiles for i in file_to_phases.get(f, [])})
        group_positions[g["id"]] = pos

    order_edges: dict[str, dict] = {}
    for a, b in hidden.get("order_edges", []):
        pa = group_positions.get(a, [])
        pb = group_positions.get(b, [])
        strict = bool(pa and pb and max(pa) < min(pb))
        weak = bool(
            pa and pb
            and statistics.mean(pa) < statistics.mean(pb)
            and min(pa) <= min(pb) and max(pa) <= max(pb)
        )
        order_edges[f"{a}->{b}"] = {
            "ok": strict, "weak": weak, "a_phases": pa, "b_phases": pb,
        }
    order_edge_vals = list(order_edges.values())
    strict_layer_order_ok = bool(order_edge_vals) and all(v["ok"] for v in order_edge_vals)
    weak_layer_order_ok = bool(order_edge_vals) and all(v["weak"] for v in order_edge_vals)
    order_edge_ratio = (
        sum(1 for v in order_edge_vals if v["ok"]) / len(order_edge_vals)
        if order_edge_vals else 0.0
    )

    ancestors: list[set[int]] = []
    for i, p in enumerate(phases):
        an: set[int] = set()
        if isinstance(p, dict) and isinstance(p.get("depends_on"), list):
            for d in p.get("depends_on") or []:
                if isinstance(d, (dict, list)):
                    continue
                j = phase_id_pos.get(str(d))
                if j is not None and j < i:
                    an.add(j)
                    an |= ancestors[j]
        ancestors.append(an)

    dep_edges: dict[str, dict] = {}
    for a, b in hidden.get("dep_edges", []):
        pa = group_positions.get(a, [])
        pb = group_positions.get(b, [])
        linked = sum(
            1 for bj in pb for ai in pa
            if ai < bj and ai in ancestors[bj]
        )
        complete = bool(pa and pb) and all(
            any(ai < bj and ai in ancestors[bj] for ai in pa) for bj in pb
        )
        dep_edges[f"{a}->{b}"] = {
            "ok": linked > 0, "complete": complete, "linked": linked,
        }
    dep_edge_vals = list(dep_edges.values())
    explicit_dep_ok = bool(dep_edge_vals) and all(v["ok"] for v in dep_edge_vals)
    explicit_dep_complete_ok = bool(dep_edge_vals) and all(v["complete"] for v in dep_edge_vals)
    dep_chain_ratio = (
        sum(1 for v in dep_edge_vals if v["ok"]) / len(dep_edge_vals)
        if dep_edge_vals else 0.0
    )
    dep_complete_ratio = (
        sum(1 for v in dep_edge_vals if v["complete"]) / len(dep_edge_vals)
        if dep_edge_vals else 0.0
    )

    dup_files = sorted(f for f in required if len(file_to_phases.get(f, [])) > 1)
    extra_existing = sorted(f for f in plan_files - required if (ws / f).exists())
    missing_required = sorted(required - plan_files)

    concepts = hidden.get("invariant_concepts", [])
    inv_text = "\n".join(inv_list)
    matched_concepts: list[str] = []
    missing_concepts: list[str] = []
    for c in concepts:
        if any(re.search(pat, inv_text, re.IGNORECASE) for pat in c["patterns"]):
            matched_concepts.append(c["id"])
        else:
            missing_concepts.append(c["id"])
    concept_coverage = (
        len(matched_concepts) / len(concepts) if concepts else 1.0
    )

    hidden_info = {
        "groups_covered": all(bool(v) for v in group_positions.values()) if group_positions else False,
        "group_positions": group_positions,
        "order_edges": order_edges,
        "dep_edges": dep_edges,
        "order_edge_ratio": round(order_edge_ratio, 4),
        "strict_layer_order_ok": strict_layer_order_ok,
        "weak_layer_order_ok": weak_layer_order_ok,
        "dep_chain_ratio": round(dep_chain_ratio, 4),
        "dep_complete_ratio": round(dep_complete_ratio, 4),
        "explicit_dep_ok": explicit_dep_ok,
        "explicit_dep_complete_ok": explicit_dep_complete_ok,
        "duplicate_file_assignments": dup_files,
        "extra_existing_files": extra_existing,
        "missing_required_files": missing_required,
        "invariant_count": len(inv_list),
        "invariant_concepts_matched": matched_concepts,
        "invariant_concepts_missing": missing_concepts,
        "concept_coverage": round(concept_coverage, 4),
        "goal_word_counts": goal_word_counts,
        "goals_within_10_words": checks["goals_short_ok"],
        "phase_count": len(phases),
        "phase_file_counts": phase_file_counts,
        "max_phase_files_actual": max(phase_file_counts) if phase_file_counts else 0,
        "files_per_phase_ok": checks["files_per_phase_ok"],
    }

    score = sum(w for k, w in WEIGHTS.items() if checks.get(k))
    success = bool(
        checks["parse_ok"] and checks["harness_shape_ok"] and checks["goals_ok"]
        and checks["paths_ok"] and checks["required_files_ok"]
        and checks["deps_ok"] and checks["invariants_ok"]
    )
    strong_success = bool(success and checks["phase_count_ok"] and checks["files_per_phase_ok"])
    complex_success = bool(
        strong_success and strict_layer_order_ok and explicit_dep_ok
        and explicit_dep_complete_ok and not dup_files
    )
    diagnostic_score = round(
        score + 3.0 * order_edge_ratio + 3.0 * dep_chain_ratio
        + 2.0 * dep_complete_ratio + 2.0 * concept_coverage
        + (1.0 if not dup_files else 0.0),
        2,
    )
    return {
        "plan": plan,
        "checks": checks,
        "hidden": hidden_info,
        "harness_ok": bool(checks["parse_ok"] and checks["harness_shape_ok"]),
        "score": score,
        "diagnostic_score": diagnostic_score,
        "success": success,
        "strong_success": strong_success,
        "complex_success": complex_success,
    }


def _native_chat(port: int, messages: list[dict], slots: int, temperature: float,
                 top_p: float | None, top_k: int, seed: int, max_tokens: int,
                 draft_n: int, timeout: float = 1800.0) -> dict:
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
    return {
        "content": content, "reasoning": reasoning,
        "timings": d.get("timings", {}) if isinstance(d, dict) else {},
        "finish_reason": choice.get("finish_reason"),
        "wall_s": round(wall, 3),
        "error": (str(d.get("error"))[:240] if isinstance(d, dict) and d.get("error") else None),
    }


def run_one(port: int, system: str, user_text: str, slot: int, temperature: float,
            top_p: float | None, top_k: int, seed: int, level: dict, ws: Path,
            timeout: float = 1800.0) -> dict:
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
    tool_requests: list[dict] = []
    round_stats: list[dict] = []
    content = ""
    reasoning_all = ""
    error = None
    finish_reason = None
    rounds_used = 0
    base_cap = int(CFG["n_predict"])
    max_cap = int(CFG.get("max_n_predict") or base_cap)
    extend_step = int(CFG.get("extend_step") or 1600)
    extensions: list[dict] = []
    for round_i in range(3):
        cap = base_cap
        while True:
            res = _native_chat(port, messages, slot, temperature, top_p, top_k,
                               seed, cap, int(CFG["draft_n"]), timeout=timeout)
            total_wall += float(res.get("wall_s") or 0.0)
            tm = res.get("timings") or {}
            total_pred += int(tm.get("predicted_n") or 0)
            total_pred_ms += float(tm.get("predicted_ms") or 0.0)
            total_draft += int(tm.get("draft_n") or 0)
            total_accepted += int(tm.get("draft_n_accepted") or 0)
            total_prompt += int(tm.get("prompt_n") or 0)
            # A length-cap stop is a budget artifact, not a planning failure:
            # retry the same request with a larger cap before judging it.
            if (bool(CFG.get("extend_on_length"))
                    and res.get("finish_reason") == "length"
                    and not res.get("error") and cap < max_cap):
                new_cap = min(max_cap, cap + extend_step)
                extensions.append({"round": round_i, "from": cap, "to": new_cap})
                cap = new_cap
                continue
            break
        rounds_used += 1
        content = res.get("content") or ""
        reasoning_all += res.get("reasoning") or ""
        finish_reason = res.get("finish_reason")
        error = res.get("error")
        round_stats.append({
            "round": round_i,
            "max_tokens": cap,
            "wall_s": res.get("wall_s"),
            "predicted_n": int(tm.get("predicted_n") or 0),
            "prompt_n": int(tm.get("prompt_n") or 0),
            "finish_reason": finish_reason,
            "error": error,
            "content_chars": len(content),
            "content_head": content[:160],
        })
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
    ev = evaluate_plan(content, level, ws)
    acc = (total_accepted / total_draft) if total_draft else None
    decode_tps = ((total_pred / (total_pred_ms / 1000.0))
                  if total_pred_ms > 0 and total_pred > 0 else None)
    raw_content = content if len(content) <= 12000 else content[:12000] + "\n...[truncated]"
    return {
        "slot": slot,
        "seed": seed,
        "temperature": temperature,
        "wall_s": round(total_wall, 3),
        "rounds": rounds_used,
        "round_stats": round_stats,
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
        "budget_extensions": extensions,
        "content_head": content[:240],
        "raw_content": raw_content,
        "content_full_chars": len(content),
        "reasoning": reasoning_all[:4000],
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
    diag = [float(c.get("diagnostic_score") or 0.0) for c in cands]
    hidden = [c.get("hidden") or {} for c in cands]
    order_ok = [bool(h.get("strict_layer_order_ok")) for h in hidden]
    dep_ok = [bool(h.get("explicit_dep_ok")) for h in hidden]
    dep_complete = [bool(h.get("explicit_dep_complete_ok")) for h in hidden]
    concept_cov = [float(h.get("concept_coverage") or 0.0) for h in hidden]
    dup_files = [len(h.get("duplicate_file_assignments") or []) for h in hidden]
    phase_counts = [int(h.get("phase_count") or 0) for h in hidden]
    best_idx = max(range(n), key=lambda i: (succ[i], cplx[i], strong[i], diag[i], -i))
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
        "success_count": sum(succ),
        "strong_success_count": sum(strong),
        "complex_success_count": sum(cplx),
        "pass1_success": round(sum(succ) / n, 4),
        "pass1_strong": round(sum(strong) / n, 4),
        "pass1_complex": round(sum(cplx) / n, 4),
        "pass1_order_ok": round(sum(order_ok) / n, 4),
        "pass1_dep_ok": round(sum(dep_ok) / n, 4),
        "pass1_dep_complete": round(sum(dep_complete) / n, 4),
        "mean_concept_coverage": round(statistics.mean(concept_cov), 4),
        "mean_diagnostic_score": round(statistics.mean(diag), 2),
        "mean_phase_count": round(statistics.mean(phase_counts), 2),
        "dup_file_assignments_total": sum(dup_files),
        "best_of_n_oracle_success": any(succ),
        "best_of_n_oracle_complex": any(cplx),
        "best_of_n_selected_success": bool(succ[best_idx]),
        "best_of_n_selected_complex": bool(cplx[best_idx]),
        "best_of_n_selected_idx": best_idx,
        "best_of_n_selected_diagnostic": diag[best_idx],
        "unique_plans": len(sigs),
        "mean_score": round(statistics.mean(scores), 2),
        "mean_predicted_n": round(statistics.mean(
            [int(c.get("predicted_n") or 0) for c in cands]), 1),
        "mean_wall_s": round(statistics.mean(waits), 2) if waits else None,
        "mean_decode_tok_s": round(statistics.mean(decs), 2) if decs else None,
        "mean_tool_requests": round(statistics.mean(
            [int(c.get("tool_requests") or 0) for c in cands]), 2),
        "mean_acceptance": round(statistics.mean([
            float(c["draft_acceptance"]) for c in cands
            if c.get("draft_acceptance") is not None
        ]), 4) if any(c.get("draft_acceptance") is not None for c in cands) else None,
        "error_count": sum(1 for c in cands if c.get("error")),
        "length_cap_count": sum(1 for c in cands if c.get("finish_reason") == "length"),
        "extended_count": sum(1 for c in cands if c.get("budget_extensions")),
    }


def run_variant(name: str, level: dict, ws: Path, prompt_info: dict, result: dict) -> dict:
    model_dir, model_stem, ctx = VARIANTS_MAP[name]
    for key in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(key, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{model_stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{model_stem}-00002-of-00002.gguf")
    lvl = int(level["level"])
    log_base = OUT_DIR / f"level{lvl}_runtime" / name
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / f"level{lvl}_runtime" / f"slots_{name}"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    out = {"variant": name, "ctx": ctx, "status": "starting", "tasks": []}
    result["variants"].append(out)
    save_partial(result)
    try:
        t_start = time.time()
        rt.start()
        load_s = round(time.time() - t_start, 3)
        pid = int(rt.exec_proc.pid)
        out["server_pid"] = pid
        out["load_s"] = load_s
        out["status"] = "running"
        save_partial(result)
        progress({"variant": name, "stage": "loaded", "pid": pid, "load_s": load_s})
        npar = int(os.environ.get("HARNESS_NP", "10"))
        n = max(1, min(int(CFG["n"]), npar - 1))
        template_slot = npar - 1
        branch_slots = list(range(n))
        t_entry: dict = {
            "task": level["id"],
            "prompt_chars": prompt_info["prompt_chars"],
            "greedy": None,
            "batches": [],
        }
        out["tasks"].append(t_entry)
        t0 = time.time()
        prime_msgs = [
            {"role": "system", "content": prompt_info["system_prompt"]},
            {"role": "user", "content": prompt_info["user_text"]},
        ]
        pr = _native_chat(rt.port, prime_msgs, template_slot, 0.0, None, 1, 0,
                          1, int(CFG["draft_n"]), timeout=1800.0)
        ptm = pr.get("timings") or {}
        t_entry["prime"] = {
            "wall_s": round(time.time() - t0, 3),
            "prompt_n": ptm.get("prompt_n"),
            "prompt_per_second": ptm.get("prompt_per_second"),
            "error": pr.get("error"),
        }
        progress({"variant": name, "stage": "prime", **t_entry["prime"]})

        if CFG["greedy"] and budget_left() > 60:
            for s in branch_slots:
                try:
                    ta.slot_action(rt.port, s, "erase", "", timeout=120.0)
                except Exception:
                    pass
            forks = [ta.slot_fork(rt.port, s, template_slot, timeout=600.0)
                     for s in branch_slots]
            t_entry["greedy_fork_ok"] = all(f.get("ok") for f in forks)
            g = run_one(rt.port, prompt_info["system_prompt"], prompt_info["user_text"],
                        branch_slots[0], 0.0, None, 1, 0, level, ws)
            t_entry["greedy"] = g
            save_partial(result)
            progress({
                "variant": name, "stage": "greedy", "task": level["id"],
                "success": g["success"], "complex": g["complex_success"],
                "base_score": g["score"], "diag": g["diagnostic_score"],
                "order_ok": g["hidden"]["strict_layer_order_ok"],
                "dep_ok": g["hidden"]["explicit_dep_ok"],
                "concepts": g["hidden"]["concept_coverage"],
                "predicted_n": g.get("predicted_n"), "wall_s": g.get("wall_s"),
                "decode_tok_s": g.get("decode_tok_s"),
                "finish_reason": g.get("finish_reason"),
            })

        for rep in range(int(CFG["repeats"])):
            if budget_left() < 60:
                break
            for s in branch_slots:
                try:
                    ta.slot_action(rt.port, s, "erase", "", timeout=120.0)
                except Exception:
                    pass
            forks = [ta.slot_fork(rt.port, s, template_slot, timeout=600.0)
                     for s in branch_slots]
            seeds = [1000 + rep * 10 + i for i in range(n)]
            t_b = time.time()

            def worker(i: int) -> dict:
                return run_one(
                    rt.port, prompt_info["system_prompt"], prompt_info["user_text"],
                    branch_slots[i], float(CFG["temperature"]), float(CFG["top_p"]),
                    int(CFG["top_k"]), seeds[i], level, ws,
                )

            with ThreadPoolExecutor(max_workers=n) as ex:
                cands = list(ex.map(worker, range(n)))
            for i, c in enumerate(cands):
                c["candidate"] = i
            summary = summarize_candidates(cands)
            batch = {
                "rep": rep,
                "temperature": CFG["temperature"],
                "top_p": CFG["top_p"],
                "top_k": CFG["top_k"],
                "fork_ok": all(f.get("ok") for f in forks),
                "wall_s": round(time.time() - t_b, 2),
                "candidates": cands,
                "summary": summary,
            }
            t_entry["batches"].append(batch)
            save_partial(result)
            progress({
                "variant": name, "stage": "batch", "task": level["id"], "rep": rep,
                "wall_s": batch["wall_s"], "summary": summary,
            })
        all_cands = []
        if t_entry.get("greedy"):
            g2 = dict(t_entry["greedy"])
            g2["candidate"] = "greedy"
            all_cands.append(g2)
        for b in t_entry["batches"]:
            all_cands.extend(b["candidates"])
        out["all_summary"] = summarize_candidates(all_cands)
        out["status"] = "done"
        out["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"variant": name, "stage": "variant_done",
                  "elapsed_s": out["elapsed_s"], "summary": out["all_summary"]})
    except Exception as exc:
        out["status"] = "error"
        out["error"] = str(exc)[:400]
        out["traceback"] = traceback.format_exc()[-1600:]
        save_partial(result)
        progress({"variant": name, "stage": "error", "error": out["error"]})
    finally:
        try:
            rt.stop()
        except Exception as exc:
            out["stop_error"] = str(exc)[:200]
        save_partial(result)
    return out


def build_prompt(level: dict, ws: Path) -> dict:
    spec = "\n".join(level.get("spec") or [])
    manifest = ta.module_manifest(ws)
    if level.get("show_files", True):
        files_list = "\n".join(f"- {f}" for f in level.get("required_files", []))
        files_block = (
            "FILES (task-required; include all, plus other existing modules from "
            "the manifest when needed):\n" + files_list
        )
    else:
        files_block = (
            "FILES: include every file path named in the task above, plus other "
            "existing modules from the manifest when the task requires cross-file changes."
        )
    # Deliberately no task_phases_text(): the phase structure is hidden rubric.
    user_text = f"TASK:\n{spec}\n\n{manifest}{files_block}".strip()
    system_prompt = ta.PLAN_PHASES_SYS.strip()
    prompt = (system_prompt + "\n\n" + user_text + "\n\n{").strip()
    return {
        "system_prompt": system_prompt,
        "user_text": user_text,
        "prompt": prompt,
        "prompt_chars": len(prompt),
    }


def main(argv: list[str] | None = None) -> int:
    global CFG, OUT_PATH, PROGRESS_PATH, START_TIME
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--variants", default="xxs_131k,xxs_96k,xs_96k,xs_65k")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--greedy", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--n-predict", type=int, default=3600)
    ap.add_argument("--extend-on-length", type=int, default=1,
                    help="retry a length-capped candidate with a larger cap")
    ap.add_argument("--max-n-predict", type=int, default=8192)
    ap.add_argument("--extend-step", type=int, default=1600)
    ap.add_argument("--draft-n", type=int, default=6)
    ap.add_argument("--budget-s", type=float, default=1500.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.level not in level_data.LEVELS:
        raise SystemExit(f"unknown level {args.level}; have {sorted(level_data.LEVELS)}")
    level = level_data.LEVELS[args.level]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    variants = [v for v in variants if v in VARIANTS_MAP]
    if not variants:
        raise SystemExit("no valid variants requested")

    CFG = {
        "level": args.level, "variants": variants, "n": max(1, args.n),
        "repeats": max(0, args.repeats), "greedy": bool(args.greedy),
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
        "n_predict": args.n_predict, "draft_n": args.draft_n,
        "extend_on_length": bool(args.extend_on_length),
        "max_n_predict": max(args.n_predict, args.max_n_predict),
        "extend_step": max(1, args.extend_step),
        "budget_s": args.budget_s, "tag": args.tag,
    }
    lvl = int(level["level"])
    suffix = f"_{args.tag}" if args.tag else ""
    OUT_PATH = Path(args.out) if args.out else (OUT_DIR / f"level{lvl}_result{suffix}.json")
    PROGRESS_PATH = OUT_DIR / f"level{lvl}_progress{suffix}.jsonl"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("{}", encoding="utf-8")
    PROGRESS_PATH.write_text("", encoding="utf-8")
    START_TIME = time.time()

    ws = (ROOT.parent / level["repo"]).resolve()
    if not ws.exists():
        raise SystemExit(f"workspace missing: {ws}")
    prompt_info = build_prompt(level, ws)
    result = {
        "started_at": time.time(),
        "level": lvl,
        "task_id": level["id"],
        "title": level.get("title"),
        "repo": level["repo"],
        "workspace": str(ws),
        "budget_s": args.budget_s,
        "variants_requested": variants,
        "n_best": CFG["n"],
        "repeats": CFG["repeats"],
        "greedy": CFG["greedy"],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "n_predict": args.n_predict,
        "draft_n": args.draft_n,
        "show_files": bool(level.get("show_files", True)),
        "prompt_meta": {
            "prompt_chars": prompt_info["prompt_chars"],
            "system_chars": len(prompt_info["system_prompt"]),
            "user_chars": len(prompt_info["user_text"]),
            "required_files": len(level["required_files"]),
            "spec_bullets": len(level["spec"]),
            "prompt_head": prompt_info["prompt"][:1200],
        },
        "level_data": level,
        "variants": [],
    }
    save_partial(result)
    progress({
        "stage": "start", "level": lvl, "task": level["id"],
        "prompt_chars": prompt_info["prompt_chars"],
        "required_files": len(level["required_files"]),
        "spec_bullets": len(level["spec"]),
        "variants": variants, "budget_s": args.budget_s,
    })
    try:
        for name in variants:
            if budget_left() < 120:
                result.setdefault("budget_skipped_variants", []).append(name)
                save_partial(result)
                break
            run_variant(name, level, ws, prompt_info, result)
    finally:
        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"stage": "all_done", "elapsed_s": result["elapsed_s"]})
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
