"""Targeted (non-e2e) benchmarks for reasoning budget and edit-method branching.

Runs a small set of representative model calls on saved workspaces:
  * planner initial plan / planner directives / design D1 reasoning budgets
  * executor repair: raw completion vs reasoning budgets (ls2 metrics, unseen rollover)
  * two-stage edit-method chooser -> applier using a shared cached prefix

Usage: python tools/bench_reasoning_budget.py [--out PATH] [--only LIST]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ.setdefault("HARNESS_CTX", "262144")
os.environ.setdefault("HARNESS_NP", "8")
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
os.environ.setdefault("HARNESS_BLOCK_TABLE", "1")
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "0")
os.environ.setdefault("HARNESS_WARMUP", "0")

import longscope_twoagent as ta  # noqa: E402
import design  # noqa: E402
import longscope_task as lt  # noqa: E402

PY = Path(r"Z:\ivy-harness\research\bench\whack-26\.venv\Scripts\python.exe")
LS2_WS = ROOT / "agent" / "runs" / "lsls2-20261222-065041"
UNSEEN_WS = ROOT / "agent" / "runs" / "lsunseen-ledger-budget-rollover-20261222-082404"


def _timings(r: dict) -> dict:
    t = r.get("timings") if isinstance(r.get("timings"), dict) else {}
    return {k: t.get(k) for k in ("prompt_n", "cache_n", "predicted_n",
                                  "prompt_ms", "predicted_ms", "predicted_per_second")}


def _call(port: int, slot: int, messages: list[dict], n: int, *,
          reasoning: bool) -> dict:
    t0 = time.time()
    if reasoning:
        r = ta.chat_reasoning(port, messages, n, slot=slot)
    else:
        r = ta.chat(port, messages, n, slot=slot)
    t = _timings(r)
    out = {"wall_s": round(time.time() - t0, 2), "error": r.get("error"),
           "timings": t, "content": r.get("content") or "",
           "reasoning_chars": len(r.get("reasoning") or ""),
           "finish_reason": r.get("finish_reason"),
           "truncated": bool((t.get("predicted_n") or 0) >= n)}
    return out


def _top_names(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return set()
    return ta._top_level_names(tree)


def _copy_ws(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        "__pycache__", ".pytest_cache", ".gate-*", "*.pyc"))
    return dst


_LS2_CHECK = r"""
import importlib
m = importlib.import_module("whack26.research.metrics")
assert isinstance(getattr(m, "RETRY_COUNTS", None), dict)
assert callable(getattr(m, "record_retry", None))
assert isinstance(m.retry_counts(), dict)
m.RETRY_COUNTS.clear()
r = importlib.import_module("whack26.research.retry")
r.record_retry("bench_src", 1)
assert m.retry_counts().get("bench_src") == 1
"""


def _check_ls2_metrics(ws: Path) -> bool:
    if not (ws / "whack26" / "research" / "metrics.py").exists():
        return False
    r = subprocess.run([str(PY), "-c", _LS2_CHECK],
                       cwd=str(ws), capture_output=True, text=True, timeout=90)
    return r.returncode == 0


def _check_unseen(ws: Path) -> bool:
    rel = "tests/test_ls_visible_test_unseen_ledger_budget_rollover.py"
    if not (ws / rel).exists():
        return False
    r = subprocess.run([str(PY), "-m", "pytest", "-q", rel],
                       cwd=str(ws), capture_output=True, text=True, timeout=90)
    return r.returncode == 0


def _apply_and_check_from_edits(src_ws: Path, edits: list,
                                check) -> tuple[bool, list, list]:
    if not edits:
        return False, [], []
    tmp_root = Path(tempfile.mkdtemp(prefix="rb-apply-"))
    try:
        ws = _copy_ws(src_ws, tmp_root / "ws")
        applied, rejected = ta.apply_edits(ws, edits, stop_on_reject=False,
                                           max_edits=24, log=False)
        ok = bool(applied) and check(ws)
        return ok, applied, rejected
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _apply_and_check(src_ws: Path, content: str, check) -> tuple[bool, list, list]:
    edits = ta._edits_from_reply(content or "")
    return _apply_and_check_from_edits(src_ws, edits, check)


def _executor_turn(ws: Path, port: int, slot: int, base_user: str, n: int, *,
                   reasoning: bool) -> dict:
    """Run one executor repair turn the way the harness does (with tool reads)."""
    if not reasoning:
        t0 = time.time()
        r = ta.chat_with_reads(ws, port, ta.EXECUTOR_SYS, base_user, n,
                               rounds=2, slot=slot)
        t = _timings(r)
        return {"wall_s": round(time.time() - t0, 2), "error": r.get("error"),
                "timings": t, "content": r.get("content") or "",
                "reasoning_chars": len(r.get("reasoning") or ""),
                "finish_reason": r.get("finish_reason"),
                "truncated": bool((t.get("predicted_n") or 0) >= n),
                "rounds": 1}
    msgs = [{"role": "system", "content": ta.EXECUTOR_SYS},
            {"role": "user", "content": base_user}]
    total_wall = 0.0
    total_reason = 0
    rounds = 0
    last: dict = {}
    last_t: dict = {}
    for ri in range(3):
        t0 = time.time()
        r = ta.chat_reasoning(port, msgs, n, slot=slot)
        total_wall += time.time() - t0
        rounds = ri + 1
        last = r
        last_t = _timings(r)
        total_reason += len(r.get("reasoning") or "")
        obj = ta._json_dict(r.get("content") or "")
        reads = obj.get("read")
        if isinstance(reads, str):
            reads = [reads]
        paths = ([str(x) for x in reads
                  if isinstance(x, str) and x.endswith(".py")][:3]
                 if isinstance(reads, list) else [])
        if not paths:
            break
        tool_text = ta.read_files(ws, paths)
        if not tool_text.strip():
            break
        msgs = msgs + [
            {"role": "assistant", "content": r.get("content") or ""},
            {"role": "user", "content": "TOOL RESULT:\n" + tool_text.strip()
             + "\n\nReply with the JSON edits object now."},
        ]
    return {"wall_s": round(total_wall, 2), "error": last.get("error"),
            "timings": last_t, "content": last.get("content") or "",
            "reasoning_chars": total_reason,
            "finish_reason": last.get("finish_reason"),
            "truncated": bool((last_t.get("predicted_n") or 0) >= n),
            "rounds": rounds}


def _plan_prompt() -> list[dict]:
    task = json.loads((ROOT / "buildchain" / "longscope" / "ls2" / "task.json").read_text(encoding="utf-8"))
    spec = "\n".join(task.get("spec") or [])
    files = sorted(p.relative_to(LS2_WS).as_posix() for p in (LS2_WS / "whack26").rglob("*.py"))
    user = (f"TASK:\n{spec}\n\nFILES:\n" + "\n".join(f"- {f}" for f in files[:40])
            + "\n\nSplit the task into 3-5 ordered phases. Return JSON: "
              '{"phases":[{"id":1,"goal":"...","files":["..."],"depends_on":[]}],'
              '"invariants":["..."]}')
    return [{"role": "system", "content": ta.PLAN_PHASES_SYS},
            {"role": "user", "content": user}]


def _directive_prompt() -> list[dict]:
    task = json.loads((ROOT / "buildchain" / "longscope" / "ls2" / "task.json").read_text(encoding="utf-8"))
    spec = "\n".join(task.get("spec") or [])
    user = (f"TASK:\n{spec}\n\nPHASE 2: Route base.request_with_retries through policy\n\n"
            "EXECUTOR QUESTIONS:\n- none\n\nReturn JSON directives.")
    return [{"role": "system", "content": ta.PLAN_SYS},
            {"role": "user", "content": user}]


def _design_d1_prompt() -> list[dict]:
    task = json.loads((ROOT / "buildchain" / "longscope" / "unseen-tags" / "task.json").read_text(encoding="utf-8"))
    spec = "\n".join(f"{i+1}. {s}" for i, s in enumerate(task.get("spec") or []))
    vis = (ROOT / "buildchain" / "longscope" / "unseen-tags" / "visible" / "test_unseen_tags.py").read_text(encoding="utf-8")
    user = (f"SPEC:\n{spec}\n\nVISIBLE TESTS:\n{vis[:4000]}\n\n"
            "REQUIRED FILES:\nnotes/store.py\nnotes/search.py\n\n"
            "Extract the requirements as JSON.")
    return [{"role": "system", "content": design.REQ_SYS},
            {"role": "user", "content": user}]


def _repair_ls2_prompt() -> tuple[str, str]:
    m = (LS2_WS / "whack26" / "research" / "metrics.py").read_text(encoding="utf-8", errors="replace")
    hint = ("FAILED tests/test_ls_visible_test_ls2_api.py::test_metrics_retry_api_exists\n"
            'assert isinstance(getattr(m, "RETRY_COUNTS", None), dict)\n'
            "AttributeError: module 'whack26.research.metrics' has no attribute "
            "'RETRY_COUNTS'\n"
            "MODULE API CHECK (define these names at module level in the workspace "
            "file; a name imported only inside a function is not a module attribute):\n"
            "- whack26.research.metrics is missing module-level name(s) used by the "
            "failing relation: RETRY_COUNTS\n"
            "- whack26.research.metrics is missing module-level name(s) required by "
            "visible tests: record_retry\n"
            "PRODUCTION RELATIONS: delta relation_metrics_records_retries failed: "
            "expected 2 recorded retries, saw {'openalex': 6, 'websearch': 2}\n")
    common = (f"TASK: Retry policy with per-source overrides.\n\nPHASE 4: Verify 429/5xx retry, "
              f"4xx immediate, zero retries.\n\nFAILURE:\n{hint}\n"
              f"CURRENT whack26/research/metrics.py:\n{m[:6000]}\n")
    user = common + "\nApply the fix. Return ONE JSON object with edits."
    return common, user


def _repair_unseen_prompt() -> tuple[str, str]:
    b = (UNSEEN_WS / "ledger" / "budgets.py").read_text(encoding="utf-8", errors="replace")
    hint = ("FAILED tests/test_ls_visible_test_unseen_ledger_budget_rollover.py::"
            "test_rollover_adds_previous_unspent: assert row['rollover_cents'] == 4000 "
            "but got 0; expected 4000 (January budget limit 10000, spent 6000; "
            "February budget limit 5000).\n")
    common = (f"TASK: Budget rollover.\n\nPHASE 2: compute rollover-aware budget status.\n\n"
              f"FAILURE:\n{hint}\nCURRENT ledger/budgets.py:\n{b[:6000]}\n")
    user = common + "\nApply the fix. Return ONE JSON object with edits."
    return common, user


def _first_json_obj(text: str):
    raw = text if isinstance(text, str) else ""
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        depth = 0
        in_str = False
        esc = False
        for j in range(i, len(raw)):
            c = raw[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(raw[i:j + 1])
                        except Exception:
                            break
    return None


def _parse_method(content: str) -> tuple[str, str, bool]:
    obj = ta.json_obj(content)
    if not isinstance(obj, dict):
        obj = _first_json_obj(content)
    if not isinstance(obj, dict):
        obj = ta.json_obj_lenient(content)
    if not isinstance(obj, dict):
        return "", "", False
    method = str(obj.get("method") or "").strip()
    directions = str(obj.get("directions") or "").strip()
    ok = method in ("symbol_replace", "find_replace", "whole_file") and bool(directions)
    return method, directions, ok


_METHOD_SCHEMAS = {
    "symbol_replace": {
        "fields": ("symbol", "replace"),
        "schema": '{"edits":[{"path":"TARGET","symbol":"<Class.method or function>",'
                  '"replace":"<complete corrected code>"}]}',
    },
    "find_replace": {
        "fields": ("find", "replace"),
        "schema": '{"edits":[{"path":"TARGET","find":"<exact current text>",'
                  '"replace":"<replacement text>"}]}',
    },
    "whole_file": {
        "fields": ("content",),
        "schema": '{"edits":[{"path":"TARGET","content":"<complete new file content>"}]}',
    },
}


def _method_violations(edits: list, method: str) -> list[str]:
    """Return why edits do not adhere to the chosen edit method."""
    if method not in _METHOD_SCHEMAS:
        return [f"unknown method {method!r}"]
    fields = _METHOD_SCHEMAS[method]["fields"]
    out: list[str] = []
    if not edits:
        return ["no edits parsed"]
    for idx, e in enumerate(edits):
        if not isinstance(e, dict):
            out.append(f"edit[{idx}]: not an object")
            continue
        if ta.is_template_echo_edit(e):
            out.append(f"edit[{idx}]: template echo")
            continue
        if not isinstance(e.get("path"), str) or not e.get("path", "").strip():
            out.append(f"edit[{idx}]: missing path")
            continue
        missing = [k for k in fields
                   if not isinstance(e.get(k), str) or not e.get(k, "").strip()]
        if missing:
            out.append(f"edit[{idx}]: method {method} requires {missing}")
            continue
        extra = []
        if method == "symbol_replace":
            extra = [k for k in ("find", "content", "whole_file", "file_content")
                     if e.get(k) not in (None, "")]
        elif method == "find_replace":
            extra = [k for k in ("symbol", "content", "whole_file", "file_content",
                                 "line_start", "line_end", "new_method")
                     if e.get(k) not in (None, "")]
        elif method == "whole_file":
            extra = [k for k in ("symbol", "find", "line_start", "line_end",
                                 "new_method")
                     if e.get(k) not in (None, "")]
        if extra:
            out.append(f"edit[{idx}]: method {method} forbids {extra}")
    return out


def _applier_turn(ws: Path, port: int, slot: int, common: str, target: str,
                  method: str, directions: str, n: int = 3000,
                  retries: int = 1) -> dict:
    """Run the applier with method-specific schema enforcement + one retry."""
    schema = _METHOD_SCHEMAS.get(method, _METHOD_SCHEMAS["symbol_replace"])
    fields = ", ".join(schema["fields"])
    suffix = (
        f"\nDirections from the method chooser: method={method}; "
        f"directions={directions}\n"
        f"You MUST use edit method {method}: each edit object needs {fields}. "
        f"Apply the change to {target}. Return ONE JSON object exactly of this shape:\n"
        + schema["schema"].replace("TARGET", target)
        + "\nUse real repo paths and real code; do not copy template placeholders or "
          "use other edit fields. JSON:"
    )
    user = common + suffix
    calls = []
    total_wall = 0.0
    all_edits: list = []
    violations: list[str] = []
    final_content = ""
    final_timings: dict = {}
    for attempt in range(retries + 1):
        r = _executor_turn(ws, port, slot, user, n, reasoning=False)
        total_wall += float(r.get("wall_s") or 0.0)
        edits = ta._edits_from_reply(r.get("content") or "")
        viol = _method_violations(edits, method)
        calls.append({
            "attempt": attempt, "wall_s": r.get("wall_s"),
            "timings": r.get("timings"), "truncated": r.get("truncated"),
            "edit_count": len(edits), "violations": viol,
            "content": (r.get("content") or "")[:1200],
        })
        final_content = r.get("content") or ""
        final_timings = r.get("timings") or {}
        all_edits = edits
        violations = viol
        if edits and not viol:
            break
        if attempt < retries:
            why = "; ".join(viol[:4]) or "no usable JSON edits"
            user = (common + suffix
                    + f"\n\nYour previous reply was rejected because: {why}\n"
                    "Return only the JSON object using the required method fields.")
    adherent = [e for e in all_edits if isinstance(e, dict)
                and not _method_violations([e], method)]
    return {
        "method": method, "schema_fields": list(schema["fields"]),
        "wall_s": round(total_wall, 2), "timings": final_timings,
        "calls": calls, "edits": all_edits, "adherent_edits": adherent,
        "violations": violations,
        "adherent": bool(adherent) and not violations,
        "content": final_content[:2000],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "reasoning_budget_bench.json"))
    ap.add_argument("--only", default="",
                    help="comma list: planner,executor_ls2,executor_unseen,edit (default all)")
    ap.add_argument("--force-methods", action="store_true",
                    help="in edit runs, also force find_replace and whole_file appliers")
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    def want(name: str) -> bool:
        return not only or name in only
    log_dir = ROOT / "buildchain" / "reasoning_bench_runtime"
    log_dir.mkdir(parents=True, exist_ok=True)
    rt = ta.SharedRuntime.from_env(log=log_dir)
    rt.start()
    lease = rt.pool.acquire()
    slot = lease.slot
    port = rt.port
    results: dict = {"port": port, "slot": slot, "budgets": {}, "edit_method": {}}
    try:
        # --- reasoning budget: planner plan / directives / design D1 ---
        if want("planner"):
            for name, msgs, base_n, validate in (
                ("planner_plan", _plan_prompt(), 1800, lambda c: _valid_plan(c)),
                ("planner_directives", _directive_prompt(), 700, lambda c: _valid_directives(c)),
                ("design_d1", _design_d1_prompt(), 1200, lambda c: _valid_d1(c)),
            ):
                rows = []
                for extra in (0, 1600, 4096):
                    r = _call(port, slot, msgs, base_n + extra, reasoning=True)
                    rows.append({"extra": extra, "valid": bool(validate(r["content"])),
                                 "wall_s": r["wall_s"], "reasoning_chars": r["reasoning_chars"],
                                 "timings": r["timings"], "finish_reason": r["finish_reason"],
                                 "truncated": r["truncated"],
                                 "error": r["error"], "content_head": r["content"][:200]})
                results["budgets"][name] = rows

        # --- reasoning budget: executor repair (raw vs reasoning) ---
        for name, (common, base_user), src_ws, check, flag in (
            ("executor_repair_ls2", _repair_ls2_prompt(), LS2_WS, _check_ls2_metrics, "executor_ls2"),
            ("executor_repair_unseen", _repair_unseen_prompt(), UNSEEN_WS, _check_unseen, "executor_unseen"),
        ):
            if not want(flag):
                continue
            rows = []
            configs = [("raw", False, 0, 3000), ("reasoning_0", True, 0, 3000),
                       ("reasoning_1600", True, 1600, 3000),
                       ("reasoning_4096", True, 4096, 3000)]
            for label, reasoning, extra, base_n in configs:
                n = base_n + extra
                r = _executor_turn(src_ws, port, slot, base_user, n, reasoning=reasoning)
                ok, applied, rejected = _apply_and_check(src_ws, r["content"], check)
                rows.append({"config": label, "n_predict": n, "ok": ok,
                             "wall_s": r["wall_s"], "rounds": r["rounds"],
                             "reasoning_chars": r["reasoning_chars"],
                             "timings": r["timings"], "truncated": r["truncated"],
                             "applied": applied, "rejected": rejected,
                             "error": r["error"], "finish_reason": r["finish_reason"],
                             "content": r["content"][:2000]})
            results["budgets"][name] = rows

        # --- edit-method chooser -> applier with shared cached prefix ---
        if want("edit"):
            for name, (common, base_user), src_ws, check, target in (
                ("ls2_metrics", _repair_ls2_prompt(), LS2_WS, _check_ls2_metrics,
                 "whack26/research/metrics.py"),
                ("unseen_rollover", _repair_unseen_prompt(), UNSEEN_WS, _check_unseen,
                 "ledger/budgets.py"),
            ):
                sysmsg = [{"role": "system", "content": ta.EXECUTOR_SYS}]
                # baseline single-call direct edit (same raw chat_with_reads path)
                rb = _executor_turn(src_ws, port, slot, base_user, 3000, reasoning=False)
                ok_b, ap_b, rj_b = _apply_and_check(src_ws, rb["content"], check)
                # chooser: same common prefix, suffix asks for method + directions
                chooser_user = common + ("\nChoose the best edit method for this fix from: "
                                         "symbol_replace, find_replace, whole_file. Give only concise "
                                         'directions. Return JSON: {"method":"...","directions":"..."}')
                rc = _call(port, slot, sysmsg + [{"role": "user", "content": chooser_user}],
                           900, reasoning=False)
                method, directions, chooser_ok = _parse_method(rc["content"])
                # applier: SAME common prefix, replace suffix with only the chooser's directions
                # (enforces the chosen method schema; one compact retry if non-adherent)
                chosen = method if chooser_ok else "symbol_replace"
                ra = _applier_turn(src_ws, port, slot, common, target, chosen,
                                   directions, n=3000, retries=1)
                ok_raw, ap_raw, rj_raw = _apply_and_check(src_ws, ra["content"], check)
                # enforce: apply only edits that adhere to the chosen method
                ok_a, ap_a, rj_a = _apply_and_check_from_edits(
                    src_ws, ra["adherent_edits"], check)
                rec = {
                    "baseline": {"ok": ok_b, "wall_s": rb["wall_s"], "timings": rb["timings"],
                                 "truncated": rb["truncated"], "applied": ap_b,
                                 "rejected": rj_b, "content": rb["content"][:2000]},
                    "chooser": {"ok": chooser_ok, "method": method,
                                "directions": directions[:500], "wall_s": rc["wall_s"],
                                "timings": rc["timings"], "truncated": rc["truncated"],
                                "content": rc["content"][:2000]},
                    "applier": {"ok": ok_a, "ok_unfiltered": ok_raw,
                                "method": chosen, "adherent": ra["adherent"],
                                "adherent_count": len(ra["adherent_edits"]),
                                "edit_count": len(ra["edits"]),
                                "violations": ra["violations"],
                                "wall_s": ra["wall_s"], "timings": ra["timings"],
                                "calls": ra["calls"],
                                "applied": ap_a, "rejected": rj_a,
                                "applied_unfiltered": ap_raw,
                                "rejected_unfiltered": rj_raw,
                                "content": ra["content"]},
                    "two_stage_total_wall_s": round(rc["wall_s"] + ra["wall_s"], 2),
                }
                if args.force_methods:
                    forced = {}
                    for fm in ("find_replace", "whole_file"):
                        rf = _applier_turn(src_ws, port, slot, common, target, fm,
                                           directions, n=3000, retries=1)
                        ok_f, ap_f, rj_f = _apply_and_check_from_edits(
                            src_ws, rf["adherent_edits"], check)
                        forced[fm] = {
                            "ok": ok_f, "adherent": rf["adherent"],
                            "adherent_count": len(rf["adherent_edits"]),
                            "edit_count": len(rf["edits"]),
                            "violations": rf["violations"],
                            "wall_s": rf["wall_s"], "timings": rf["timings"],
                            "calls": rf["calls"], "applied": ap_f,
                            "rejected": rj_f, "content": rf["content"],
                        }
                    rec["forced_methods"] = forced
                results["edit_method"][name] = rec
    finally:
        lease.release()
        rt.stop()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return 0


def _valid_plan(content: str) -> bool:
    obj = ta.json_obj_lenient(content)
    if not isinstance(obj, dict):
        return False
    phases = obj.get("phases")
    return (isinstance(phases, list) and len(phases) >= 3
            and all(isinstance(p, dict) and p.get("id") is not None
                    and p.get("goal") and isinstance(p.get("files", []), list)
                    for p in phases))


def _valid_directives(content: str) -> bool:
    obj = ta.json_obj(content)
    return (isinstance(obj, dict) and isinstance(obj.get("directives"), list)
            and 0 < len(obj["directives"]) <= 6)


def _valid_d1(content: str) -> bool:
    obj = design._parse_lenient(content)
    if not isinstance(obj, dict):
        return False
    reqs = obj.get("requirements")
    return (isinstance(reqs, list) and bool(reqs)
            and all(isinstance(r, dict) and r.get("id") and r.get("text") for r in reqs))


if __name__ == "__main__":
    raise SystemExit(main())
