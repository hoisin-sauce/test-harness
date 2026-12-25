"""Analyze saved e2e results and agent logs for failure points / no-output turns.

Usage: python tools/analyze_run_records.py [--out PATH]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import longscope_twoagent as ta  # noqa: E402


def _reason_cat(why: str) -> str:
    w = str(why or "").lower()
    if "template echo" in w:
        return "template_echo"
    if "whole_file content too large" in w:
        return "whole_file_too_large"
    if "no-op" in w:
        return "noop"
    if "duplicate def" in w or "duplicate definition" in w:
        return "duplicate_def"
    if "syntax" in w:
        return "syntax"
    if "find occurs" in w or "empty find" in w:
        return "find0"
    if "bad path" in w or "path" in w and "missing" in w:
        return "bad_path"
    if "matches 0 definitions" in w or "missing" in w:
        return "missing_symbol"
    if "evaluator test file is immutable" in w:
        return "locked_path"
    return ta.classify_rejection(why)


def _first_json_shape(text: str) -> dict:
    t = (text or "").strip()
    i = t.find("{")
    if i < 0:
        return {"json": False, "tail": 0}
    try:
        obj, end = json.JSONDecoder().raw_decode(t[i:])
    except Exception:
        return {"json": False, "tail": len(t)}
    tail = t[i + end:].strip()
    return {"json": True, "tail": len(tail),
            "template_only": bool(ta._is_template_only_edits(obj))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "run_failure_analysis.json"))
    args = ap.parse_args()

    result_files = []
    for d in sorted((ROOT / "buildchain").iterdir()):
        if not d.is_dir():
            continue
        if not (d.name.startswith("all_tasks_e2e_test_")
                or d.name.endswith("_e2e_bench")):
            continue
        for p in sorted(d.glob("*.json")):
            if p.name == "summary.json":
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict) and ("outcome" in data or "two_agent" in data):
                result_files.append((p, data))

    outcome_counts = collections.Counter()
    results = []
    reject_cats = collections.Counter()
    stage_stats = collections.defaultdict(lambda: {
        "calls": 0, "capped": 0, "applied": 0, "rejected": 0,
        "empty": 0, "template_rejects": 0})
    failure_points = collections.Counter()
    for p, d in result_files:
        outcome = d.get("outcome") or "unknown"
        outcome_counts[outcome] += 1
        ta_obj = d.get("two_agent") or {}
        calls = ta_obj.get("calls") or []
        file_rej = collections.Counter()
        for c in calls:
            if not isinstance(c, dict):
                continue
            stage = str(c.get("stage") or "")
            base_stage = stage.split("-")[0] if stage else "other"
            # keep useful stage family names
            if "repair" in stage:
                fam = "final_repair" if stage.startswith("repair") else "phase_repair"
            elif "edits" in stage:
                fam = "phase_edits"
            elif "agent test" in stage or "tests" in stage:
                fam = "agent_tests"
            elif "survey" in stage:
                fam = "survey"
            elif "plan" in stage or "directive" in stage:
                fam = "planner"
            elif "self-review" in stage:
                fam = "self_review"
            else:
                fam = base_stage or "other"
            st = stage_stats[fam]
            st["calls"] += 1
            pred = c.get("predicted_n")
            if isinstance(pred, (int, float)) and pred >= 2400:
                st["capped"] += 1
            raw = c.get("raw")
            if isinstance(raw, str) and not raw.strip():
                st["empty"] += 1
            ap = c.get("applied") or []
            rj = c.get("rejected") or []
            if ap:
                st["applied"] += len(ap)
            if rj:
                st["rejected"] += len(rj)
            for r in rj:
                why = str((r or {}).get("why") or "")
                cat = _reason_cat(why)
                reject_cats[cat] += 1
                file_rej[cat] += 1
                if cat == "template_echo":
                    st["template_rejects"] += 1
        gates = d.get("gates") or {}
        vis = (gates.get("visible") or {}).get("exit") if isinstance(gates, dict) else None
        hid = (gates.get("hidden") or {}).get("exit") if isinstance(gates, dict) else None
        oracle_ok = ((d.get("oracle") or {}).get("final") or {}).get("ok") \
            if isinstance(d.get("oracle"), dict) else None
        if vis not in (None, 0):
            failure_points["final_visible_gate"] += 1
        if hid not in (None, 0):
            failure_points["final_hidden_gate"] += 1
        if oracle_ok is False:
            failure_points["oracle_final"] += 1
        if d.get("unresolved_phase"):
            failure_points["unresolved_phase"] += 1
        if d.get("max_wall_exceeded"):
            failure_points["max_wall"] += 1
        if d.get("model_error"):
            failure_points["model_error"] += 1
        for pg in d.get("phase_gates") or []:
            if isinstance(pg, dict) and pg.get("exit", 0) not in (0, None):
                failure_points["phase_gate"] += 1
        results.append({
            "file": str(p.relative_to(ROOT)), "task": d.get("task"),
            "outcome": outcome, "ok": d.get("ok"),
            "elapsed_s": d.get("elapsed_s"),
            "visible_exit": vis, "hidden_exit": hid, "oracle_ok": oracle_ok,
            "unresolved_phase": bool(d.get("unresolved_phase")),
            "max_wall_exceeded": bool(d.get("max_wall_exceeded")),
            "model_error": d.get("model_error"),
            "calls": len(calls),
            "rejected_categories": dict(file_rej),
        })

    # Agent-log model turn analysis
    logs = sorted((ROOT / "buildchain").glob("**/*.agent_log.jsonl"))
    turn = collections.Counter()
    turn_by_stage = collections.defaultdict(collections.Counter)
    samples = {"template_only": [], "capped_no_json": [], "empty": [],
               "tool_only": []}
    for p in logs:
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            if not isinstance(e, dict) or e.get("kind") != "thought":
                continue
            title = str(e.get("title") or "")
            if not title.endswith("— output"):
                continue
            text = str(e.get("text") or "")
            if text == "(empty output)":
                text = ""
            data = e.get("data") or {}
            timings = data.get("timings") if isinstance(data, dict) else {}
            pred = (timings or {}).get("predicted_n") if isinstance(timings, dict) else None
            stage = title[:-len("— output")].strip()
            turn["model_turns"] += 1
            st = turn_by_stage[stage]
            st["turns"] += 1
            if not text.strip():
                turn["empty_output"] += 1
                st["empty_output"] += 1
                if len(samples["empty"]) < 10:
                    samples["empty"].append({"log": str(p.relative_to(ROOT)),
                                             "title": title, "stage": stage})
                continue
            capped = isinstance(pred, (int, float)) and pred >= 2400
            if capped:
                turn["capped"] += 1
                st["capped"] += 1
            shape = _first_json_shape(text)
            if shape["json"]:
                turn["json_first_object"] += 1
                if shape["tail"] > 0:
                    turn["json_with_trailing_text"] += 1
                    st["trailing_text"] += 1
                if shape.get("template_only"):
                    turn["template_only"] += 1
                    st["template_only"] += 1
                    if len(samples["template_only"]) < 12:
                        samples["template_only"].append({
                            "log": str(p.relative_to(ROOT)), "title": title,
                            "stage": stage, "predicted_n": pred,
                            "text_chars": len(text),
                            "first_obj_end": len(text) - shape["tail"]})
            else:
                turn["no_json_first_object"] += 1
                st["no_json"] += 1
                if capped and len(samples["capped_no_json"]) < 12:
                    samples["capped_no_json"].append({
                        "log": str(p.relative_to(ROOT)), "title": title,
                        "stage": stage, "predicted_n": pred,
                        "text_chars": len(text),
                        "head": text[:160].replace("\n", " ")})
            obj = ta.json_obj(text)
            if isinstance(obj, dict) and any(k in obj for k in (
                    "read", "docs", "grep", "find_symbol", "read_range")) \
                    and "edits" not in obj:
                turn["tool_request_only"] += 1
                st["tool_request_only"] += 1
                if len(samples["tool_only"]) < 10:
                    samples["tool_only"].append({
                        "log": str(p.relative_to(ROOT)), "title": title,
                        "stage": stage, "keys": sorted(obj.keys())})

    report = {
        "result_files": results,
        "outcome_counts": dict(outcome_counts),
        "failure_points": dict(failure_points),
        "rejection_categories": dict(reject_cats),
        "stage_call_stats": {k: dict(v) for k, v in sorted(stage_stats.items())},
        "agent_log_model_turns": dict(turn),
        "agent_log_stage_stats": {k: dict(v) for k, v in sorted(turn_by_stage.items())},
        "samples": samples,
        "logs_scanned": len(logs),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "outcome_counts", "failure_points", "rejection_categories",
        "agent_log_model_turns")}, indent=1))
    print("\nTop stage call stats:")
    for k, v in sorted(report["stage_call_stats"].items(),
                       key=lambda kv: -kv[1]["calls"])[:12]:
        print(f"  {k:18s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
