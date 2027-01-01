"""Benchmark remaining invariant-plan features on the local model.

Features:
- thinking/selective-thinking reasoning budgets (live generation)
- selective blind test-audit/revision (controlled replay of frozen tests)

Run through gpuq only, e.g.:
  gpuq run --env FEATURE_MODES=thinking,audit --name invariant-plan-features -- \
      python buildchain/bench_invariant_plan_features.py

Environment: FEATURE_MODES (default thinking,audit), FEATURE_STREAMS (default
7, capped by server -np and KV context reserve), FEATURE_OUT_DIR.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
for _p in (str(ROOT), str(TOOLS), str(BUILDCHAIN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import design_contract as dc
import design_heldout_bench as dh
import design_heldout_live_run as lr
import invariant_tests as it
import longscope_twoagent as ta
from harness.design import test_audit as test_audit_mod
from harness.invariant.support import static_recovery as static_recovery_mod

PORT = int(os.environ.get("FEATURE_PORT", "8146"))
STAMP = time.strftime("%Y%m%d-%H%M%S")
OUT_DIR = Path(os.environ.get("FEATURE_OUT_DIR") or
               (BUILDCHAIN / "design_heldout_runs" / f"plan-features-{STAMP}"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODES = [x.strip() for x in os.environ.get(
    "FEATURE_MODES", "thinking,audit").split(",") if x.strip()]

env_args = lr.build_parser().parse_args(["--features", "all"])
os.environ.update(lr.build_harness_env(env_args))
os.environ.setdefault("HARNESS_CHAT_MODEL", "local-model")
os.environ["DESIGN_HELDOUT_INVARIANT_FEATURES"] = "all"
os.environ["DESIGN_HELDOUT_TEST_AUDIT"] = "0"  # controlled explicitly per mode
os.environ["DESIGN_HELDOUT_GENERATION_RETRIES"] = "0"
os.environ["DESIGN_HELDOUT_INVARIANT_RECOVERY"] = "static"
os.environ["DESIGN_HELDOUT_STATIC_RECOVERY_ROUNDS"] = "2"
os.environ["DESIGN_HELDOUT_RECOVERY_FRESH_FALLBACK"] = "1"
os.environ["DESIGN_HELDOUT_EVALUATE_EXHAUSTED_RECOVERY"] = "0"
os.environ["INVARIANT_RESUME"] = "1"


def write_summary(result: dict) -> Path:
    result["updated"] = time.strftime("%Y%m%d-%H%M%S")
    path = OUT_DIR / "summary.json"
    path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return path


def _metrics_from_run(run_root: Path, report: dict, wall: float) -> dict:
    predicted = prompt = reasoning = cont = rec = 0
    gt_path = run_root / "generated_tests.json"
    if gt_path.is_file():
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        for _iid, rec_obj in (gt.get("generated") or {}).items():
            if not isinstance(rec_obj, dict):
                continue
            attempts = ((rec_obj.get("static_recovery") or {}).get("attempts")
                        or [])
            if attempts:
                rec += max(0, len(attempts) - 1)
                for att in attempts:
                    predicted += int(att.get("predicted_n") or 0)
                    prompt += int(att.get("prompt_n") or 0)
                    reasoning += int(att.get("reasoning_chars") or 0)
                    cont += int(att.get("continuation_turns") or 0)
            else:
                predicted += int(rec_obj.get("predicted_n") or 0)
                prompt += int(rec_obj.get("prompt_n") or 0)
                reasoning += int(rec_obj.get("reasoning_chars") or 0)
                cont += int(rec_obj.get("continuation_turns") or 0)
    ex = report.get("execution") or {}
    return {
        "wall_s": round(wall, 2),
        "pass": bool(report.get("pass")),
        "strict_pass": bool(report.get("strict_pass")),
        "early_abort": report.get("early_abort"),
        "failure_class": report.get("failure_class"),
        "verdict": ex.get("verdict"),
        "baseline_ok": ex.get("baseline_ok"),
        "mutation_score": ex.get("mutation_score"),
        "predicted_n": predicted,
        "prompt_n": prompt,
        "reasoning_chars": reasoning,
        "recovery_attempts": rec,
        "continuation_turns": cont,
    }


def _summarize(rows: list[dict]) -> dict:
    n = len(rows)
    scores = [r["mutation_score"] for r in rows
              if isinstance(r.get("mutation_score"), (int, float))]
    return {
        "n": n,
        "pass": sum(1 for r in rows if r.get("pass")),
        "strict_pass": sum(1 for r in rows if r.get("strict_pass")),
        "baseline_ok": sum(1 for r in rows if r.get("baseline_ok")),
        "early_abort": sum(1 for r in rows if r.get("early_abort")),
        "mean_mutation_score": round(sum(scores) / len(scores), 3)
        if scores else None,
        "wall_s": round(sum(float(r.get("wall_s") or 0) for r in rows), 2),
        "mean_wall_s": round(sum(float(r.get("wall_s") or 0)
                                 for r in rows) / n, 2) if n else None,
        "predicted_n": sum(int(r.get("predicted_n") or 0) for r in rows),
        "reasoning_chars": sum(int(r.get("reasoning_chars") or 0)
                               for r in rows),
        "recovery_attempts": sum(int(r.get("recovery_attempts") or 0)
                                 for r in rows),
    }


THINK_VARIANTS = {
    "off": {"thinking": False, "budget": 1600},
    "on_300": {"thinking": True, "budget": 300},
    "on_600": {"thinking": True, "budget": 600},
    "on_1000": {"thinking": True, "budget": 1000},
    "on_1600": {"thinking": True, "budget": 1600},
    "recovery_1600": {"thinking": "recovery", "budget": 1600},
}


def run_thinking(rt, result: dict, streams: int) -> None:
    names = [x.strip() for x in os.environ.get(
        "THINK_VARIANTS", "off,on_300,on_600,on_1000,on_1600,recovery_1600"
    ).split(",") if x.strip()]
    case_ids = [x.strip() for x in os.environ.get(
        "THINK_CASES", "H1_recent_window,H3_slugify,H20_parse_cents"
    ).split(",") if x.strip()]
    if not case_ids or case_ids == ["all"]:
        cases = list(dh.discover_cases())
    else:
        cases = dh._select_cases(dh.discover_cases(), ",".join(case_ids))
    out = {"config": {"streams": streams, "cases": [c["id"] for c in cases],
                      "variants": names},
           "variants": {}}
    result["thinking"] = out
    for name in names:
        spec = THINK_VARIANTS.get(name)
        if spec is None:
            raise ValueError(f"unknown thinking variant {name!r}")
        rows = [None] * len(cases)
        tasks = {}
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=streams) as ex:
            for idx, case in enumerate(cases):
                run_root = OUT_DIR / "thinking" / name / case["id"]
                run_root.mkdir(parents=True, exist_ok=True)

                def work(idx=idx, case=case, run_root=run_root, spec=spec):
                    start = time.time()
                    chat = dh.make_live_test_chat(
                        rt.port, thinking=spec["thinking"], resume=True,
                        reasoning_budget=spec["budget"])
                    report = dh.run_case(
                        case,
                        planner_fn=dh.make_fake_planner(
                            case, include_visible_tests=False),
                        test_chat_fn=chat,
                        mode="autonomous", evaluation_mode="blind",
                        run_root=run_root, fail_fast=False)
                    wall = time.time() - start
                    report["bench_wall_s"] = round(wall, 2)
                    (run_root / "report.json").write_text(
                        json.dumps(report, indent=1, default=str),
                        encoding="utf-8")
                    row = _metrics_from_run(run_root, report, wall)
                    row["case"] = case["id"]
                    return idx, row

                fut = ex.submit(work)
                tasks[fut] = idx
            for fut in as_completed(tasks):
                idx, row = fut.result()
                rows[idx] = row
                out["variants"].setdefault(name, [])
                out["variants"][name] = [r for r in rows if r is not None]
                write_summary(result)
                print("THINK", name, row["case"], json.dumps(row), flush=True)
        out.setdefault("variant_wall_s", {})[name] = round(time.time() - t0, 2)
        out.setdefault("summary", {})[name] = _summarize(
            [r for r in rows if r is not None])
        write_summary(result)
        print("THINK_SUMMARY", name, json.dumps(out["summary"][name]),
              flush=True)


AUDIT_TARGETS_DEFAULT = (
    "baseline:H1_recent_window,"
    "baseline:H5_window_limiter,"
    "baseline:H11_split_evenly,"
    "resume_only:H3_slugify,"
    "resume_only:H10_luhn_valid,"
    "resume_only:H14_ledger_totals"
)


def _validation_summary(vres: dict) -> dict:
    cov = vres.get("coverage") or {}
    score = vres.get("mutation_score")
    return {
        "verdict": vres.get("verdict"),
        "baseline_ok": bool(vres.get("baseline") and
                            vres["baseline"].get("failed") == 0 and
                            vres["baseline"].get("total", 0) > 0),
        "mutation_score": score,
        "strict": isinstance(score, (int, float)) and score == 1.0,
        "valid_mutants": vres.get("valid_mutants"),
        "caught_mutants": vres.get("caught_mutants"),
        "coverage_target_reached": bool(cov.get("target_reached")),
        "n_tests": len(vres.get("tests") or []),
    }


def run_audit(rt, result: dict, streams: int) -> None:
    source_dir = Path(os.environ.get(
        "AUDIT_SOURCE_DIR") or
        (BUILDCHAIN / "design_heldout_runs" /
         "bench-h1-h24-20261229-132821"))
    targets = [x.strip() for x in os.environ.get(
        "AUDIT_TARGETS", AUDIT_TARGETS_DEFAULT).split(",") if x.strip()]
    audit_thinking = os.environ.get("AUDIT_THINKING", "0") != "0"
    cases_by_id = {c["id"]: c for c in dh.discover_cases()}
    rows = [None] * len(targets)
    tasks = {}

    def work(idx, target):
        cfg, cid = target.split(":", 1)
        case = cases_by_id[cid]
        src = source_dir / cfg / cid
        gt = json.loads((src / "generated_tests.json").read_text(encoding="utf-8"))
        report = json.loads((src / "report.json").read_text(encoding="utf-8"))
        pres = json.loads((src / "planner_result.json").read_text(encoding="utf-8"))
        design_obj = pres.get("design") or {}
        contract = dc.normalize_contract(design_obj.get("api_contract") or {})
        invs = dh.it.normalize_invariants(design_obj.get("invariants") or [])
        tests = list(gt.get("combined") or [])
        spec = list(case.get("spec") or [])
        gen_meta = {"per_invariant": gt.get("per_invariant") or []}
        reasons = test_audit_mod.selective_reasons(
            spec, contract, invs, tests, gen_meta)
        run_root = OUT_DIR / "audit" / f"{cfg}_{cid}"
        run_root.mkdir(parents=True, exist_ok=True)
        impl_ws = src / "impl_ws"
        combined_inv = {
            "id": cid,
            "statement": "; ".join(i["statement"] for i in invs)[:2000],
            "target": invs[0].get("target") or case.get("target") or "",
            "covers": sorted({str(c) for i in invs
                              for c in (i.get("covers") or [])}),
            "oracle": "relation",
        }
        rec = {"invariant": combined_inv,
               "generation": {"tests": tests,
                              "mutations": case.get("gold_mutations") or []}}

        def evaluate(tag, use_tests):
            work_root = run_root / f"work_{tag}"
            shutil.rmtree(work_root, ignore_errors=True)
            work_root.mkdir(parents=True, exist_ok=True)
            r = dict(rec)
            r["generation"] = {"tests": use_tests,
                               "mutations": case.get("gold_mutations") or []}
            t0 = time.time()
            vres = it.validate_one(
                r, impl_ws, work_root,
                min_mutation_score=dh.DEFAULT_MIN_MUTATION_SCORE,
                min_valid_mutants=dh.DEFAULT_MIN_VALID_MUTANTS,
                coverage=True)
            elapsed = round(time.time() - t0, 2)
            shutil.rmtree(work_root, ignore_errors=True)
            out = _validation_summary(vres)
            out["eval_wall_s"] = elapsed
            return out

        before = evaluate("before", tests)
        chat = dh.make_live_test_chat(
            rt.port, thinking=audit_thinking, resume=True,
            reasoning_budget=dh.it.invariant_reasoning_budget())
        t_audit = time.time()
        audited, meta = test_audit_mod.run_test_audit(
            chat, spec, contract, invs, tests,
            it.json_obj_lenient, it.ast_problems)
        audit_wall = round(time.time() - t_audit, 2)
        after = evaluate("after", audited)
        (run_root / "audit.json").write_text(
            json.dumps({"before": before, "after": after,
                        "audit": meta, "tests": audited},
                       indent=1, default=str), encoding="utf-8")
        return idx, {
            "config_source": cfg, "case": cid,
            "selection_reasons": reasons,
            "before": before, "after": after,
            "audit_wall_s": audit_wall,
            "audit_called": bool(meta.get("called")),
            "findings": len(meta.get("findings") or []),
            "findings_total": meta.get("findings_total"),
            "patches_applied": len(meta.get("patches_applied") or []),
            "tests_changed": meta.get("tests_changed") or [],
            "delta_pass": (int(after["baseline_ok"] and
                               after["verdict"] == "enforced") -
                           int(before["baseline_ok"] and
                               before["verdict"] == "enforced")),
            "delta_baseline_ok": int(after["baseline_ok"]) -
            int(before["baseline_ok"]),
            "delta_score": (
                (after["mutation_score"] or 0) -
                (before["mutation_score"] or 0)),
        }

    with ThreadPoolExecutor(max_workers=streams) as ex:
        for idx, target in enumerate(targets):
            fut = ex.submit(work, idx, target)
            tasks[fut] = idx
    for fut in as_completed(tasks):
        idx, row = fut.result()
        rows[idx] = row
        print("AUDIT", row["case"], json.dumps(row), flush=True)
    filtered_rows = [r for r in rows if r is not None]
    summary = {
        "targets": len(targets),
        "selected_by_selective": sum(
            1 for r in filtered_rows if r["selection_reasons"]),
        "findings": sum(r["findings"] for r in filtered_rows),
        "patches_applied": sum(r["patches_applied"] for r in filtered_rows),
        "tests_changed": sum(len(r["tests_changed"]) for r in filtered_rows),
        "delta_pass": sum(r["delta_pass"] for r in filtered_rows),
        "delta_baseline_ok": sum(r["delta_baseline_ok"]
                                 for r in filtered_rows),
        "mean_delta_score": round(
            sum(r["delta_score"] for r in filtered_rows) /
            max(1, len(filtered_rows)), 3),
        "before_enforced": sum(
            1 for r in filtered_rows
            if r["before"]["verdict"] == "enforced"
            and r["before"]["baseline_ok"]),
        "after_enforced": sum(
            1 for r in filtered_rows
            if r["after"]["verdict"] == "enforced"
            and r["after"]["baseline_ok"]),
        "audit_wall_total_s": round(
            sum(r["audit_wall_s"] for r in filtered_rows), 2),
        "eval_wall_total_s": round(
            sum(r["before"]["eval_wall_s"] + r["after"]["eval_wall_s"]
                for r in filtered_rows), 2),
    }
    result["audit"] = {"summary": summary, "rows": filtered_rows}
    write_summary(result)
    print("AUDIT_SUMMARY", json.dumps(summary), flush=True)


def main() -> int:
    result = {"modes": MODES, "out_dir": str(OUT_DIR),
              "started": STAMP}
    rt = ta.SharedRuntime.from_env(log=OUT_DIR / "server", port=PORT)
    try:
        t0 = time.time()
        rt.start()
        result["server_start_s"] = round(time.time() - t0, 2)
        requested = int(os.environ.get("FEATURE_STREAMS", "7"))
        caps = dh.resolve_parallel_streams(
            requested, server_np=rt.npar, ctx=rt.ctx,
            unified_kv=os.environ.get("HARNESS_KV_UNIFIED", "1") != "0")
        streams = caps["effective"]
        result["server_np"] = rt.npar
        result["stream_limits"] = caps
        print("SERVER_READY", rt.port, "streams", streams,
              "np", rt.npar, json.dumps(caps), flush=True)
        for mode in MODES:
            if mode == "thinking":
                run_thinking(rt, result, streams)
            elif mode == "audit":
                run_audit(rt, result, streams)
            else:
                raise ValueError(f"unknown mode {mode!r}")
        write_summary(result)
        print("FEATURE_BENCH_DONE", OUT_DIR / "summary.json", flush=True)
    finally:
        try:
            rt.stop()
        except Exception as exc:
            print("STOP_ERROR", exc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
