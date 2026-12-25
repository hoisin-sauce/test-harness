"""Durability/effectiveness probe on actual harness prompts (ls3 phases).

Uses EXECUTOR_SYS + build_common_context + real phase headers/contracts/live
files, primes the shared base into a template slot, forks K branch slots, and
runs survey + edit turns concurrently.  Validates JSON structure, edit schema,
path validity, and absence of template-echo edits.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
sys.path.insert(0, str(ROOT / "tools"))

os.environ.setdefault("HARNESS_EXE", str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ["HARNESS_PROFILE"] = "throughput"
os.environ["HARNESS_KV_UNIFIED"] = "1"
os.environ["HARNESS_MTP"] = "1"
os.environ["HARNESS_DRAFT_N"] = "6"
os.environ["HARNESS_BACKEND_SAMPLING"] = "0"
os.environ["HARNESS_REQUEST_QUEUE"] = "0"
os.environ["HARNESS_CTX"] = os.environ.get("AGG_CTX", "131072")
os.environ["HARNESS_NP"] = os.environ.get("AGG_NP", "10")
os.environ["HARNESS_KV"] = "q8_0"
os.environ["HARNESS_CTK"] = "q8_0"
os.environ["HARNESS_CTV"] = os.environ.get("AGG_CTV", "q5_1")
os.environ["HARNESS_BLOCK_TABLE"] = "0"
os.environ["GGML_KVC_ATTN"] = os.environ.get("AGG_KVC", "1")
os.environ["LLAMA_RADIX_TAIL_CKPT"] = "0"
os.environ.pop("LLAMA_KV_BLOCK_TABLE", None)

import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402


def parse_survey(reply):
    obj = ta._json_dict(reply.get("content") or "")
    unk = obj.get("unknowns") if isinstance(obj, dict) else None
    ok = isinstance(obj, dict) and isinstance(unk, (list, tuple))
    return ok, {"ok": ok, "unknowns": unk if isinstance(unk, list) else None,
                "has_json": bool(obj)}


def validate_act(reply, ws, ph, task):
    raw = reply.get("content") or ""
    obj = ta._json_dict(raw)
    edits = ta._edits_from_reply(raw)
    echo = []
    bad_paths = []
    allowed = {str(x).replace("\\", "/") for x in
               (list(ph.get("files") or []) + list(task.get("required_files") or []))}
    valid_edits = []
    for e in edits:
        if not isinstance(e, dict):
            continue
        why = ta.is_template_echo_edit(e)
        if why:
            echo.append(why)
            continue
        rel = str(e.get("path") or "").replace("\\", "/").lstrip("/")
        if rel and (ws / rel).exists():
            valid_edits.append(e)
        else:
            bad_paths.append(rel)
    return {
        "parsed_edits": len(edits),
        "valid_applicable_edits": len(valid_edits),
        "template_echoes": echo[:3],
        "bad_paths": bad_paths[:3],
        "expected_file_hit": any(str(e.get("path") or "").replace("\\", "/") in allowed
                                 for e in edits if isinstance(e, dict)),
        "has_edits_key": isinstance(obj, dict) and "edits" in obj,
    }


def main():
    task_id = os.environ.get("AGG_TASK", "ls3")
    k = int(os.environ.get("AGG_K", "3"))
    rounds = int(os.environ.get("AGG_ROUNDS", "2"))
    phases_n = int(os.environ.get("AGG_PHASES", "3"))
    draft = int(os.environ.get("AGG_DRAFT", "6"))
    n_survey = int(os.environ.get("AGG_SURVEY_N", "400"))
    n_act = int(os.environ.get("AGG_ACT_N", "1400"))
    out_name = os.environ.get("AGG_OUT", f"harness_prompt_probe_{task_id}_ctx{os.environ['HARNESS_CTX']}_kvc{os.environ['GGML_KVC_ATTN']}.json")
    out_path = BUILDCHAIN / "agents_aggregate_probe" / out_name
    log = BUILDCHAIN / "agents_aggregate_probe" / f"server_{out_path.stem}"

    task = lt.load_task(task_id)
    ws = ROOT.parent / "whack-26"
    spec = "\n".join(task.get("spec") or [])
    phases = sorted(task.get("phases") or [], key=lambda p: int(p.get("id", 0)))[:phases_n]
    planned = {"phases": phases}

    rt = ta.SharedRuntime.from_env(log=log)
    res = {"task": task_id, "ctx": rt.ctx, "kvc": os.environ["GGML_KVC_ATTN"],
           "ctv": os.environ["HARNESS_CTV"], "draft": draft, "k": k,
           "rounds": rounds, "phases": [], "errors": []}
    t_all = time.time()
    try:
        rt.start()
        template_slot = rt.npar - 1
        branch_slots = list(range(k))
        for ph in phases:
            t_build = time.time()
            common = ta.build_common_context(ws, task, spec, planned, phase=ph)
            base = common + f"PHASE {ph.get('id')}: {ph.get('goal')}\n"
            contract = ta.phase_contract_text(ws, task, ph)
            live = ta.live_files_for_phase(ws, ph, task)
            dirs = "- Implement the phase goal in the target files; preserve existing public signatures and keep visible tests passing."
            survey_user = base + "\nSURVEY: what do you need to know? JSON:"
            survey_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + survey_user.strip() + "\n\n{").strip()
            act_msg = (base + f"\nDIRECTIVES:\n{dirs}\n\n{contract}" +
                       (("\n\n" + live) if live else "") + "\n\nJSON:")
            act_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + act_msg.strip() + "\n\n{").strip()
            prime_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + common).strip()
            ph_out = {"phase": ph.get("id"), "goal": ph.get("goal"),
                      "context_build_s": round(time.time() - t_build, 3),
                      "common_chars": len(common), "live_chars": len(live),
                      "prime": None, "rounds": []}

            # prime template slot with the exact harness cached base
            t0 = time.time()
            pr = ta._post(rt.port, prime_prompt, 0, timeout=1800.0, slot=template_slot)
            ptm = pr.get("timings") or {}
            ph_out["prime"] = {"wall_s": round(time.time() - t0, 3),
                               "prompt_n": ptm.get("prompt_n"),
                               "prompt_ms": ptm.get("prompt_ms"),
                               "error": pr.get("error")}
            for rnd in range(rounds):
                for s in branch_slots:
                    try:
                        ta.slot_action(rt.port, s, "erase", "", timeout=120.0)
                    except Exception:
                        pass
                forks = [ta.slot_fork(rt.port, s, template_slot, timeout=600.0) for s in branch_slots]
                broker = ta.RequestBroker(rt.port, max_batch=k, window_ms=8.0)
                ta.register_request_broker(rt.port, broker)
                try:
                    def do_branch(i):
                        slot = branch_slots[i]
                        t_s = time.time()
                        rs = ta._post(rt.port, survey_prompt, n_survey, timeout=1800.0,
                                      draft_n=draft, slot=slot)
                        st = rs.get("timings") or {}
                        sv_ok, sv_info = parse_survey(rs)
                        t_a = time.time()
                        ra = ta._post(rt.port, act_prompt, n_act, timeout=1800.0,
                                      draft_n=draft, slot=slot)
                        at = ra.get("timings") or {}
                        act_info = validate_act(ra, ws, ph, task)
                        survey_content = rs.get("content") or ""
                        act_content = ra.get("content") or ""
                        return {
                            "branch": i, "slot": slot,
                            "survey_s": round(time.time() - t_s, 2),
                            "survey_ok": sv_ok, "survey": sv_info,
                            "survey_raw": survey_content[:240],
                            "survey_sha": hashlib.sha256(survey_content.encode("utf-8")).hexdigest(),
                            "survey_content": survey_content,
                            "survey_prompt_n": st.get("prompt_n"),
                            "survey_pred_n": st.get("predicted_n"),
                            "survey_err": rs.get("error"),
                            "act_s": round(time.time() - t_a, 2),
                            "act": act_info,
                            "act_raw": act_content[:320],
                            "act_sha": hashlib.sha256(act_content.encode("utf-8")).hexdigest(),
                            "act_content": act_content,
                            "act_prompt_n": at.get("prompt_n"),
                            "act_pred_n": at.get("predicted_n"),
                            "act_rate": at.get("predicted_per_second"),
                            "act_err": ra.get("error"),
                        }
                    with ThreadPoolExecutor(max_workers=k) as ex:
                        rows = list(ex.map(do_branch, range(k)))
                finally:
                    ta.unregister_request_broker(rt.port)
                    broker.close()
                ph_out["rounds"].append({"round": rnd, "fork_ok": [f.get("ok") for f in forks], "rows": rows})
                print("HARNESS_PROMPT", json.dumps({
                    "phase": ph.get("id"), "round": rnd,
                    "prime_n": ph_out["prime"]["prompt_n"],
                    "rows": [{"b": r["branch"], "survey_ok": r["survey_ok"],
                              "edits": r["act"]["valid_applicable_edits"],
                              "parsed": r["act"]["parsed_edits"],
                              "hit": r["act"]["expected_file_hit"],
                              "echo": len(r["act"]["template_echoes"]),
                              "bad_paths": len(r["act"]["bad_paths"]),
                              "s_err": r["survey_err"], "a_err": r["act_err"],
                              "s_pn": r["survey_prompt_n"], "a_pn": r["act_prompt_n"],
                              "a_rate": r["act_rate"]} for r in rows]}), flush=True)
            res["phases"].append(ph_out)
        res["wall_s"] = round(time.time() - t_all, 2)
        # aggregate summary
        all_rows = [r for p in res["phases"] for rd in p["rounds"] for r in rd["rows"]]
        res["summary"] = {
            "requests": len(all_rows),
            "survey_ok": sum(1 for r in all_rows if r["survey_ok"]),
            "act_valid": sum(1 for r in all_rows if r["act"]["valid_applicable_edits"] > 0),
            "act_expected_file": sum(1 for r in all_rows if r["act"]["expected_file_hit"]),
            "template_echo_rows": sum(1 for r in all_rows if r["act"]["template_echoes"]),
            "bad_path_rows": sum(1 for r in all_rows if r["act"]["bad_paths"]),
            "errors": sum(1 for r in all_rows if r.get("survey_err") or r.get("act_err")),
        }
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("SUMMARY", json.dumps(res["summary"]), "wall", res["wall_s"], flush=True)
        print("WROTE", out_path, flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
