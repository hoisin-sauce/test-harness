"""Benchmark real harness act prompts across tasks/phases with effectiveness checks.

Uses the harness prompt builders (EXECUTOR_SYS + build_common_context +
phase_contract_text + live_files_for_phase) for all phases of LS1, LS2 and LS3,
runs 3 concurrent branch slots per phase on each quant/context variant, and
validates the edit replies by applying them to a scratch workspace copy,
syntax-checking changed files, and running the task's visible tests.

Outputs:
  buildchain/quant_harness_prompt_bench/result.json
  buildchain/quant_harness_prompt_bench/progress.jsonl
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
TOOLS = ROOT / "tools"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"

OUT_DIR = BUILDCHAIN / "quant_harness_prompt_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result.json"
PROGRESS_PATH = OUT_DIR / "progress.jsonl"
RUNTIME_BASE = OUT_DIR / "runtime"
RUNTIME_BASE.mkdir(parents=True, exist_ok=True)

BUDGET_S = float(os.environ.get("HPB_BUDGET_S", "1800"))
N_ACT = int(os.environ.get("HPB_ACT_N", "1400"))
K_BRANCH = int(os.environ.get("HPB_K", "3"))
DRAFT_N = int(os.environ.get("HPB_DRAFT_N", "6"))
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
    "HARNESS_EXEC_PORT": "8092",
    "HARNESS_SERVER_ARGS": (
        "-lv 4 --ctx-checkpoints 0 --spec-draft-type-k q8_0 "
        "--spec-draft-type-v q5_1 --spec-draft-n-ubatch 64"
    ),
})

sys.path.insert(0, str(TOOLS))
import longscope_task as lt  # noqa: E402
import longscope_twoagent as ta  # noqa: E402

_PS_SAMPLE = r"""
$pid_ = [int]$env:PROBE_PID
$proc = @()
try { $proc = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like "pid_${pid_}_*" } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$shared = @()
try { $shared = (Get-Counter '\GPU Process Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like "pid_${pid_}_*" } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$adapter = @()
try { $adapter = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like 'luid_*' } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$ashared = @()
try { $ashared = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like 'luid_*' } | ForEach-Object { [int64]$_.CookedValue } } catch {}
$out = @{
  ws_mb = if ($p) { [math]::Round($p.WorkingSet64/1MB,1) } else { $null }
  private_mb = if ($p) { [math]::Round($p.PrivateMemorySize64/1MB,1) } else { $null }
  proc_dedicated_mb = [math]::Round((($proc | Measure-Object -Sum).Sum)/1MB,1)
  proc_shared_mb = [math]::Round((($shared | Measure-Object -Sum).Sum)/1MB,1)
  adapter_dedicated_mb = [math]::Round((($adapter | Measure-Object -Sum).Sum)/1MB,1)
  adapter_shared_mb = [math]::Round((($ashared | Measure-Object -Sum).Sum)/1MB,1)
}
$out | ConvertTo-Json -Compress
"""


def ps_sample(pid: int, timeout: float = 30.0) -> dict:
    env = dict(os.environ)
    env["PROBE_PID"] = str(int(pid))
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", _PS_SAMPLE],
                           capture_output=True, text=True, timeout=timeout, env=env)
        if r.returncode != 0 or not r.stdout.strip():
            return {"error": (r.stderr or r.stdout or "no output")[:200]}
        return json.loads(r.stdout.strip())
    except Exception as exc:
        return {"error": str(exc)[:200]}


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


def _copy_ws(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        ".venv", "__pycache__", ".pytest_cache", ".hypothesis", "cache"),
        dirs_exist_ok=True)


def visible_files_for(task_id: str) -> list[tuple[Path, str]]:
    vdir = BUILDCHAIN / "longscope" / task_id / "visible"
    out = []
    for p in sorted(vdir.rglob("*.py")):
        rel = p.relative_to(vdir).as_posix().replace("/", "_")
        out.append((p, f"tests/test_ls_{vdir.name}_{rel}"))
    return out


def validate_and_apply_act(reply: dict, ws: Path, ph: dict, task: dict,
                           visible_files: list[tuple[Path, str]]) -> dict:
    raw = reply.get("content") or ""
    obj = ta._json_dict(raw)
    edits = ta._edits_from_reply(raw)
    template_echoes = []
    bad_paths = []
    valid_edits = []
    allowed = {str(x).replace("\\", "/") for x in
               (list(ph.get("files") or []) + list(task.get("required_files") or []))}
    for e in edits:
        if not isinstance(e, dict):
            continue
        why = ta.is_template_echo_edit(e)
        if why:
            template_echoes.append(why)
            continue
        rel = str(e.get("path") or "").replace("\\", "/").lstrip("/")
        if rel and (ws / rel).exists():
            valid_edits.append(e)
        else:
            bad_paths.append(rel)
    out = {
        "parsed_edits": len(edits),
        "valid_applicable_edits": len(valid_edits),
        "expected_file_hit": any(
            str(e.get("path") or "").replace("\\", "/") in allowed
            for e in edits if isinstance(e, dict)),
        "has_edits_key": isinstance(obj, dict) and "edits" in obj,
        "template_echoes": template_echoes[:4],
        "bad_paths": bad_paths[:4],
        "applied": 0,
        "rejected": 0,
        "syntax_errors": [],
        "visible_test_exit": None,
        "visible_test_tail": "",
        "visible_test_passed": 0,
    }
    if edits:
        tmp_root = Path(tempfile.mkdtemp(prefix="hpb-act-", dir=str(OUT_DIR)))
        tmp = tmp_root / "ws"
        try:
            _copy_ws(ws, tmp)
            for src, rel_dst in visible_files:
                if src.exists():
                    dst = tmp / rel_dst
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            applied, rejected = ta.apply_edits(tmp, edits, stop_on_reject=False, max_edits=24)
            out["applied"] = len(applied)
            out["rejected"] = len(rejected)
            changed = sorted({str(x).replace("\\", "/") for x in applied})
            for rel in changed:
                p = tmp / rel
                if p.suffix == ".py" and p.exists():
                    try:
                        ast.parse(p.read_text(encoding="utf-8", errors="replace"))
                    except Exception as exc:
                        out["syntax_errors"].append(f"{rel}: {exc}"[:160])
            if out["applied"] and visible_files and lt.DEFAULT_PY.exists():
                test_rels = [rel_dst for _, rel_dst in visible_files if (tmp / rel_dst).exists()]
                if test_rels:
                    try:
                        proc = subprocess.run(
                            [str(lt.DEFAULT_PY), "-m", "pytest", *test_rels, "-q", "--tb=no",
                             "-p", "no:cacheprovider"],
                            cwd=str(tmp), capture_output=True, text=True, timeout=90)
                        out["visible_test_exit"] = proc.returncode
                        tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
                        out["visible_test_tail"] = " | ".join(tail[-3:])[:240]
                        m = re.search(r"(\d+) passed", out["visible_test_tail"])
                        out["visible_test_passed"] = int(m.group(1)) if m else 0
                    except Exception as exc:
                        out["visible_test_tail"] = f"test error: {exc}"[:200]
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    return out


def build_suite() -> list[dict]:
    suite = []
    for task_id in ("ls1", "ls2", "ls3"):
        task = dict(lt.load_task(task_id))
        base_ws = ROOT.parent / (task.get("repo") or "whack-26")
        visible_files = visible_files_for(task_id)
        ws = Path(tempfile.mkdtemp(prefix=f"ws_{task_id}_", dir=str(OUT_DIR)))
        _copy_ws(base_ws, ws)
        for src, rel_dst in visible_files:
            if src.exists():
                dst = ws / rel_dst
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        task["visible_test_paths"] = [rel_dst for _, rel_dst in visible_files]
        spec = "\n".join(task.get("spec") or [])
        phases = sorted(task.get("phases") or [], key=lambda p: int(p.get("id", 0)))
        planned = {"phases": phases}
        for ph in phases:
            common = ta.build_common_context(ws, task, spec, planned, phase=ph)
            base = common + f"PHASE {ph.get('id')}: {ph.get('goal')}\n"
            contract = ta.phase_contract_text(ws, task, ph)
            live = ta.live_files_for_phase(ws, ph, task)
            dirs = (
                f"- Implement the phase goal in the target files: {ph.get('goal')}. "
                "Preserve existing public signatures and keep visible tests passing."
            )
            act_msg = (base + f"\nDIRECTIVES:\n{dirs}\n\n{contract}" +
                       (("\n\n" + live) if live else "") + "\n\nJSON:")
            act_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + act_msg.strip() + "\n\n{").strip()
            prime_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + common).strip()
            suite.append({
                "task": task_id,
                "phase": ph.get("id"),
                "goal": ph.get("goal"),
                "ws": str(ws),
                "task_obj": task,
                "phase_obj": ph,
                "visible_files": visible_files,
                "prime_prompt": prime_prompt,
                "act_prompt": act_prompt,
                "prompt_chars": len(act_prompt),
            })
    return suite


def run_prompt_for_variant(port: int, item: dict, pid: int, result_entry: dict,
                           result: dict, variant: str) -> dict:
    npar = int(os.environ.get("HARNESS_NP", "10"))
    k = max(1, min(K_BRANCH, npar))
    template_slot = npar - 1
    branch_slots = list(range(k))
    ws = Path(item["ws"])
    task = item["task_obj"]
    ph = item["phase_obj"]
    visible_files = item["visible_files"]

    # Prime the shared harness common context into the template slot.
    t0 = time.time()
    pr = ta._post(port, item["prime_prompt"], 0, timeout=1800.0, slot=template_slot)
    ptm = pr.get("timings") or {}
    prime_info = {
        "wall_s": round(time.time() - t0, 3),
        "prompt_n": ptm.get("prompt_n"),
        "prompt_per_second": ptm.get("prompt_per_second"),
        "error": pr.get("error"),
    }
    for s in branch_slots:
        try:
            ta.slot_action(port, s, "erase", "", timeout=120.0)
        except Exception:
            pass
    forks = [ta.slot_fork(port, s, template_slot, timeout=600.0) for s in branch_slots]
    broker = ta.RequestBroker(port, max_batch=k, window_ms=8.0)
    ta.register_request_broker(port, broker)
    t_round = time.time()
    try:
        def do_branch(i: int) -> dict:
            slot = branch_slots[i]
            t_b = time.time()
            reply = ta._post(port, item["act_prompt"], N_ACT, timeout=1800.0,
                             draft_n=DRAFT_N, slot=slot)
            tm = reply.get("timings") or {}
            val = validate_and_apply_act(reply, ws, ph, task, visible_files)
            pred_n = tm.get("predicted_n")
            pred_ms = tm.get("predicted_ms")
            draft_n = tm.get("draft_n")
            draft_acc = tm.get("draft_n_accepted")
            acc = (float(draft_acc) / float(draft_n)) if draft_n else None
            return {
                "branch": i,
                "slot": slot,
                "elapsed_s": round(time.time() - t_b, 2),
                "prompt_n": tm.get("prompt_n"),
                "predicted_n": pred_n,
                "predicted_ms": pred_ms,
                "predicted_per_second": tm.get("predicted_per_second"),
                "prompt_per_second": tm.get("prompt_per_second"),
                "draft_n": draft_n,
                "draft_n_accepted": draft_acc,
                "draft_acceptance": round(acc, 4) if acc is not None else None,
                "error": reply.get("error"),
                "content_head": (reply.get("content") or "")[:240],
                **val,
            }
        with ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(do_branch, range(k)))
    finally:
        ta.unregister_request_broker(port)
        broker.close()

    total_pred = sum(int(r.get("predicted_n") or 0) for r in rows)
    max_wall_s = max((float(r.get("elapsed_s") or 0.0) for r in rows), default=0.0)
    decode_s = []
    dec_rates = []
    pre_rates = []
    accs = []
    for r in rows:
        try:
            pn = float(r.get("predicted_n") or 0)
            pps = float(r.get("predicted_per_second") or 0)
            if pn > 0 and pps > 0:
                decode_s.append(pn / pps)
                dec_rates.append(pps)
        except (TypeError, ValueError):
            pass
        if r.get("prompt_per_second"):
            pre_rates.append(float(r["prompt_per_second"]))
        if r.get("draft_acceptance") is not None:
            accs.append(float(r["draft_acceptance"]))
    max_decode_s = max(decode_s) if decode_s else 0.0
    summary = {
        "rows": len(rows),
        "valid_edit_rows": sum(1 for r in rows if r["valid_applicable_edits"] > 0),
        "expected_file_rows": sum(1 for r in rows if r["expected_file_hit"]),
        "has_edits_key_rows": sum(1 for r in rows if r["has_edits_key"]),
        "template_echo_rows": sum(1 for r in rows if r["template_echoes"]),
        "bad_path_rows": sum(1 for r in rows if r["bad_paths"]),
        "applied_edits": sum(int(r["applied"]) for r in rows),
        "rejected_edits": sum(int(r["rejected"]) for r in rows),
        "syntax_error_rows": sum(1 for r in rows if r["syntax_errors"]),
        "visible_test_pass_rows": sum(1 for r in rows if r["visible_test_exit"] == 0),
        "visible_test_run_rows": sum(1 for r in rows if r["visible_test_exit"] is not None),
        "visible_test_passed_total": sum(int(r.get("visible_test_passed") or 0) for r in rows),
        "total_predicted_n": total_pred,
        "mean_decode_tok_s": round(statistics.mean(dec_rates), 2) if dec_rates else None,
        "aggregate_decode_tok_s": round(total_pred / max_wall_s, 2) if max_wall_s else None,
        "pure_decode_agg_tok_s": round(total_pred / max_decode_s, 2) if max_decode_s else None,
        "mean_prompt_tok_s": round(statistics.mean(pre_rates), 2) if pre_rates else None,
        "mean_acceptance": round(statistics.mean(accs), 4) if accs else None,
        "max_branch_wall_s": round(max_wall_s, 2),
    }
    arm = {
        "task": item["task"],
        "phase": item["phase"],
        "goal": item["goal"],
        "prompt_chars": item["prompt_chars"],
        "n_act": N_ACT,
        "branches": k,
        "prime": prime_info,
        "fork_ok": [bool(f.get("ok")) for f in forks],
        "wall_s": round(time.time() - t_round, 2),
        "rows": rows,
        "summary": summary,
    }
    result_entry.setdefault("prompts", []).append(arm)
    result_entry["after_prompt_ps"] = ps_sample(pid)
    save_partial(result)
    progress({
        "variant": variant,
        "stage": "prompt",
        "task": item["task"],
        "phase": item["phase"],
        "goal": item["goal"],
        "prime_n": prime_info.get("prompt_n"),
        "summary": summary,
    })
    return arm


def run_variant(name: str, model_dir: str, model_stem: str, ctx: int,
                suite: list[dict], result: dict) -> dict:
    for key in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(key, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{model_stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{model_stem}-00002-of-00002.gguf")
    log_base = RUNTIME_BASE / name
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / f"slots_{name}"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "variant": name,
        "ctx": ctx,
        "model_dir": model_dir,
        "status": "starting",
        "prompts": [],
    }
    result["variants"].append(out)
    save_partial(result)
    try:
        rt.start()
        pid = int(rt.exec_proc.pid)
        out["server_pid"] = pid
        out["after_load_ps"] = ps_sample(pid)
        out["status"] = "running"
        save_partial(result)
        progress({"variant": name, "stage": "loaded", "after_load_ps": out["after_load_ps"]})
        for item in suite:
            if budget_left() < 90:
                out.setdefault("budget_skipped", []).append(f"{item['task']}:p{item['phase']}")
                break
            try:
                run_prompt_for_variant(rt.port, item, pid, out, result, name)
            except Exception as exc:
                err = {"task": item["task"], "phase": item["phase"],
                       "error": str(exc)[:300]}
                out.setdefault("prompt_errors", []).append(err)
                save_partial(result)
                progress({"variant": name, "stage": "prompt_error", **err})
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
    variants = [
        ("xxs_131k", "UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 131072),
        ("xxs_96k", "UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 98304),
        ("xs_96k", "UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 98304),
        ("xs_65k", "UD-IQ2_XS", "Qwen4-35B-A3B-UD-IQ2_XS", 65536),
    ]
    suite = build_suite()
    result: dict = {
        "started_at": time.time(),
        "budget_s": BUDGET_S,
        "n_act": N_ACT,
        "branches": K_BRANCH,
        "draft_n": DRAFT_N,
        "suite": [{"task": x["task"], "phase": x["phase"], "goal": x["goal"],
                   "prompt_chars": x["prompt_chars"]} for x in suite],
        "variants": [],
    }
    PROGRESS_PATH.write_text("", encoding="utf-8")
    save_partial(result)
    try:
        for name, model_dir, model_stem, ctx in variants:
            if budget_left() < 120:
                result.setdefault("budget_skipped_variants", []).append(name)
                save_partial(result)
                break
            run_variant(name, model_dir, model_stem, ctx, suite, result)
    finally:
        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"stage": "all_done", "elapsed_s": result["elapsed_s"]})
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
