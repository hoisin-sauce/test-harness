"""Functional benchmark for Qwen4 quant variants (real harness + real-code QA).

Avoids the degenerate repeated-prefix synthetic prompt used by earlier
throughput sweeps.  Runs two quality-checked benchmark suites per model:

1. Actual LS3 harness act prompts (phase 1 and phase 2) on 3 concurrent branch
   slots: checks JSON edit replies, expected target file, template echoes, bad
   paths, applies edits to a scratch workspace, syntax-checks changed files and
   runs the real visible LS3 API tests.
2. Real repository code Q&A over actual whack-26 source files: four distinct
   short-answer questions on a shared cached prefix, exact answer checks, no
   prompt echo; also measures prefix reuse and decode throughput.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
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

os.environ["HARNESS_EXE"] = str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe")
os.environ["HARNESS_PROFILE"] = "throughput"
os.environ["HARNESS_KV_UNIFIED"] = "1"
os.environ["HARNESS_CTX"] = os.environ.get("QBENCH_CTX", "131072")
os.environ["HARNESS_NP"] = os.environ.get("QBENCH_NP", "10")
os.environ["HARNESS_KV"] = "q8_0"
os.environ["HARNESS_CTK"] = "q8_0"
os.environ["HARNESS_CTV"] = "q5_1"
os.environ["HARNESS_MTP"] = "1"
os.environ["HARNESS_DRAFT_N"] = os.environ.get("QBENCH_DRAFT", "6")
os.environ["HARNESS_BACKEND_SAMPLING"] = "0"
os.environ["HARNESS_REQUEST_QUEUE"] = "1"
os.environ["HARNESS_BLOCK_TABLE"] = "0"
os.environ["HARNESS_LIVE_EVICT_PAGES"] = "0"
os.environ["GGML_KVC_ATTN"] = "1"
os.environ["HARNESS_EXEC_PORT"] = "8091"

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


VARIANTS = {
    "iq2_xxs": (
        MODEL_ROOT / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        MODEL_ROOT / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
    ),
    "iq2_xs": (
        MODEL_ROOT / "UD-IQ2_XS" / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        MODEL_ROOT / "UD-IQ2_XS" / "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf",
    ),
    "iq2_s": (
        MODEL_ROOT / "UD-IQ2_S" / "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        MODEL_ROOT / "UD-IQ2_S" / "Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf",
    ),
}

QA_QUESTIONS = [
    ("cache_table", "Which SQLite table stores cached API responses in "
                    "whack26/research/cache.py? Reply with only the table name.", "api_cache"),
    ("pipeline_top_k", "What is the exact integer value of RESEARCH_TOP_K in "
                       "whack26/research/pipeline.py? Reply with only the number.", "20"),
    ("cache_key_fn", "Which function in whack26/research/cache.py builds a stable cache key "
                     "from dataset_id, source, query and params? Reply with only the function name.", "cache_key"),
    ("base_ua", "What is the name of the user-agent constant defined in "
                "whack26/research/base.py? Reply with only the constant name.", "DEFAULT_USER_AGENT"),
]

QA_FILES = [
    "whack26/research/cache.py",
    "whack26/research/pipeline.py",
    "whack26/research/base.py",
    "whack26/research/catalog.py",
]


def _copy_ws(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        ".venv", "__pycache__", ".pytest_cache", ".hypothesis", "cache"))


def validate_and_apply_act(reply: dict, ws: Path, ph: dict, task: dict,
                           visible_src: Path | None) -> dict:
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
    }
    if edits:
        tmp_root = Path(tempfile.mkdtemp(prefix="qbench-act-", dir=str(ws.parent)))
        tmp = tmp_root / "ws"
        try:
            _copy_ws(ws, tmp)
            if visible_src and visible_src.exists():
                (tmp / "tests").mkdir(exist_ok=True)
                shutil.copy2(visible_src, tmp / "tests" / "test_ls_visible_test_ls3_api.py")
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
            if out["applied"] and lt.DEFAULT_PY.exists():
                try:
                    proc = subprocess.run(
                        [str(lt.DEFAULT_PY), "-m", "pytest",
                         "tests/test_ls_visible_test_ls3_api.py", "-q", "--tb=no",
                         "-p", "no:cacheprovider"],
                        cwd=str(tmp), capture_output=True, text=True, timeout=90)
                    out["visible_test_exit"] = proc.returncode
                    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
                    out["visible_test_tail"] = " | ".join(tail[-3:])[:240]
                    import re as _re
                    m = _re.search(r"(\d+) passed", out["visible_test_tail"])
                    out["visible_test_passed"] = int(m.group(1)) if m else 0
                except Exception as exc:
                    out["visible_test_tail"] = f"test error: {exc}"[:200]
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    return out


def run_harness_act_bench(port: int, ws: Path, task: dict, phases: list[dict],
                          n_act: int, k: int, pid: int | None = None) -> dict:
    spec = "\n".join(task.get("spec") or [])
    planned = {"phases": phases}
    npar = max(1, int(os.environ.get("HARNESS_NP", "10")))
    k = max(1, min(int(k), npar))
    if k >= npar:
        # Use slot 0 as the primed template and as branch 0, so all np slots
        # can generate concurrently.
        template_slot = 0
        branch_slots = list(range(npar))
    else:
        template_slot = npar - 1
        branch_slots = list(range(k))
    visible_src = BUILDCHAIN / "longscope" / "ls3" / "visible" / "test_ls3_api.py"
    out = {"name": "harness_act", "n_act": n_act, "branches": k, "phases": [],
           "vram_samples": []}
    for ph in phases:
        common = ta.build_common_context(ws, task, spec, planned, phase=ph)
        base = common + f"PHASE {ph.get('id')}: {ph.get('goal')}\n"
        contract = ta.phase_contract_text(ws, task, ph)
        live = ta.live_files_for_phase(ws, ph, task)
        dirs = (f"- Implement the phase goal in the target files: {ph.get('goal')}. "
                "Preserve existing public signatures and keep visible tests passing.")
        act_msg = (base + f"\nDIRECTIVES:\n{dirs}\n\n{contract}" +
                   (("\n\n" + live) if live else "") + "\n\nJSON:")
        act_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + act_msg.strip() + "\n\n{").strip()
        prime_prompt = (ta.EXECUTOR_SYS.strip() + "\n\n" + common).strip()

        t0 = time.time()
        pr = ta._post(port, prime_prompt, 0, timeout=1800.0, slot=template_slot)
        ptm = pr.get("timings") or {}
        prime_info = {
            "wall_s": round(time.time() - t0, 3),
            "prompt_n": ptm.get("prompt_n"),
            "prompt_per_second": ptm.get("prompt_per_second"),
            "error": pr.get("error"),
        }
        fork_slots = [s for s in branch_slots if s != template_slot]
        for s in fork_slots:
            try:
                ta.slot_action(port, s, "erase", "", timeout=120.0)
            except Exception:
                pass
        forks = [ta.slot_fork(port, s, template_slot, timeout=600.0) for s in fork_slots]
        broker = ta.RequestBroker(port, max_batch=k, window_ms=8.0)
        ta.register_request_broker(port, broker)
        t_round = time.time()
        try:
            def do_branch(i: int) -> dict:
                slot = branch_slots[i]
                t_b = time.time()
                _dn = int(os.environ.get("HARNESS_DRAFT_N", "6"))
                reply = ta._post(port, act_prompt, n_act, timeout=1800.0,
                                 draft_n=(_dn if _dn > 0 else None), slot=slot)
                tm = reply.get("timings") or {}
                val = validate_and_apply_act(reply, ws, ph, task, visible_src)
                return {
                    "branch": i, "slot": slot,
                    "elapsed_s": round(time.time() - t_b, 2),
                    "prompt_n": tm.get("prompt_n"),
                    "predicted_n": tm.get("predicted_n"),
                    "predicted_per_second": tm.get("predicted_per_second"),
                    "prompt_per_second": tm.get("prompt_per_second"),
                    "draft_n": tm.get("draft_n"),
                    "draft_n_accepted": tm.get("draft_n_accepted"),
                    "error": reply.get("error"),
                    "content_head": (reply.get("content") or "")[:180],
                    **val,
                }
            with ThreadPoolExecutor(max_workers=k) as ex:
                rows = list(ex.map(do_branch, range(k)))
        finally:
            ta.unregister_request_broker(port)
            broker.close()
        total_pred = sum((r.get("predicted_n") or 0) for r in rows)
        max_branch_s = max((r.get("elapsed_s") or 0.0) for r in rows) if rows else 0.0
        dec_rates = [float(r["predicted_per_second"]) for r in rows
                     if isinstance(r.get("predicted_per_second"), (int, float))]
        pre_rates = [float(r["prompt_per_second"]) for r in rows
                     if isinstance(r.get("prompt_per_second"), (int, float))]
        out["phases"].append({
            "phase": ph.get("id"), "goal": ph.get("goal"),
            "prime": prime_info,
            "fork_ok": [bool(f.get("ok")) for f in forks],
            "wall_s": round(time.time() - t_round, 2),
            "rows": rows,
            "summary": {
                "rows": len(rows),
                "valid_edit_rows": sum(1 for r in rows if r["valid_applicable_edits"] > 0),
                "expected_file_rows": sum(1 for r in rows if r["expected_file_hit"]),
                "template_echo_rows": sum(1 for r in rows if r["template_echoes"]),
                "bad_path_rows": sum(1 for r in rows if r["bad_paths"]),
                "applied_edits": sum(r["applied"] for r in rows),
                "syntax_error_rows": sum(1 for r in rows if r["syntax_errors"]),
                "visible_test_pass_rows": sum(1 for r in rows if r["visible_test_exit"] == 0),
                "visible_test_run_rows": sum(1 for r in rows if r["visible_test_exit"] is not None),
                "visible_test_passed_total": sum(int(r.get("visible_test_passed") or 0) for r in rows),
                "aggregate_decode_tok_s": round(total_pred / max_branch_s, 2) if max_branch_s else None,
                "mean_decode_tok_s": round(statistics.mean(dec_rates), 2) if dec_rates else None,
                "mean_prompt_tok_s": round(statistics.mean(pre_rates), 2) if pre_rates else None,
                "total_predicted_n": total_pred,
            },
        })
        if pid is not None:
            out["vram_samples"].append({"after_phase": ph.get("id"), "ps": ps_sample(pid)})
        print("HARNESS_ACT", json.dumps({
            "phase": ph.get("id"), "prime_n": prime_info.get("prompt_n"),
            "summary": out["phases"][-1]["summary"]}), flush=True)
    return out


def _qa_prefix(ws: Path) -> str:
    parts = [
        "You are answering questions about the repository source code below. "
        "Answer each question with ONLY the exact requested table name, function name, "
        "constant name, or number. No explanation, no markdown, no extra words.",
        "",
    ]
    for rel in QA_FILES:
        txt = (ws / rel).read_text(encoding="utf-8", errors="replace")
        parts.append(f"===== FILE: {rel} =====")
        parts.append(txt.rstrip())
        parts.append("")
    return "\n".join(parts)


def run_real_code_qa(port: int, ws: Path, k: int = 4) -> dict:
    prefix = _qa_prefix(ws)
    npar = int(os.environ.get("HARNESS_NP", "10"))
    # use slots not used by the harness-act pass (0-2 / 9) to avoid stale slot state
    template_slot = max(0, npar - 2)
    branch_slots = [s for s in range(npar) if s not in (0, 1, 2, template_slot)][:k]
    if len(branch_slots) < k:
        branch_slots = list(range(k))
    body0 = {
        "prompt": prefix,
        "n_predict": 0,
        "temperature": 0.0,
        "top_k": 1,
        "stream": False,
        "cache_prompt": True,
        "id_slot": template_slot,
    }
    t0 = time.time()
    pr = ta._http_json(port, "/completion", body0, timeout=1800)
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
        def do_one(idx: int) -> dict:
            name, question, expected = QA_QUESTIONS[idx]
            slot = branch_slots[idx]
            prompt = prefix + f"\n\nQUESTION: {question}\nANSWER:"
            body = {
                "prompt": prompt,
                "n_predict": 16,
                "temperature": 0.0,
                "top_k": 1,
                "stream": False,
                "cache_prompt": True,
                "id_slot": slot,
            }
            _qdn = int(os.environ.get("HARNESS_DRAFT_N", "6"))
            if _qdn > 0:
                body["speculative.n_max"] = _qdn
            t_b = time.time()
            d = ta._http_json(port, "/completion", body, timeout=600)
            ans = d.get("content") or ""
            tm = d.get("timings") or {}
            lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
            first = lines[0] if lines else ""
            norm = " ".join(first.lower().split())
            expected_norm = expected.strip().lower()
            no_echo = ("===== FILE:" not in first) and ("QUESTION:" not in first)
            correct = expected_norm in norm and len(norm) <= 80
            return {
                "name": name, "slot": slot,
                "question": question, "expected": expected,
                "answer": first[:160],
                "answer_full": ans.strip()[:200],
                "correct": bool(correct and no_echo),
                "no_prompt_echo": no_echo,
                "elapsed_s": round(time.time() - t_b, 2),
                "prompt_n": tm.get("prompt_n"),
                "predicted_n": tm.get("predicted_n"),
                "predicted_per_second": tm.get("predicted_per_second"),
                "prompt_per_second": tm.get("prompt_per_second"),
                "draft_n": tm.get("draft_n"),
                "draft_n_accepted": tm.get("draft_n_accepted"),
                "error": d.get("error"),
            }
        with ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(do_one, range(k)))
    finally:
        ta.unregister_request_broker(port)
        broker.close()
    total_pred = sum((r.get("predicted_n") or 0) for r in rows)
    max_s = max((r.get("elapsed_s") or 0.0) for r in rows) if rows else 0.0
    summary = {
        "rows": len(rows),
        "correct_rows": sum(1 for r in rows if r["correct"]),
        "prompt_echo_rows": sum(1 for r in rows if not r["no_prompt_echo"]),
        "prefix_reuse_rows": sum(1 for r in rows if (r.get("prompt_n") or 999999) < 64),
        "aggregate_decode_tok_s": round(total_pred / max_s, 2) if max_s else None,
        "total_predicted_n": total_pred,
    }
    print("REAL_CODE_QA", json.dumps({"prime_n": prime_info.get("prompt_n"),
                                      "summary": summary}), flush=True)
    return {"name": "real_code_qa", "prime": prime_info,
            "fork_ok": [bool(f.get("ok")) for f in forks],
            "wall_s": round(time.time() - t_round, 2),
            "rows": rows, "summary": summary}


def run_variant(variant: str, model: Path, ple: Path, phases: list[dict],
                task: dict, ws: Path, n_act: int) -> dict:
    out_dir = BUILDCHAIN / "quant_harness_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / f"server_{variant}.log"
    res = {
        "variant": variant,
        "model": str(model),
        "ple": str(ple),
        "ctx": int(os.environ.get("HARNESS_CTX", "131072")),
        "kv": "q8_0/q5_1",
        "draft": int(os.environ.get("HARNESS_DRAFT_N", "6")),
        "np": int(os.environ.get("HARNESS_NP", "10")),
        "model_sizes": {},
    }
    for label, p in (("trunk_bytes", model), ("ple_bytes", ple)):
        try:
            res["model_sizes"][label] = p.stat().st_size
        except OSError:
            pass
    port = int(os.environ.get("HARNESS_EXEC_PORT", "8091"))
    t0 = time.time()
    proc = None
    try:
        proc = ta.start(port, int(os.environ["HARNESS_CTX"]), model, ple, log,
                        npar=int(os.environ["HARNESS_NP"]), mtp=True)
        res["load_wall_s"] = round(time.time() - t0, 2)
        res["vram_after_load"] = ps_sample(proc.pid)
        if os.environ.get("QBENCH_QA_ONLY", "0") != "1":
            res["harness_act"] = run_harness_act_bench(
                port, ws, task, phases, n_act,
                k=int(os.environ.get("QBENCH_K", "3")), pid=proc.pid)
        if os.environ.get("QBENCH_SKIP_QA", "0") != "1":
            res["real_code_qa"] = run_real_code_qa(port, ws, k=4)
            res["vram_after_qa"] = ps_sample(proc.pid)
        res["ok"] = True
        res["error"] = None
    except BaseException as exc:
        res["ok"] = False
        res["error"] = repr(exc)[:400]
        raise
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
            time.sleep(2)
        (out_dir / f"result_{variant}.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> int:
    wanted = [x.strip() for x in os.environ.get(
        "QBENCH_VARIANTS", "iq2_xxs,iq2_xs,iq2_s").split(",") if x.strip()]
    out_dir = BUILDCHAIN / "quant_harness_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    ws = ROOT.parent / "whack-26"
    task = lt.load_task("ls3")
    phases = sorted(task.get("phases") or [], key=lambda p: int(p.get("id", 0)))[:2]
    n_act = int(os.environ.get("QBENCH_ACT_N", "1400"))
    all_res = {}
    for variant in wanted:
        model, ple = VARIANTS[variant]
        if not model.exists():
            print(f"SKIP {variant}: missing {model}", flush=True)
            all_res[variant] = {"variant": variant, "ok": False,
                                "error": f"missing model {model}"}
            continue
        print(f"VARIANT_START {variant} model={model.name}", flush=True)
        try:
            res = run_variant(variant, model, ple, phases, task, ws, n_act)
        except Exception as exc:
            res = {"variant": variant, "ok": False, "error": repr(exc)[:400]}
            print(f"VARIANT_FAILED {variant}: {res['error']}", flush=True)
        all_res[variant] = res
        print("VARIANT_DONE", variant, json.dumps({
            "load_s": res.get("load_wall_s"),
            "harness": [p["summary"] for p in res.get("harness_act", {}).get("phases", [])],
            "qa": res.get("real_code_qa", {}).get("summary"),
        }), flush=True)
    summary_path = out_dir / os.environ.get("QBENCH_OUT", "summary.json")
    summary = {k: {
        "ok": v.get("ok"),
        "error": v.get("error"),
        "load_wall_s": v.get("load_wall_s"),
        "model_sizes": v.get("model_sizes"),
        "vram_after_load": v.get("vram_after_load"),
        "vram_after_qa": v.get("vram_after_qa"),
        "harness_act": [{"phase": p.get("phase"), **p.get("summary", {})}
                        for p in v.get("harness_act", {}).get("phases", [])],
        "real_code_qa": v.get("real_code_qa", {}).get("summary"),
    } for k, v in all_res.items()}
    summary_path.write_text(json.dumps({"variants": summary, "raw": all_res}, indent=2),
                            encoding="utf-8")
    print("WROTE", summary_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
