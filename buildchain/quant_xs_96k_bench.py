"""Aggregate + single-stream benchmark for IQ2_XXS vs IQ2_XS across contexts.

Variants (all: NP=10, -b 16384, draft depth 6, draft KV q8_0/q5_1,
draft ubatch 64, MTP on, K8V5 KVC, sharing on):
  - xxs_131k: IQ2_XXS @ 131072 (baseline)
  - xxs_96k : IQ2_XXS @ 98304  (context control)
  - xs_96k  : IQ2_XS  @ 98304
  - xs_65k  : IQ2_XS  @ 65536  (reference)

Workloads per variant (budget-capped, results written incrementally):
  * single stream (k=1): code short/mid/long, prose mid/long, retrieval,
    synthetic, with 128-512 token generations.
  * aggregate: shared base context forked into k=3/6/8 branches, 256/512 token
    concurrent completions via /contexts + /completion with the request broker
    ON, across code/prose/retrieval/synthetic prompts.

Output:
  buildchain/quant_xs_96k_bench/result.json  (updated after every workload)
  buildchain/quant_xs_96k_bench/progress.jsonl
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

OUT_DIR = ROOT / "buildchain" / "quant_xs_96k_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "result.json"
PROGRESS_PATH = OUT_DIR / "progress.jsonl"
RUNTIME_BASE = OUT_DIR / "runtime"
MODEL_ROOT = ROOT / "models" / "qwen4-35b-a3b-iq2xxs"
BUDGET_S = float(os.environ.get("BENCH_BUDGET_S", "1700"))
START_TIME = time.time()

os.environ.update({
    "HARNESS_EXE": str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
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
    "HARNESS_STOP_AT_JSON": "0",
    "HARNESS_STOP_SEQS": "",
    "LLAMA_MTP_SHARE_COMPUTE": "1",
    "HARNESS_SERVER_ARGS": (
        "-lv 4 --ctx-checkpoints 0 --spec-draft-type-k q8_0 "
        "--spec-draft-type-v q5_1 --spec-draft-n-ubatch 64"),
})

import longscope_twoagent as ta  # noqa: E402


_PS_SAMPLE = r"""
$pid_ = [int]$env:PROBE_PID
$p = Get-Process -Id $pid_ -ErrorAction SilentlyContinue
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


def read_corpus(chars: int, rels: tuple[str, ...]) -> str:
    parts = []
    for rel in rels:
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    corpus = "\n\n".join(parts) or "def placeholder():\n    return 1\n"
    return (corpus * ((chars // max(1, len(corpus))) + 1))[:chars]


def make_repetitive(chars: int, salt: str) -> str:
    base = (f"BENCHMARK PREFIX {salt}. " +
            "The quick brown fox jumps over the lazy dog. " * 20)
    return (base * ((chars // max(1, len(base))) + 1))[:chars]


def make_retrieval(chars: int = 32000) -> str:
    lines = ["You are reading a structured record log. Answer the question at the end.", ""]
    i = 0
    while sum(len(x) + 1 for x in lines) < chars:
        lines.append(f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 8} "
                     f"and was checked on day {i % 28}.")
        i += 1
    lines += ["", "Question: What is the asset tag for module 3 in record 0430?",
              "Answer with the exact tag only."]
    return "\n".join(lines)[:chars + 400]


def _acceptance(draft_n, accepted):
    try:
        d = float(draft_n or 0)
        a = float(accepted or 0)
    except (TypeError, ValueError):
        return None
    return round(a / d, 4) if d > 0 else None


def _timing_row(tm: dict, wall_s: float) -> dict:
    return {
        "wall_s": round(wall_s, 3),
        "prompt_n": tm.get("prompt_n"),
        "prompt_ms": tm.get("prompt_ms"),
        "prompt_per_second": tm.get("prompt_per_second"),
        "predicted_n": tm.get("predicted_n"),
        "predicted_ms": tm.get("predicted_ms"),
        "predicted_per_second": tm.get("predicted_per_second"),
        "draft_n": tm.get("draft_n"),
        "draft_n_accepted": tm.get("draft_n_accepted"),
        "draft_acceptance": _acceptance(tm.get("draft_n"), tm.get("draft_n_accepted")),
    }


def single_prompt_specs() -> list[tuple[str, str, int]]:
    code_rels = ("tools/longscope_twoagent.py", "tools/longscope_task.py",
                 "tools/oracle.py", "tools/design.py")
    prose_rels = ("docs/plans/HARNESS_HARDENING_PLAN.md",)
    return [
        ("code_short_g128",
         "Review this Python code and explain the main risk in one paragraph.\n\n"
         + read_corpus(8000, code_rels) + "\n\nAnswer:", 128),
        ("code_mid_g256",
         "Review this Python code and explain the main risk in one paragraph.\n\n"
         + read_corpus(20000, code_rels) + "\n\nAnswer:", 256),
        ("code_long_g512",
         "Review this Python code and explain the main risk in one paragraph.\n\n"
         + read_corpus(40000, code_rels) + "\n\nAnswer:", 512),
        ("prose_mid_g256",
         "Summarize the key engineering decisions in this document.\n\n"
         + read_corpus(20000, prose_rels) + "\n\nAnswer:", 256),
        ("prose_long_g512",
         "Summarize the key engineering decisions in this document.\n\n"
         + read_corpus(40000, prose_rels) + "\n\nAnswer:", 512),
        ("retrieval_g256",
         "Read the record log and answer the question.\n\n" + make_retrieval(32000),
         256),
        ("synthetic_g512",
         "Read this repeated text and answer with one short sentence.\n\n"
         + make_repetitive(16000, "single") + "\n\nWhat is the main topic?", 512),
    ]


def single_stream_suite(port: int, entry: dict, result: dict) -> list[dict]:
    out = entry.setdefault("single_stream", [])
    for name, prompt, gen in single_prompt_specs():
        if budget_left() < 60:
            entry.setdefault("budget_skipped", []).append(f"single:{name}")
            break
        try:
            ta.slot_action(port, 0, "erase", "", timeout=60.0)
        except Exception:
            pass
        t0 = time.time()
        reply = ta._post(port, prompt, gen, timeout=1200, slot=0)
        wall = time.time() - t0
        tm = reply.get("timings") or {}
        row = {"prompt_type": name, "gen_tokens": gen,
               **_timing_row(tm, wall), "error": reply.get("error")}
        out.append(row)
        save_partial(result)
        progress({"variant": entry["variant"], "stage": "single",
                  "name": name, "prompt_n": row["prompt_n"],
                  "prompt_per_second": row["prompt_per_second"],
                  "predicted_n": row["predicted_n"],
                  "predicted_per_second": row["predicted_per_second"],
                  "draft_acceptance": row["draft_acceptance"]})
    return out


def _ctx_create(port: int, cid: str, prompt: str, timeout: float = 1800.0) -> dict:
    t0 = time.time()
    d = ta._http_json(port, "/contexts", {
        "action": "create", "context_id": cid, "prompt": prompt, "radix": False,
    }, timeout=timeout)
    return {"wall_s": round(time.time() - t0, 3), "json": d}


def _ctx_fork(port: int, src: str, dst: str, timeout: float = 600.0) -> dict:
    t0 = time.time()
    d = ta._http_json(port, "/contexts", {
        "action": "fork", "from_context": src, "context_id": dst,
    }, timeout=timeout)
    return {"wall_s": round(time.time() - t0, 3), "json": d}


def _ctx_delete(port: int, cid: str, timeout: float = 600.0) -> None:
    try:
        ta._http_json(port, "/contexts", {"action": "delete", "context_id": cid},
                      timeout=timeout)
    except Exception:
        pass


def _ctx_complete(port: int, cid: str, suffix: str, decode: int = 256,
                  draft_n: int = 6, timeout: float = 1800.0) -> dict:
    t0 = time.time()
    body = {"context_id": cid, "suffix": suffix, "n_predict": decode,
            "temperature": 0.0, "top_k": 1, "stream": False,
            "speculative.n_max": draft_n}
    try:
        d = ta._http_json(port, "/completion", body, timeout=timeout)
        wall = time.time() - t0
        tm = d.get("timings") or {}
        return _timing_row(tm, wall)
    except Exception as exc:
        return {"wall_s": round(time.time() - t0, 3), "prompt_n": None,
                "prompt_ms": None, "prompt_per_second": None,
                "predicted_n": 0, "predicted_ms": None,
                "predicted_per_second": 0.0, "draft_n": 0,
                "draft_n_accepted": 0, "draft_acceptance": None,
                "error": str(exc)[:240]}


def aggregate_arm(port: int, tag: str, k: int, base_prompt: str,
                  decode: int = 256, draft_n: int = 6) -> dict:
    base_id = f"base_{tag}"
    branch_ids = [f"br_{tag}_{i}" for i in range(k)]
    result = {"k": k, "decode": decode}
    try:
        create = _ctx_create(port, base_id, base_prompt)
        cj = create["json"]
        ctm = cj.get("timings") or {}
        result["prime"] = {
            "wall_s": create["wall_s"],
            "prompt_n": cj.get("prompt_n", ctm.get("prompt_n")),
            "prompt_per_second": ctm.get("prompt_per_second"),
            "error": cj.get("error"),
        }
        t_fork = time.time()
        fork_ok = []
        for cid in branch_ids:
            try:
                f = _ctx_fork(port, base_id, cid)
                fj = f["json"]
                fork_ok.append(bool(fj.get("shared_tokens", 0) or fj.get("n_tokens")))
            except Exception as exc:
                fork_ok.append(False)
                result["fork_error"] = str(exc)[:200]
        result["fork_wall_s"] = round(time.time() - t_fork, 3)
        result["fork_ok"] = fork_ok
        t_gen = time.time()

        def one(i: int) -> dict:
            suffix = (f"\n\nBRANCH {i}:\nExplain one benefit of shared cached prefixes "
                      f"for branch {i}. Reply with one short sentence.")
            return _ctx_complete(port, branch_ids[i], suffix, decode, draft_n)

        with ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(one, range(k)))
        gen_wall = time.time() - t_gen
        result["gen_wall_s"] = round(gen_wall, 3)
        result["rows"] = rows
        pred_ns = [int(r.get("predicted_n") or 0) for r in rows]
        dec_ms = []
        for r in rows:
            try:
                pn = float(r.get("predicted_n") or 0)
                pps = float(r.get("predicted_per_second") or 0)
                if pps > 0 and pn > 0:
                    dec_ms.append(pn / pps * 1000.0)
            except (TypeError, ValueError):
                pass
        dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
        dec_rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
        draft_sum = sum(int(r.get("draft_n") or 0) for r in rows)
        acc_sum = sum(int(r.get("draft_n_accepted") or 0) for r in rows)
        result.update({
            "predicted_n_sum": sum(pred_ns),
            "prompt_n_sum": sum(int(r.get("prompt_n") or 0) for r in rows),
            "mean_agent_decode_tok_s": round(sum(dec_rates) / len(dec_rates), 2) if dec_rates else None,
            "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None,
            "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2) if gen_wall > 0 else None,
            "draft_n_sum": draft_sum,
            "draft_accepted_sum": acc_sum,
            "draft_acceptance": _acceptance(draft_sum, acc_sum),
        })
    finally:
        for cid in branch_ids:
            _ctx_delete(port, cid)
        _ctx_delete(port, base_id)
    return result


def aggregate_specs() -> list[tuple[str, int, str, int]]:
    code_rels = ("tools/longscope_twoagent.py", "tools/longscope_task.py",
                 "tools/oracle.py", "tools/design.py")
    prose_rels = ("docs/plans/HARNESS_HARDENING_PLAN.md",)
    code_base = (
        "You are reviewing this Python code. Explain one key risk in a short sentence.\n\n"
        + read_corpus(20000, code_rels) + "\n\nAnswer with one short sentence.")
    prose_base = (
        "Summarize the key engineering decisions in this document in a short sentence.\n\n"
        + read_corpus(20000, prose_rels) + "\n\nAnswer with one short sentence.")
    retrieval_base = (
        "Read the record log and answer the question with the exact tag only.\n\n"
        + make_retrieval(32000))
    synthetic_base = (
        "Read this repeated text and answer with one short sentence.\n\n"
        + make_repetitive(16000, "aggregate") + "\n\nWhat is the main topic?")
    return [
        ("code_k3_g256", 3, code_base, 256),
        ("code_k6_g256", 6, code_base, 256),
        ("code_k8_g256", 8, code_base, 256),
        ("code_k8_g512", 8, code_base, 512),
        ("prose_k8_g256", 8, prose_base, 256),
        ("retrieval_k8_g256", 8, retrieval_base, 256),
        ("synthetic_k8_g256", 8, synthetic_base, 256),
    ]


def run_variant(name: str, model_dir: str, model_stem: str, ctx: int,
                result: dict) -> dict:
    for k in ("HARNESS_CTX", "HARNESS_MODEL", "HARNESS_PLE"):
        os.environ.pop(k, None)
    os.environ["HARNESS_CTX"] = str(ctx)
    mdir = MODEL_ROOT / model_dir
    os.environ["HARNESS_MODEL"] = str(mdir / f"{model_stem}-00001-of-00002.gguf")
    os.environ["HARNESS_PLE"] = str(mdir / f"{model_stem}-00002-of-00002.gguf")
    log_base = RUNTIME_BASE / name
    rt = ta.SharedRuntime.from_env(log=log_base)
    rt.slot_save_dir = OUT_DIR / f"slots_{name}"
    rt.slot_save_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {"variant": name, "ctx": ctx, "model_dir": model_dir,
                 "status": "starting"}
    result["variants"].append(out)
    save_partial(result)
    try:
        rt.start()
        pid = int(rt.exec_proc.pid)
        out["server_pid"] = pid
        out["after_load_ps"] = ps_sample(pid)
        out["status"] = "running"
        save_partial(result)
        progress({"variant": name, "stage": "loaded",
                  "after_load_ps": out["after_load_ps"]})
        single_stream_suite(rt.port, out, result)
        out["after_single_ps"] = ps_sample(pid)
        save_partial(result)
        out["aggregate"] = []
        for tag, k, base_prompt, decode in aggregate_specs():
            if budget_left() < 90:
                out.setdefault("budget_skipped", []).append(f"aggregate:{tag}")
                break
            arm = aggregate_arm(rt.port, f"{name}_{tag}", k, base_prompt, decode)
            arm["name"] = tag
            out["aggregate"].append(arm)
            out["after_aggregate_ps"] = ps_sample(pid)
            save_partial(result)
            progress({"variant": name, "stage": "aggregate", "name": tag,
                      "k": k, "decode": decode,
                      "prime_n": arm.get("prime", {}).get("prompt_n"),
                      "predicted_n_sum": arm.get("predicted_n_sum"),
                      "mean_agent_decode_tok_s": arm.get("mean_agent_decode_tok_s"),
                      "aggregate_decode_tok_s": arm.get("aggregate_decode_tok_s"),
                      "aggregate_wall_tok_s": arm.get("aggregate_wall_tok_s"),
                      "draft_acceptance": arm.get("draft_acceptance")})
        out["status"] = "done"
        out["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"variant": name, "stage": "variant_done",
                  "elapsed_s": out["elapsed_s"]})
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
        ("xxs_96k",  "UD-IQ2_XXS", "Qwen4-35B-A3B-UD-IQ2_XXS", 98304),
        ("xs_96k",   "UD-IQ2_XS",  "Qwen4-35B-A3B-UD-IQ2_XS",  98304),
        ("xs_65k",   "UD-IQ2_XS",  "Qwen4-35B-A3B-UD-IQ2_XS",  65536),
    ]
    result: dict = {"started_at": time.time(), "budget_s": BUDGET_S,
                    "variants": []}
    PROGRESS_PATH.write_text("", encoding="utf-8")
    save_partial(result)
    try:
        for name, mdir, stem, ctx in variants:
            if budget_left() < 120:
                result.setdefault("budget_skipped_variants", []).append(name)
                save_partial(result)
                break
            run_variant(name, mdir, stem, ctx, result)
    finally:
        result["finished_at"] = time.time()
        result["elapsed_s"] = round(time.time() - START_TIME, 1)
        save_partial(result)
        progress({"stage": "all_done", "elapsed_s": result["elapsed_s"]})
        print("WROTE", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
