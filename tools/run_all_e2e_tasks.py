"""Run every longscope task end-to-end with default IQ2_XXS@131K settings.

Stops at the first task whose run does not finish with a successful outcome
and writes a summary/report directory under buildchain/all_tasks_e2e_test*.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "buildchain" / "longscope"
PY = ROOT / "buildchain" / "gui-venv" / "Scripts" / "python.exe"
TASK_TIMEOUT_S = 1800
GPUQ = Path(r"Z:\gpu-schedule\bin\gpuq.cmd")


def cleanup_stale_llama_checkpoints(max_age_s: float = 6 * 3600) -> tuple[int, int]:
    """Remove stale llama-server slot checkpoint files from the temp dir.

    llama-server writes large ``llama-ckpt-*.bin`` files during long runs; if a
    server aborts or slots aren't cleaned they accumulate until the system
    drive fills (observed ~200 GB).  Delete only old files so an active foreign
    server's fresh checkpoints are untouched.  Returns (removed_count, bytes).
    """
    import tempfile
    removed = 0
    freed = 0
    try:
        root = Path(tempfile.gettempdir())
        now = time.time()
        for p in root.glob("llama-ckpt-*.bin"):
            try:
                st = p.stat()
                if now - st.st_mtime < float(max_age_s):
                    continue
                p.unlink()
                removed += 1
                freed += int(st.st_size)
            except OSError:
                continue
    except Exception:
        return removed, freed
    return removed, freed


def _gpuq_acquire(timeout: int = 1800) -> bool:
    """Reacquire the gpuq reservation before a child task starts model work.

    A successful child task yields the parent job during its CPU-only final
    gates/oracle and exits while still yielded.  Calling ``gpuq acquire``
    unconditionally is a fast no-op when the job still holds its GPU and
    waits for the reservation again after a yield.
    """
    if not os.environ.get("GPUQ_JOB_ID"):
        return True
    gpuq = str(GPUQ) if GPUQ.exists() else shutil.which("gpuq")
    if not gpuq:
        return True
    for attempt in range(3):
        try:
            r = subprocess.run(
                [gpuq, "acquire", "--timeout", str(int(timeout))],
                capture_output=True, text=True, timeout=int(timeout) + 60)
        except Exception:
            r = None
        if r is not None and r.returncode == 0:
            return True
        if r is not None and r.returncode == 124:
            # Genuine wait timeout: the job is still yielded after --timeout.
            return False
        # Exit codes other than 0/124 (or a failed subprocess launch) usually
        # mean the scheduler restarted or was briefly unreachable.  Retry
        # briefly before failing the task.
        if attempt < 2:
            try:
                time.sleep(2 * (attempt + 1))
            except Exception:
                pass
    return False


def task_order(requested: str | None = None) -> list[str]:
    found = sorted(p.name for p in TASKS_DIR.iterdir()
                   if p.is_dir() and (p / "task.json").is_file())
    out = list(found)
    # Optional targeted/ordered sweep via --tasks or HARNESS_E2E_TASKS for
    # quick single-task iteration before running everything.
    raw = (requested if requested is not None
           else os.environ.get("HARNESS_E2E_TASKS") or "").strip()
    if raw:
        wanted = [t.strip() for t in raw.replace(";", ",").split(",")
                  if t.strip()]
        chosen = [t for t in wanted if t in found]
        out = chosen if chosen else out
    return out


def _cli_tasks(argv: list[str]) -> str | None:
    for i, arg in enumerate(argv):
        if arg == "--tasks" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--tasks="):
            return arg.split("=", 1)[1]
    return None


def base_env() -> dict:
    env = dict(os.environ)
    for k in ("HARNESS_MODEL", "HARNESS_PLE", "HARNESS_MODEL_POLICY",
              "HARNESS_CTX", "HARNESS_NP", "HARNESS_DRAFT_N", "HARNESS_MTP",
              "HARNESS_REPAIR_PREFETCH", "HARNESS_PARALLEL_REPAIR",
              "HARNESS_ERROR_ORIGIN_TURN"):
        env.pop(k, None)
    env.update({
        "HARNESS_EXE": str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"),
        "HARNESS_PROFILE": "throughput",
        "HARNESS_KV_UNIFIED": "1",
        "HARNESS_MTP": "1",
        "HARNESS_DRAFT_N": "8",
        "HARNESS_CTX": "131072",
        "HARNESS_NP": "10",
        "HARNESS_CTK": "q8_0",
        "HARNESS_CTV": "q5_1",
        "HARNESS_BACKEND_SAMPLING": "0",
        "HARNESS_REPAIR_ATTEMPTS": env.get("HARNESS_REPAIR_ATTEMPTS") or "6",
        "HARNESS_REQUEST_QUEUE": "1",
        "HARNESS_BLOCK_TABLE": "0",
        "HARNESS_LIVE_EVICT_PAGES": "0",
        "HARNESS_SKELETON": "auto",
        "HARNESS_REPAIR_PREFETCH": "0",
        "HARNESS_PARALLEL_REPAIR": "0",
        "HARNESS_MUTATION": "0",
        "HARNESS_FAIL_FAST_PHASE": "1",
        "HARNESS_MAX_WALL_S": "1500",
        "HARNESS_WARMUP": "0",
        "GGML_KVC_ATTN": "1",
    })
    return env


def _unique_out_dir(root: Path, stamp: str) -> Path:
    base = root / "buildchain" / f"all_tasks_e2e_test_{stamp}"
    n = 1
    while True:
        cand = base if n == 1 else base.with_name(base.name + f"_{n}")
        try:
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        except FileExistsError:
            n += 1


def _kill_tree(proc) -> None:
    pid = getattr(proc, "pid", None)
    if pid is not None:
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=15)
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def _run_child(cmd: list[str], cwd: Path, env: dict, stdout_path: Path,
               timeout: int) -> tuple[int, str | None]:
    rc = 1
    err = None
    try:
        fh = open(stdout_path, "w", encoding="utf-8", errors="replace")
    except OSError as exc:
        return 1, f"cannot open stdout log: {exc}"
    try:
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(cwd), env=env, stdout=fh,
                stderr=subprocess.STDOUT)
        except Exception as exc:
            return 1, f"spawn failed: {type(exc).__name__}: {exc}"
        try:
            code = proc.wait(timeout=timeout)
            rc = int(code) if code is not None else 1
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            rc = 124
            err = f"timeout after {timeout}s"
        except Exception as exc:
            _kill_tree(proc)
            rc = 1
            err = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            fh.close()
        except Exception:
            pass
    return rc, err


def _copy_artifact(src: Path, dst: Path) -> None:
    try:
        if src.resolve() == dst.resolve():
            return
    except OSError:
        pass
    if dst.exists():
        return
    try:
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except OSError:
        pass


def _copy_task_artifacts(tid: str, out_dir: Path, out_json: Path) -> None:
    """Copy journal/baseline/agent-log/event/log artifacts into out_dir."""
    buildchain = ROOT / "buildchain"
    if not buildchain.is_dir():
        return
    prefixes = (f"ls2a-{tid}", tid)
    for p in sorted(buildchain.iterdir()):
        matched = False
        for pre in prefixes:
            if p.name == pre or p.name.startswith(pre + ".") \
                    or p.name.startswith(pre + "-") \
                    or p.name.startswith(pre + "_"):
                matched = True
                break
        if not matched:
            continue
        if p.is_dir():
            if ".baseline" not in p.name:
                continue
        elif p.name.endswith(".jsonl") or p.name.endswith(".log") \
                or p.name.endswith(".md") or ".baseline" in p.name \
                or (p.name.endswith(".json") and "questions" in p.name.lower()):
            pass
        else:
            continue
        _copy_artifact(p, out_dir / p.name)
    # Also make sure the per-task output-side artifacts (which the runner writes
    # beside --out) are present; this is normally a no-op.
    for suffix in (".journal.jsonl", ".questions.json", ".events.jsonl",
                   ".agent_log.jsonl", ".agent_log.md", ".stdout.log"):
        src = out_json.with_suffix(suffix)
        if src.exists():
            _copy_artifact(src, out_dir / src.name)
    base_dir = out_json.with_suffix(".journal.baseline")
    if base_dir.exists():
        _copy_artifact(base_dir, out_dir / base_dir.name)


def main() -> int:
    argv = list(sys.argv[1:])
    if "--help" in argv or "-h" in argv:
        print("usage: run_all_e2e_tasks.py [--tasks id1[,id2,...]]")
        return 0
    try:
        cli_tasks = _cli_tasks(argv)
    except Exception:
        cli_tasks = None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = _unique_out_dir(ROOT, stamp)
    tasks = task_order(cli_tasks) if cli_tasks is not None else task_order()
    print(f"ALL_TASKS_START order={tasks} out={out_dir}", flush=True)
    removed, freed = cleanup_stale_llama_checkpoints()
    if removed:
        print(f"CLEANUP stale llama checkpoints removed={removed} "
              f"freed_gb={freed / (1024 ** 3):.2f}", flush=True)
    results = []
    failed = None
    for tid in tasks:
        removed, freed = cleanup_stale_llama_checkpoints()
        if removed:
            print(f"CLEANUP_BEFORE_TASK stale llama checkpoints removed={removed} "
                  f"freed_gb={freed / (1024 ** 3):.2f}", flush=True)
        out_json = out_dir / f"{tid}.json"
        stdout_path = out_dir / f"{tid}.stdout.log"
        t0 = time.time()
        print(f"TASK_START {tid}", flush=True)
        if _gpuq_acquire():
            rc, err = _run_child(
                [str(PY), str(ROOT / "tools" / "longscope_task.py"),
                 "--task", tid, "--mode", "agent", "--planner", "model",
                 "--protocol", "two-agent", "--out", str(out_json)],
                ROOT, base_env(), stdout_path, TASK_TIMEOUT_S)
        else:
            rc, err = 1, "gpuq acquire failed before task start"
        wall = round(time.time() - t0, 2)
        rec = {"task": tid, "rc": rc, "wall_s": wall, "error": err,
               "out": str(out_json)}
        if out_json.exists():
            try:
                d = json.loads(out_json.read_text(encoding="utf-8"))
                ta = d.get("two_agent") or {}
                rec.update({
                    "ok": d.get("ok"), "outcome": d.get("outcome"),
                    "plan_valid": d.get("plan_valid"),
                    "phases": len(ta.get("phases") or []),
                    "elapsed_s": d.get("elapsed_s"),
                    "reasons": ((d.get("outcome_detail") or {}).get("reasons") or [])[:5],
                    "gates": d.get("gates"),
                    "self_tests": (d.get("gates") or {}).get("self_tests"),
                    "generated_tests": d.get("generated_tests"),
                    "oracle_ok": d.get("oracle_ok"),
                    "corpus_ok": d.get("corpus_ok"),
                    "phase_repairs": [
                        {"phase": ph.get("phase"),
                         "repair_attempts": ph.get("repair_attempts"),
                         "repair_aborted": ph.get("repair_aborted"),
                         "unresolved": ph.get("unresolved")}
                        for ph in (ta.get("phases") or [])
                        if isinstance(ph, dict)],
                })
            except Exception as exc:
                rec["parse_error"] = repr(exc)[:200]
        _copy_task_artifacts(tid, out_dir, out_json)
        ok = bool(rc == 0 and rec.get("ok") is True
                  and rec.get("outcome") in ("success_verified", "success_unverified"))
        rec["passed"] = ok
        results.append(rec)
        summary = {"order": tasks, "out_dir": str(out_dir),
                   "results": results, "stopped_at": failed}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1),
                                              encoding="utf-8")
        print("TASK_DONE " + json.dumps(
            {k: rec.get(k) for k in ("task", "passed", "rc", "outcome", "wall_s",
                                     "phases", "reasons")}), flush=True)
        if not ok:
            failed = tid
            summary["stopped_at"] = failed
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=1),
                                                  encoding="utf-8")
            print(f"TASK_FAILED {tid}; stopping", flush=True)
            break
    summary = {"order": tasks, "out_dir": str(out_dir),
               "results": results, "stopped_at": failed}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1),
                                          encoding="utf-8")
    print("ALL_TASKS_DONE " + json.dumps(
        {"passed": [r["task"] for r in results if r.get("passed")],
         "failed": failed, "out_dir": str(out_dir)}), flush=True)
    return 0 if failed is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
