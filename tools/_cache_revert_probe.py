"""Live probe for native-template prefetch cache reuse and revert slot erase."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"
sys.path.insert(0, str(ROOT / "tools"))

os.environ.setdefault("HARNESS_EXE", str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ.setdefault("HARNESS_PROFILE", "throughput")
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
os.environ.setdefault("HARNESS_DRAFT_N", "6")
os.environ.setdefault("HARNESS_BACKEND_SAMPLING", "0")
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "0")
os.environ.setdefault("HARNESS_CTX", "131072")
os.environ.setdefault("HARNESS_NP", "4")
os.environ.setdefault("HARNESS_KV", "q8_0")
os.environ.setdefault("HARNESS_CTK", "q8_0")
os.environ.setdefault("HARNESS_CTV", "q5_1")
os.environ.setdefault("HARNESS_BLOCK_TABLE", "0")
os.environ.setdefault("GGML_KVC_ATTN", "1")
os.environ.setdefault("LLAMA_RADIX_TAIL_CKPT", "0")
os.environ.pop("LLAMA_KV_BLOCK_TABLE", None)

import longscope_twoagent as ta  # noqa: E402


def _checkpoint_restore_check() -> dict:
    root = Path(tempfile.mkdtemp(prefix="cache-revert-probe-"))
    try:
        ws = root / "ws"
        (ws / "pkg").mkdir(parents=True)
        p = ws / "pkg" / "a.py"
        p.write_text("X = 1\n", encoding="utf-8")
        snap = ta.snapshot_workspace_checkpoint(ws, "probe")
        try:
            p.write_text("X = 99\n", encoding="utf-8")
            res = ta.restore_workspace_checkpoint(ws, snap, reason="probe_revert")
            assert res.get("ok") is True
            assert p.read_text(encoding="utf-8") == "X = 1\n"
            return {"ok": True, "changed": res.get("changed")}
        finally:
            ta.cleanup_workspace_checkpoint(snap)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    out_path = BUILDCHAIN / "cache_revert_probe.json"
    log = BUILDCHAIN / "cache_revert_probe_server"
    rt = ta.SharedRuntime.from_env(log=log)
    t0 = time.time()
    lease_t = None
    lease_b = None
    job = None
    try:
        rt.start()
        lease_t = rt.pool.acquire()
        lease_b = rt.pool.acquire()
        slot_t, slot_b = lease_t.slot, lease_b.slot
        prefix = ta.repair_prompt_prefix(
            "BASE", "DIRS", "CONTRACT",
            "LIVE " + ("alpha beta gamma delta " * 300), "normal")
        system = ta.EXECUTOR_SYS.strip()
        prime = ta._native_chat(
            rt.port,
            [{"role": "system", "content": system},
             {"role": "user", "content": prefix}],
            0, slot=slot_t, enable_thinking=False)
        if prime.get("error"):
            raise AssertionError(f"prime failed: {prime['error']}")
        fork = ta.slot_fork(rt.port, slot_b, slot_t, timeout=600)
        if not fork.get("ok"):
            raise AssertionError(f"slot_fork failed: {fork}")
        job = ta.PrefetchJob(rt.port, slot_b, lease_b, prefix,
                             strategy="normal", system=system)
        lease_b = None  # owned by the prefetch job now
        job.start()
        if not job.wait(180.0):
            raise AssertionError("prefetch job did not finish")
        if not job.ok or job.error:
            raise AssertionError(f"native prefetch failed: {job.error}")
        hint = "\nHINT: apply the minimal repair now."
        actual = ta._native_chat(
            rt.port,
            [{"role": "system", "content": system},
             {"role": "user", "content": prefix + hint}],
            8, slot=slot_b, enable_thinking=False)
        if actual.get("error"):
            raise AssertionError(f"actual repair failed: {actual['error']}")
        tim1 = actual.get("timings") or {}
        cache_n1 = int(tim1.get("cache_n") or 0)
        prompt_n1 = int(tim1.get("prompt_n") or 0)
        if cache_n1 <= 0:
            raise AssertionError(f"prefetch cache miss: timings={tim1}")
        # Revert slot-erase invalidation: same prompt must miss after erase.
        er = ta.slot_action(rt.port, slot_b, "erase", "", timeout=60.0)
        if not er.get("ok"):
            raise AssertionError(f"slot erase failed: {er}")
        after = ta._native_chat(
            rt.port,
            [{"role": "system", "content": system},
             {"role": "user", "content": prefix + hint}],
            8, slot=slot_b, enable_thinking=False)
        if after.get("error"):
            raise AssertionError(f"post-erase repair failed: {after['error']}")
        tim2 = after.get("timings") or {}
        cache_n2 = int(tim2.get("cache_n") or 0)
        if cache_n2 != 0:
            raise AssertionError(f"slot erase did not invalidate cache: {tim2}")
        revert_info = _checkpoint_restore_check()
        res = {
            "ok": True,
            "wall_s": round(time.time() - t0, 2),
            "fork_ok": bool(fork.get("ok")),
            "prefetch_prompt_n": job.prompt_n,
            "prefetch_elapsed_s": job.elapsed_s,
            "cache_hit": {"cache_n": cache_n1, "prompt_n": prompt_n1},
            "after_erase": {"cache_n": cache_n2,
                            "prompt_n": int(tim2.get("prompt_n") or 0)},
            "checkpoint_restore": revert_info,
        }
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("CACHE_REVERT_PROBE_OK", json.dumps(res), flush=True)
        return 0
    finally:
        if job is not None and not job.cleaned:
            job.erase_and_release()
        elif lease_b is not None:
            lease_b.release()
        if lease_t is not None:
            lease_t.release()
        rt.stop()


if __name__ == "__main__":
    raise SystemExit(main())
