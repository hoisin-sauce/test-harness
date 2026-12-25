"""Probe KVC-style compact KV (Q8_0 K / Q5_1 V + Hadamard) with radix/COW.

Compares the already-integrated llama.cpp quantized-KV path (which matches the
KVC prototype's byte layout: Q8_0 rows of 544 B for 512 K channels, Q5_1 rows
of 384 B for 512 V channels; 64-row page = 34,816 + 24,576 = 59,392 B per
layer) across:
  - q8_0/q8_0 baseline, block table off
  - q8_0/q5_1 + block table on (radix sharing + COW)
  - q8_0/q5_1 + block table on + a radix fork/completion comparison

Run under gpuq only (the wrapper refuses direct GPU use).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

PORT = 8098
EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe")))
OUT = Path(os.environ.get("KVC_PROBE_OUT", str(ROOT / "buildchain" / "kvc_radix_server_probe.json")))
LOG = Path(os.environ.get("KVC_PROBE_LOG", str(ROOT / "buildchain" / "kvc_radix_server_probe.log")))
EXTRA_ENV = json.loads(os.environ.get("KVC_PROBE_EXTRA_ENV", "{}"))
if os.environ.get("KVC_PROBE_KVC") == "1":
    EXTRA_ENV["GGML_KVC_ATTN"] = "1"


def build_prefix():
    return "\n".join(
        f"Module {i:02d}: the shared-prefix cache leases a slot, restores the nearest "
        f"recurrent checkpoint and replays only the missing suffix for branch {i:02d} "
        f"while the unified attention pool keeps the repeated repository preamble once."
        for i in range(26)
    )


PREFIX = build_prefix()


def make_tail(name):
    return (
        f"\n\nBranch {name}: this branch keeps its own constraints, notes and merge target. "
        + (f"The {name} reviewer only inspects the {name} changes and never touches other branches. " * 5)
        + f"\n\nQuestion: which branch is this? Answer with one short sentence naming {name}."
    )


TAILS = [make_tail(n) for n in ("alpha", "beta", "gamma")]
SUFFIX = "\n\nAnswer with one short sentence: which branch is this?"


def req(method, path, body=None, timeout=900):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
        headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, round(time.time() - t, 3), json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            body_err = json.loads(raw)
        except Exception:
            body_err = {"raw": raw[:500]}
        return e.code, round(time.time() - t, 3), body_err


def start_server(ctk, ctv, env_extra):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write(f"\n===== server ctk={ctk} ctv={ctv} env={json.dumps(env_extra)} =====\n")
    log.flush()
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--slot-save-path", str(ROOT / "buildchain" / "slot_cache") + "\\",
           "--kv-unified", "--ctx-checkpoints", "12", "--checkpoint-min-step", "512"]
    env = ta._env()
    env.update({k: str(v) for k, v in EXTRA_ENV.items()})
    env.update({k: str(v) for k, v in env_extra.items()})
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    print("HEALTH ok load_s", round(time.time() - t0, 1), flush=True)
                    return proc, log
        except Exception:
            time.sleep(1.0)
    print("HEALTH failed rc", proc.poll(), flush=True)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    try:
        log.close()
    except Exception:
        pass
    time.sleep(1)


def log_summary(offset):
    txt = LOG.read_text(encoding="utf-8", errors="replace")[offset:]
    lines = txt.splitlines()
    want = [l for l in lines if ("KV buffer size" in l or "size =" in l and "MiB" in l
                                 or "block table enabled" in l or "cow fork" in l
                                 or "bt_cow_break" in l or "bt_share_page" in l
                                 or "n_rot_k" in l or "error" in l.lower())]
    return want[-80:]


def run_arm(label, ctk, ctv, env_extra):
    if LOG.exists():
        start_off = LOG.stat().st_size
    else:
        start_off = 0
    proc, log = start_server(ctk, ctv, env_extra)
    out = {"label": label, "ctk": ctk, "ctv": ctv, "env": env_extra}
    try:
        if proc.poll() is not None:
            out["load_error"] = "server exited before health"
            out["log"] = log_summary(start_off)
            return out
        creates = []
        for i, cid in enumerate(("c0", "c1", "c2")):
            c, w, d = req("POST", "/contexts", {
                "action": "create", "context_id": cid, "prompt": PREFIX + TAILS[i]})
            creates.append({"id": cid, "status": c, "wall_s": w,
                            "prompt_n": d.get("prompt_n"), "n_tokens": d.get("n_tokens"),
                            "shared_tokens": d.get("shared_tokens"),
                            "radix_prefix_tokens": d.get("radix_prefix_tokens"),
                            "forked_from": d.get("forked_from"),
                            "error": (d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else d.get("error")})
            print(label, "create", creates[-1], flush=True)
        out["creates"] = creates
        c, w, info = req("GET", "/contexts")
        out["radix_after_create"] = info.get("radix")

        # fork c0 before any suffix completion so c0 and c0_fork have identical stored prompts
        c, w, fk = req("POST", "/contexts", {"action": "fork", "from_context": "c0", "context_id": "c0_fork"})
        out["fork"] = {"status": c, "wall_s": w, "json": fk}
        print(label, "fork", out["fork"], flush=True)

        comps = []
        for cid in ("c0", "c0_fork", "c1"):
            c, w, d = req("POST", "/completion", {
                "context_id": cid, "suffix": SUFFIX,
                "n_predict": 16, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            rec = {"id": cid, "status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                   "predicted_n": tim.get("predicted_n"),
                   "content": (d.get("content") or "").strip(),
                   "error": d.get("error")}
            comps.append(rec)
            if cid == "c0_fork":
                out["fork_completion"] = rec
            print(label, "comp", rec, flush=True)
        out["completions"] = comps
        by_id = {r["id"]: r for r in comps}
        out["outputs_equal"] = (
            by_id.get("c0", {}).get("status") == 200
            and by_id.get("c0", {}).get("content") == by_id.get("c0_fork", {}).get("content")
            and bool(by_id.get("c0", {}).get("content")))
        c, w, info = req("GET", "/contexts")
        out["radix_after"] = info.get("radix")
        out["log"] = log_summary(start_off)
    finally:
        stop_server(proc, log)
    return out


def main():
    if LOG.exists():
        LOG.unlink()
    results = {"prefix_chars": len(PREFIX)}
    arms = [
        ("q8_q8_bt0", "q8_0", "q8_0", {"LLAMA_KV_BLOCK_TABLE": "0"}),
        ("q8_q51_bt0", "q8_0", "q5_1", {"LLAMA_KV_BLOCK_TABLE": "0"}),
        ("q8_q51_bt1_cow", "q8_0", "q5_1", {
            "LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_COW": "1",
            "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}),
    ]
    for label, ctk, ctv, env in arms:
        results[label] = run_arm(label, ctk, ctv, env)
        print("ARM_DONE", label, "equal", results[label].get("outputs_equal"),
              "load_error", results[label].get("load_error"), flush=True)
    path = OUT
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
