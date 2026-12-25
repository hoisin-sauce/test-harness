"""Validate the unified best KVC kernel build: MTP multi-query parity,
radix branch prefill (tail checkpoints on/off), and block-table COW path.
"""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

EXE = Path(os.environ.get("KVC_BEST_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
CTK = os.environ.get("KVC_BEST_CTK", "q8_0")
CTV = os.environ.get("KVC_BEST_CTV", "q5_1")
TAG = os.environ.get("KVC_BEST_TAG", "")
ONLY = os.environ.get("KVC_BEST_ONLY", "all")
OUT = ROOT / "buildchain" / (f"kvc_best_probe_{TAG}.json" if TAG else "kvc_best_probe.json")
LOG = ROOT / "buildchain" / (f"kvc_best_probe_{TAG}.log" if TAG else "kvc_best_probe.log")


def req(port, method, path, body=None, timeout=900):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, round(time.time() - t, 3), json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode("utf-8", "replace"))
        except Exception:
            payload = {}
        return e.code, round(time.time() - t, 3), payload


def wait_health(port, proc):
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def start_server(port, extra_args, env_extra=None, tag="run"):
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write(f"\n===== {tag} =====\n")
    log.flush()
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "32768", "-fa", "on", "-ctk", CTK, "-ctv", CTV,
           "-ub", "256", "-b", "8192", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(port), "--jinja", "--ple", str(ta.EXEC_PLE),
           "--kv-unified"] + extra_args
    env = ta._env()
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    ok = wait_health(port, proc)
    return proc, log, ok, cmd


def stop_server(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    try:
        log.close()
    except Exception:
        pass
    time.sleep(1.0)


def build_prefix():
    parts = []
    for i in range(26):
        parts.append(
            f"Module {i:02d}: the shared-prefix cache leases a slot, restores the nearest "
            f"recurrent checkpoint and replays only the missing suffix for branch {i:02d} "
            f"while the unified attention pool keeps the repeated repository preamble once."
        )
    return "\n".join(parts)


PREFIX = build_prefix()


def make_tail(name):
    return (
        f"\n\nBranch {name}: this branch keeps its own constraints, notes and merge target. "
        + (f"The {name} reviewer only inspects the {name} changes and never touches other branches. " * 5)
        + f"\n\nQuestion: which branch is this? Answer with one short sentence naming {name}."
    )


TAILS = [make_tail("alpha"), make_tail("beta"), make_tail("gamma")]

RETRIEVAL = ("\n".join(f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}." for i in range(430))
             + "\nQuestion: What is the asset tag for module 3? Answer in one short sentence.")


def parse_kvc_log(lines):
    gate = [l.strip() for l in lines if "KVC_ATTN: gate" in l]
    disp = [l.strip() for l in lines if "KVC_ATTN: dispatched" in l]
    return {"gate": gate[:3], "dispatched": disp}


def phase_mtp(results):
    port = 8101
    arm_out = {}
    for val in (0, 1):
        log_start = LOG.stat().st_size if LOG.exists() else 0
        proc, log, ok, cmd = start_server(
            port,
            ["-np", "1", "--ctx-checkpoints", "0",
             "--spec-type", "draft-mtp", "--spec-draft-n-max", "8"],
            {"GGML_KVC_ATTN": val}, tag=f"mtp_arm_{val}")
        try:
            if not ok:
                arm_out[val] = {"error": "health failed"}
                continue
            c, w, d = req(port, "POST", "/completion", {
                "prompt": RETRIEVAL, "n_predict": 128, "temperature": 0.0, "top_k": 1,
                "stream": False, "cache_prompt": False})
            tim = d.get("timings") or {}
            arm_out[val] = {
                "status": c, "content": (d.get("content") or "").strip(),
                "prompt_n": tim.get("prompt_n"), "prompt_ms": tim.get("prompt_ms"),
                "predicted_n": tim.get("predicted_n"), "predicted_ms": tim.get("predicted_ms"),
                "predicted_per_second": tim.get("predicted_per_second"),
            }
        finally:
            stop_server(proc, log)
        time.sleep(0.5)
        with open(LOG, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(log_start)
            lines = fh.read().splitlines()
        parsed = parse_kvc_log(lines)
        arm_out[val]["kvc_dispatch"] = parsed["dispatched"][-12:]
        arm_out[val]["kvc_gate"] = parsed["gate"][-1:]
    results["mtp"] = arm_out
    results["mtp_equal"] = bool(
        arm_out.get(0, {}).get("content") and
        arm_out.get(0, {}).get("content") == arm_out.get(1, {}).get("content"))
    print("MTP", json.dumps(results["mtp"], indent=2), "equal", results["mtp_equal"], flush=True)


def context_create(port, cid, prompt, radix=True):
    body = {"action": "create", "context_id": cid, "prompt": prompt}
    if not radix:
        body["radix"] = False
    c, w, d = req(port, "POST", "/contexts", body)
    return {"status": c, "wall_s": w, "id": cid, "n_tokens": d.get("n_tokens"),
            "prompt_n": d.get("prompt_n"), "forked_from": d.get("forked_from"),
            "radix_prefix_tokens": d.get("radix_prefix_tokens"),
            "shared_tokens": d.get("shared_tokens"), "timings": d.get("timings"),
            "error": (d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else d.get("error")}


def phase_radix(results):
    port = 8102
    arms = {}
    for name, env_extra, extra in (
        ("tail_off", {"GGML_KVC_ATTN": "1", "LLAMA_RADIX_TAIL_CKPT": "0"}, ["--ctx-checkpoints", "32", "--checkpoint-min-step", "512"]),
        ("tail_on", {"GGML_KVC_ATTN": "1", "LLAMA_RADIX_TAIL_CKPT": "1"}, ["--ctx-checkpoints", "32", "--checkpoint-min-step", "512"]),
        ("tail_on_bt", {"GGML_KVC_ATTN": "1", "LLAMA_RADIX_TAIL_CKPT": "1", "LLAMA_KV_BLOCK_TABLE": "1"},
         ["--ctx-checkpoints", "32", "--checkpoint-min-step", "512"]),
        ("tail_on_bt_offkvc", {"GGML_KVC_ATTN": "0", "LLAMA_RADIX_TAIL_CKPT": "1", "LLAMA_KV_BLOCK_TABLE": "1"},
         ["--ctx-checkpoints", "32", "--checkpoint-min-step", "512"]),
    ):
        log_start = LOG.stat().st_size if LOG.exists() else 0
        proc, log, ok, cmd = start_server(port, ["-np", "4"] + extra, env_extra, tag=name)
        arm = {"env": env_extra, "args": extra}
        try:
            if not ok:
                arm["error"] = "health failed"
                arms[name] = arm
                continue
            creates = {}
            # baseline: radix disabled for context 0 to compare output
            creates["off0"] = context_create(port, "off0", PREFIX + TAILS[0], radix=False)
            creates["on0"] = context_create(port, "on0", PREFIX + TAILS[0], radix=True)
            creates["on1"] = context_create(port, "on1", PREFIX + TAILS[1], radix=True)
            creates["on2"] = context_create(port, "on2", PREFIX + TAILS[2], radix=True)
            # suffix completion on cached contexts
            outs = {}
            for cid in ("off0", "on0", "on1"):
                c, w, d = req(port, "POST", "/completion", {
                    "context_id": cid,
                    "suffix": "\n\nAnswer with one short sentence: which branch is this?",
                    "n_predict": 16, "temperature": 0.0, "stream": False})
                tim = d.get("timings") or {}
                outs[cid] = {"status": c, "wall_s": w, "content": (d.get("content") or "").strip(),
                             "prompt_n": tim.get("prompt_n"), "predicted_n": tim.get("predicted_n")}
            c, w, listed = req(port, "GET", "/contexts")
            arm["creates"] = creates
            arm["completions"] = outs
            arm["radix"] = listed.get("radix")
            arm["pool"] = listed.get("context_pool")
        finally:
            stop_server(proc, log)
        time.sleep(0.5)
        with open(LOG, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(log_start)
            lines = fh.read().splitlines()
        parsed = parse_kvc_log(lines)
        arm["kvc_dispatch"] = parsed["dispatched"][-10:]
        arm["fork_logs"] = [l.strip() for l in lines if "partial fork from slot" in l][:8]
        arms[name] = arm
        print("RADIX", name, json.dumps({
            "creates": {k: {kk: v.get(kk) for kk in ("status", "prompt_n", "shared_tokens", "radix_prefix_tokens", "forked_from", "wall_s")}
                        for k, v in arm.get("creates", {}).items()},
            "completions": {k: {kk: v.get(kk) for kk in ("status", "prompt_n", "content")}
                            for k, v in arm.get("completions", {}).items()},
            "radix": arm.get("radix"), "fork_logs": arm.get("fork_logs"),
        }, indent=2), flush=True)
    results["radix"] = arms


def main():
    if LOG.exists():
        LOG.unlink()
    results = {"ctk": CTK, "ctv": CTV}
    if ONLY in ("all", "mtp"):
        phase_mtp(results)
    if ONLY in ("all", "radix"):
        phase_radix(results)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
