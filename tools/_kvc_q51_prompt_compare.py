"""Isolate the radix-probe behavior with fresh-server cases.

Cases (each on a fresh q8_0/q5_1 server, GGML_KVC_ATTN=0):
  normal_alpha:  /completion PREFIX+TAIL(alpha)+SUFFIX
  normal_beta:   /completion PREFIX+TAIL(beta)+SUFFIX
  solo_alpha:    /contexts create c0 alpha, then completion c0 + suffix
  solo_beta:     /contexts create c0 beta, then completion c0 + suffix
  multi_alpha_beta: create c0 alpha, create c1 beta (radix fork), complete c0
  multi_alpha_fork: create c0 alpha, fork c0_fork, complete c0 and c0_fork
This separates model/prompt sensitivity, contexts/suffix API, and multi-context
radix-fork contamination.
"""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8097
EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OUT = ROOT / "buildchain" / "kvc_q51_prompt_compare.json"
LOG = ROOT / "buildchain" / "kvc_q51_prompt_compare.log"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def content(d):
    return (d.get("content") or "").strip() if isinstance(d, dict) else ""

def start_server():
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", "q8_0", "-ctv", "q5_1",
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--slot-save-path", str(ROOT / "buildchain" / "slot_cache") + "\\",
           "--kv-unified", "--ctx-checkpoints", "12", "--checkpoint-min-step", "512"]
    env = ta._env(); env["GGML_KVC_ATTN"] = os.environ.get("KVC_ATTN", "0")
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None: break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return proc, log, round(time.time()-t0, 2)
        except Exception:
            time.sleep(1)
    return proc, log, None

def stop_server(proc, log):
    proc.terminate()
    try: proc.wait(timeout=20)
    except Exception: proc.kill()
    try: log.close()
    except Exception: pass
    time.sleep(1)

def normal_case(idx, name, label):
    prompt = rp.PREFIX + rp.TAILS[idx] + rp.SUFFIX
    st, wall, d = post("/completion", {"prompt": prompt, "n_predict": 16, "temperature": 0.0,
                                       "top_k": 1, "stream": False, "cache_prompt": False})
    return {"status": st, "wall_s": wall, "content": content(d), "timings": d.get("timings")}

def context_case(idx, name, label, multi=None):
    rec = {}
    for cid, name2 in ((multi["first"], "alpha"),) if multi else ((label, name),):
        st, wall, d = post("/contexts", {"action": "create", "context_id": cid,
                                          "prompt": rp.PREFIX + rp.TAILS[idx]})
        rec["create_"+cid] = {"status": st, "wall_s": wall, "prompt_n": d.get("prompt_n"),
                              "n_tokens": d.get("n_tokens"), "error": d.get("error")}
    if multi and multi.get("second"):
        st, wall, d = post("/contexts", {"action": "create", "context_id": "c1",
                                          "prompt": rp.PREFIX + rp.TAILS[1]})
        rec["create_c1"] = {"status": st, "wall_s": wall, "prompt_n": d.get("prompt_n"),
                            "n_tokens": d.get("n_tokens"), "forked_from": d.get("forked_from"),
                            "radix_prefix_tokens": d.get("radix_prefix_tokens"), "error": d.get("error")}
    if multi and multi.get("fork"):
        st, wall, d = post("/contexts", {"action": "fork", "from_context": multi["first"], "context_id": "c0_fork"})
        rec["fork"] = {"status": st, "wall_s": wall, "json": d}
    targets = multi["targets"] if multi else [label]
    for cid in targets:
        st, wall, d = post("/completion", {"context_id": cid, "suffix": rp.SUFFIX,
                                            "n_predict": 16, "temperature": 0.0, "stream": False})
        rec["completion_"+cid] = {"status": st, "wall_s": wall, "content": content(d),
                                  "timings": d.get("timings"), "error": d.get("error")}
    return rec

def main():
    LOG.write_text("", encoding="utf-8")
    res = {"exe": str(EXE), "ggml_kvc_attn": os.environ.get("KVC_ATTN", "0"), "cases": {}}
    cases = [
        ("normal_alpha", lambda: normal_case(0, "alpha", None)),
        ("normal_beta",  lambda: normal_case(1, "beta", None)),
        ("solo_alpha",   lambda: context_case(0, "alpha", "solo_alpha")),
        ("solo_beta",    lambda: context_case(1, "beta", "solo_beta")),
        ("multi_alpha_beta", lambda: context_case(0, "alpha", None,
            {"first": "c0", "second": True, "targets": ["c0"]})),
        ("solo_alpha_fork", lambda: context_case(0, "alpha", None,
            {"first": "c0", "second": False, "fork": True, "targets": ["c0", "c0_fork"]})),
    ]
    for name, fn in cases:
        proc, log, load_s = start_server()
        try:
            r = {"load_s": load_s, "health": load_s is not None}
            if load_s is not None:
                r.update(fn())
            res["cases"][name] = r
            print(name, json.dumps(r)[:400], flush=True)
        finally:
            stop_server(proc, log)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
