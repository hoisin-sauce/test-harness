"""Probe2b: true no-checkpoint single-batch server, aligned ubatch reuse vs full eval."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8099
EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OUT = ROOT / "buildchain" / "kvc_reuse_probe2b.json"
LOG = ROOT / "buildchain" / "kvc_reuse_probe2b.log"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def start_server(ctk, ctv):
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--kv-unified", "--ctx-checkpoints", "0"]
    env = ta._env(); env["GGML_KVC_ATTN"] = "0"
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write(f"\n===== ctk={ctk} ctv={ctv} no-checkpoints =====\n"); log.flush()
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None: break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200: return proc, log, round(time.time()-t0, 2)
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

def tok_ids(text, add_special=True):
    st, wall, d = post("/tokenize", {"content": text, "add_special": add_special})
    return d.get("tokens") or []

def run_single(name, ctk, ctv, text, mode):
    proc, log, load_s = start_server(ctk, ctv)
    rec = {"name": name, "ctk": ctk, "ctv": ctv, "mode": mode, "load_s": load_s}
    try:
        if load_s is None:
            rec["error"] = "server failed"; return rec
        ids = tok_ids(text, True); L = len(ids)
        rec["prompt_n"] = L
        if mode == "normal":
            for rep in ("normal", "normal_rep"):
                st, wall, d = post("/completion", {"prompt": ids, "n_predict": 16, "temperature": 0.0, "top_k": 1,
                                                   "stream": False, "cache_prompt": False})
                t = d.get("timings") or {}
                rec[rep] = {"status": st, "wall_s": wall, "content": (d.get("content") or "").strip(),
                            "cache_n": t.get("cache_n"), "prompt_n": t.get("prompt_n")}
        else:
            aligned = (L // 256) * 256
            if aligned >= L: aligned = L - 256
            cut = aligned if mode == "reuse_aligned" else max(aligned + 1, L - 20)
            rec["cut"] = cut
            st1, w1, d1 = post("/completion", {"prompt": ids[:cut], "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": True})
            t1 = d1.get("timings") or {}
            st2, w2, d2 = post("/completion", {"prompt": ids, "n_predict": 16, "temperature": 0.0, "top_k": 1, "stream": False, "cache_prompt": True})
            t2 = d2.get("timings") or {}
            rec["first"] = {"status": st1, "prompt_n": t1.get("prompt_n"), "cache_n": t1.get("cache_n")}
            rec["second"] = {"status": st2, "wall_s": w2, "content": (d2.get("content") or "").strip(),
                             "cache_n": t2.get("cache_n"), "prompt_n": t2.get("prompt_n")}
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def build_records(n=64):
    recs = "\n".join(f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}." for i in range(n))
    return recs + "\nQuestion: What is the asset tag for module 3? Answer in one short sentence."

def main():
    LOG.write_text("", encoding="utf-8")
    prompts = {
        "records": build_records(64),
        "contrived_beta": rp.PREFIX + rp.TAILS[1] + rp.SUFFIX,
        "contrived_alpha": rp.PREFIX + rp.TAILS[0] + rp.SUFFIX,
    }
    specs = [
        ("records_q8_q5", "q8_0", "q5_1", "records"),
        ("records_q8_q8", "q8_0", "q8_0", "records"),
        ("contrived_beta_q8_q5", "q8_0", "q5_1", "contrived_beta"),
        ("contrived_beta_q8_q8", "q8_0", "q8_0", "contrived_beta"),
        ("contrived_alpha_q8_q5", "q8_0", "q5_1", "contrived_alpha"),
    ]
    res = {}
    for prefix_name, ctk, ctv, key in specs:
        for mode in ("normal", "reuse_aligned", "reuse_unaligned"):
            name = f"{prefix_name}__{mode}"
            r = run_single(name, ctk, ctv, prompts[key], mode)
            res[name] = r
            print("CASE", name, json.dumps(r)[:700], flush=True)
            OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
