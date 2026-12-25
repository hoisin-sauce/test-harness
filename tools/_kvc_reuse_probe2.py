"""Probe2: separate q5_1 KV storage corruption from prefill batch-boundary sensitivity."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8099
EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OUT = ROOT / "buildchain" / "kvc_reuse_probe2.json"
LOG = ROOT / "buildchain" / "kvc_reuse_probe2.log"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def start_server(ctk, ctv, checkpoints=False):
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5"]
    if checkpoints:
        cmd += ["--ctx-checkpoints", "12", "--checkpoint-min-step", "512"]
    env = ta._env(); env["GGML_KVC_ATTN"] = "0"
    log = open(LOG, "a", encoding="utf-8", errors="replace")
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

def run_single(name, ctk, ctv, text, checkpoints, mode):
    proc, log, load_s = start_server(ctk, ctv, checkpoints)
    rec = {"name": name, "ctk": ctk, "ctv": ctv, "checkpoints": checkpoints, "mode": mode, "load_s": load_s}
    try:
        if load_s is None:
            rec["error"] = "server failed"; return rec
        ids = tok_ids(text, True)
        L = len(ids)
        rec["prompt_n"] = L
        rec["prompt_nospecial"] = len(tok_ids(text, False))
        aligned = (L // 256) * 256
        if aligned >= L:
            aligned = L - 256
        if mode == "normal":
            for rep in ("normal", "normal_rep"):
                st, wall, d = post("/completion", {"prompt": ids, "n_predict": 16, "temperature": 0.0, "top_k": 1,
                                                   "stream": False, "cache_prompt": False})
                t = d.get("timings") or {}
                rec[rep] = {"status": st, "wall_s": wall, "content": (d.get("content") or "").strip(),
                            "cache_n": t.get("cache_n"), "prompt_n": t.get("prompt_n")}
        else:
            cut = aligned if mode == "reuse_aligned" else max(aligned + 1, L - 20)
            rec["cut"] = cut
            pids = ids[:cut]
            st1, w1, d1 = post("/completion", {"prompt": pids, "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": True})
            t1 = d1.get("timings") or {}
            st2, w2, d2 = post("/completion", {"prompt": ids, "n_predict": 16, "temperature": 0.0, "top_k": 1, "stream": False, "cache_prompt": True})
            t2 = d2.get("timings") or {}
            rec["first"] = {"status": st1, "wall_s": w1, "prompt_n": t1.get("prompt_n"), "cache_n": t1.get("cache_n")}
            rec["second"] = {"status": st2, "wall_s": w2, "content": (d2.get("content") or "").strip(),
                             "cache_n": t2.get("cache_n"), "prompt_n": t2.get("prompt_n")}
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def build_factual():
    facts = [
        "The Eiffel Tower is located in Paris, France.",
        "The Amazon River flows through South America into the Atlantic Ocean.",
        "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
        "Mount Everest is the highest mountain above sea level on Earth.",
        "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions.",
        "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
        "The Great Wall of China stretches across northern China.",
        "Jupiter is the largest planet in the Solar System.",
        "The Nile River flows northward through northeastern Africa.",
        "The human heart has four chambers: two atria and two ventricles.",
        "Ice melts at zero degrees Celsius at standard atmospheric pressure.",
        "The Moon orbits Earth at an average distance of about 384,400 kilometers.",
    ]
    filler = "\n".join(f"Record {i:04d}: {facts[i % len(facts)]}" for i in range(28))
    tail = "\n\nQuestion: What is the capital of France? Answer with one word."
    return filler + tail

def main():
    LOG.write_text("", encoding="utf-8")
    factual = build_factual()
    contrived = rp.PREFIX + rp.TAILS[1] + rp.SUFFIX
    specs = [
        ("factual_q8_q5", "q8_0", "q5_1", factual, False),
        ("factual_q8_q8", "q8_0", "q8_0", factual, False),
        ("contrived_q8_q5", "q8_0", "q5_1", contrived, False),
        ("contrived_q8_q8", "q8_0", "q8_0", contrived, False),
        ("contrived_q8_q5_chk", "q8_0", "q5_1", contrived, True),
    ]
    res = {}
    for name, ctk, ctv, text, chk in specs:
        for mode in ("normal", "reuse_aligned", "reuse_unaligned"):
            key = f"{name}__{mode}"
            r = run_single(key, ctk, ctv, text, chk, mode)
            res[key] = r
            print("CASE", key, json.dumps(r)[:700], flush=True)
            OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
