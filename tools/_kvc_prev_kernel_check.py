"""A/B check: suffix echo with production generic kernel, gated KVC kernel, and old bundle."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8099
NEW_EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OLD_EXE = ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"
OUT = ROOT / "buildchain" / "kvc_prev_kernel_check.json"
LOG = ROOT / "buildchain" / "kvc_prev_kernel_check.log"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def start_server(label, exe, ctk, ctv, kvc_attn):
    cmd = [str(exe), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--kv-unified", "--ctx-checkpoints", "0"]
    env = ta._env(); env["GGML_KVC_ATTN"] = str(kvc_attn)
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write(f"\n===== {label} exe={exe.name} ctk={ctk} ctv={ctv} KVC={kvc_attn} =====\n"); log.flush()
    proc = subprocess.Popen(cmd, cwd=str(exe.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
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

def build_records(n=64):
    recs = "\n".join(f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}." for i in range(n))
    return recs + "\nQuestion: What is the asset tag for module 3? Answer in one short sentence."

def main():
    LOG.write_text("", encoding="utf-8")
    prompts = {
        "contrived_alpha": rp.PREFIX + rp.TAILS[0] + rp.SUFFIX,
        "contrived_beta": rp.PREFIX + rp.TAILS[1] + rp.SUFFIX,
        "retrieval": build_records(64),
    }
    specs = [
        ("new_generic_q51", NEW_EXE, "q8_0", "q5_1", 0),
        ("new_kvc_q51", NEW_EXE, "q8_0", "q5_1", 1),
        ("old_bundle_q51", OLD_EXE, "q8_0", "q5_1", 0),
        ("new_generic_q88", NEW_EXE, "q8_0", "q8_0", 0),
        ("old_bundle_q88", OLD_EXE, "q8_0", "q8_0", 0),
    ]
    res = {}
    for label, exe, ctk, ctv, kvc in specs:
        proc, log, load_s = start_server(label, exe, ctk, ctv, kvc)
        rec = {"label": label, "exe": str(exe), "ctk": ctk, "ctv": ctv, "kvc_attn": kvc,
               "load_s": load_s, "cases": {}}
        try:
            if load_s is None:
                rec["error"] = "server failed"; res[label] = rec; continue
            for pname, prompt in prompts.items():
                st, wall, d = post("/completion", {"prompt": prompt, "n_predict": 16, "temperature": 0.0,
                                                   "top_k": 1, "stream": False, "cache_prompt": False})
                t = d.get("timings") or {}
                rec["cases"][pname] = {"status": st, "wall_s": wall,
                                       "content": (d.get("content") or "").strip(),
                                       "prompt_n": t.get("prompt_n"), "predicted_n": t.get("predicted_n"),
                                       "tps": t.get("predicted_per_second")}
        except Exception as e:
            rec["error"] = repr(e)
        finally:
            stop_server(proc, log)
        res[label] = rec
        print("CONFIG", label, json.dumps(rec)[:900], flush=True)
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
