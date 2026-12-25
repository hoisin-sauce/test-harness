"""Compare llama-server q8_0/q5_1 output with GGML_KVC_ATTN=0 vs 1."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta

PORT = 8099
EXE = Path(os.environ.get("KVC_ATTN_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
LOG = ROOT / "buildchain" / "kvc_attn_server_check.log"
OUT = ROOT / "buildchain" / "kvc_attn_server_check.json"

def wait_health(proc):
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False

def run_arm(val):
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q5_1",
           "-ub", "256", "-b", "8192", "-np", "1", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--ple", str(ta.EXEC_PLE),
           "--kv-unified"]
    env = ta._env(); env["GGML_KVC_ATTN"] = str(val)
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    out = {"kvc": val}
    try:
        if not wait_health(proc):
            out["error"] = "server failed health"
            return out
        prompts = {
            "short": "List the first five prime numbers, separated by commas. Answer briefly.",
            "long": ("\n".join(f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}." for i in range(450))
                     + "\nQuestion: What is the asset tag for module 3? Answer in one short sentence."),
        }
        results = {}
        for name, prompt in prompts.items():
            body = {"prompt": prompt, "n_predict": 16 if name == "long" else 32,
                    "temperature": 0.0, "top_k": 1, "stream": False, "cache_prompt": False}
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            results[name] = {
                "wall_s": round(time.time()-t, 3),
                "content": (d.get("content") or "").strip(),
                "timings": d.get("timings"),
            }
        out["results"] = results
        out["content"] = results["short"]["content"]
        out["timings"] = results["short"]["timings"]
    finally:
        proc.terminate()
        try: proc.wait(timeout=20)
        except Exception: proc.kill()
        log.close(); time.sleep(1)
    return out

def main():
    if LOG.exists(): LOG.unlink()
    a = run_arm(0); b = run_arm(1)
    eq = {}
    if "results" in a and "results" in b:
        for name in a["results"]:
            ac = a["results"][name].get("content")
            bc = b["results"][name].get("content")
            eq[name] = (ac == bc and bool(ac))
    res = {"off": a, "on": b, "equal": all(eq.values()) if eq else False,
           "equal_by_prompt": eq}
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
