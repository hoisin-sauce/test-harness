"""Demonstrate avoiding the greedy suffix-echo loop on the harness prompt."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8099
EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OUT = ROOT / "buildchain" / "kvc_echo_avoid_demo.json"
LOG = ROOT / "buildchain" / "kvc_echo_avoid_demo.log"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def start_server():
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--kv-unified", "--ctx-checkpoints", "0"]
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

def build_records(n=64):
    recs = "\n".join(f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}." for i in range(n))
    return recs + "\nQuestion: What is the asset tag for module 3? Answer in one short sentence."

def comp(prompt, extra=None, cache_prompt=False, n_predict=16):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
            "stream": False, "cache_prompt": cache_prompt}
    if extra:
        body.update(extra)
    st, wall, d = post("/completion", body)
    return {"status": st, "wall_s": wall, "content": (d.get("content") or "").strip(),
            "timings": {k: (d.get("timings") or {}).get(k) for k in ("prompt_n", "cache_n", "predicted_n")}}

def main():
    LOG.write_text("", encoding="utf-8")
    proc, log, load_s = start_server()
    res = {"ctk": "q8_0", "ctv": "q8_0", "load_s": load_s, "cases": {}}
    try:
        if load_s is None:
            res["error"] = "server failed"; return
        beta = rp.PREFIX + rp.TAILS[1] + rp.SUFFIX
        res["cases"]["baseline_echo"] = comp(beta, cache_prompt=False)
        res["cases"]["repeat_penalty_1.2"] = comp(beta, {"repeat_penalty": 1.2, "repeat_last_n": 256}, cache_prompt=True)
        res["cases"]["frequency_presence_1.0"] = comp(beta, {"frequency_penalty": 1.0, "presence_penalty": 1.0, "repeat_last_n": 256}, cache_prompt=True)
        res["cases"]["dry_0.8"] = comp(beta, {"dry_multiplier": 0.8, "dry_base": 1.75,
                                              "dry_allowed_length": 2, "dry_penalty_last_n": 1024}, cache_prompt=True)
        res["cases"]["stop_suffix"] = comp(beta, {"stop": ["Answer with one short sentence: which branch is this?",
                                                          "\n\nAnswer with one short sentence"]}, cache_prompt=True)
        direct = rp.PREFIX + rp.TAILS[1] + "\n\nQuestion: which branch is this? Answer with one short sentence naming the branch.\nAnswer:"
        res["cases"]["direct_answer_cue"] = comp(direct, cache_prompt=False)
        records = build_records(64)
        res["cases"]["retrieval_prompt"] = comp(records, cache_prompt=False)
        # chat completions with the model chat template
        body = {"messages": [
                    {"role": "system", "content": "Answer the user's question in one short sentence."},
                    {"role": "user", "content": rp.PREFIX + rp.TAILS[1]}],
                "max_tokens": 16, "temperature": 0.0, "top_k": 1, "stream": False}
        st, wall, d = post("/v1/chat/completions", body)
        msg = ""
        try:
            msg = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        except Exception:
            pass
        res["cases"]["chat_template"] = {"status": st, "wall_s": wall, "content": msg.strip(), "raw_error": d.get("error")}
    except Exception as e:
        res["error"] = repr(e)
    finally:
        stop_server(proc, log)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.get("cases", {}).items():
        print("CASE", k, json.dumps(v)[:400], flush=True)
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
