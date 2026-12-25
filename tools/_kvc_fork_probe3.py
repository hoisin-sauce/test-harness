"""Probe3: isolate partial-fork c1 output from batch-split/model sensitivity."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8099
EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OUT = ROOT / "buildchain" / "kvc_fork_probe3.json"
LOG = ROOT / "buildchain" / "kvc_fork_probe3.log"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def start_server(ctk="q8_0", ctv="q8_0", checkpoints=True, env_extra=None):
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--slot-save-path", str(ROOT / "buildchain" / "slot_cache") + "\\",
           "--kv-unified"]
    if checkpoints:
        cmd += ["--ctx-checkpoints", "12", "--checkpoint-min-step", "512"]
    env = ta._env(); env["GGML_KVC_ATTN"] = "0"
    for k, v in (env_extra or {}).items():
        env[k] = str(v)
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write(f"\n===== checkpoints={checkpoints} env={env_extra} =====\n"); log.flush()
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

def req_completion(prompt, n_predict, cache_prompt, context_id=None):
    body = {"n_predict": n_predict, "temperature": 0.0, "top_k": 1, "stream": False, "cache_prompt": cache_prompt}
    if context_id is not None:
        body["context_id"] = context_id
        body["suffix"] = rp.SUFFIX
    else:
        body["prompt"] = prompt
    st, wall, d = post("/completion", body)
    t = d.get("timings") or {}
    return {"status": st, "wall_s": wall, "content": (d.get("content") or "").strip(),
            "cache_n": t.get("cache_n"), "prompt_n": t.get("prompt_n"), "predicted_n": t.get("predicted_n")}

def run_radix(label, checkpoints=True, env_extra=None):
    proc, log, load_s = start_server(checkpoints=checkpoints, env_extra=env_extra)
    rec = {"label": label, "load_s": load_s, "checkpoints": checkpoints, "env": env_extra or {}}
    try:
        if load_s is None:
            rec["error"] = "server failed"; return rec
        creates = []
        for cid, idx in (("c0", 0), ("c1", 1)):
            st, wall, d = post("/contexts", {"action": "create", "context_id": cid, "prompt": rp.PREFIX + rp.TAILS[idx]})
            creates.append({"id": cid, "status": st, "wall_s": wall, "prompt_n": d.get("prompt_n"),
                            "n_tokens": d.get("n_tokens"), "shared_tokens": d.get("shared_tokens"),
                            "radix_prefix_tokens": d.get("radix_prefix_tokens"), "forked_from": d.get("forked_from"),
                            "error": d.get("error")})
        rec["creates"] = creates
        st, wall, fk = post("/contexts", {"action": "fork", "from_context": "c0", "context_id": "c0_fork"})
        rec["fork"] = {"status": st, "wall_s": wall, "shared_tokens": fk.get("shared_tokens") if isinstance(fk, dict) else None}
        rec["c0"] = req_completion(None, 16, True, "c0")
        rec["c0_fork"] = req_completion(None, 16, True, "c0_fork")
        rec["c1"] = req_completion(None, 16, True, "c1")
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def run_solo(label, tail_idx=1, checkpoints=True):
    proc, log, load_s = start_server(checkpoints=checkpoints)
    rec = {"label": label, "load_s": load_s, "checkpoints": checkpoints, "tail_idx": tail_idx}
    try:
        if load_s is None:
            rec["error"] = "server failed"; return rec
        st, wall, d = post("/contexts", {"action": "create", "context_id": "c0", "prompt": rp.PREFIX + rp.TAILS[tail_idx]})
        rec["create"] = {"status": st, "wall_s": wall, "prompt_n": d.get("prompt_n"), "n_tokens": d.get("n_tokens")}
        rec["completion"] = req_completion(None, 16, True, "c0")
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def run_completion(label, checkpoints=True, tail_idx=1):
    proc, log, load_s = start_server(checkpoints=checkpoints)
    rec = {"label": label, "load_s": load_s, "checkpoints": checkpoints, "tail_idx": tail_idx}
    try:
        if load_s is None:
            rec["error"] = "server failed"; return rec
        prompt = rp.PREFIX + rp.TAILS[tail_idx] + rp.SUFFIX
        ids = tok_ids(prompt, True)
        rec["prompt_n"] = len(ids)
        rec["completion"] = req_completion(ids, 16, False)
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def run_reuse(label, cut, checkpoints=False, tail_idx=1):
    proc, log, load_s = start_server(checkpoints=checkpoints)
    rec = {"label": label, "load_s": load_s, "checkpoints": checkpoints, "cut": cut, "tail_idx": tail_idx}
    try:
        if load_s is None:
            rec["error"] = "server failed"; return rec
        base = rp.PREFIX + rp.TAILS[tail_idx]
        full = base + rp.SUFFIX
        ids_base = tok_ids(base, True)
        ids_suf = tok_ids(rp.SUFFIX, False)
        ids_full = tok_ids(full, True)
        rec["prompt_n"] = len(ids_full)
        rec["base_n"] = len(ids_base)
        rec["suffix_n"] = len(ids_suf)
        rec["token_concat_exact"] = (ids_base + ids_suf == ids_full)
        rec["req1"] = req_completion(ids_base[:cut], 0, True)
        rec["req2"] = req_completion(ids_base, 0, True)
        rec["req3"] = req_completion(ids_full, 16, True)
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def main():
    LOG.write_text("", encoding="utf-8")
    res = {}
    jobs = [
        ("radix_q8_q8_chk", lambda: run_radix("radix_q8_q8_chk", True, {})),
        ("radix_q8_q8_chk_nocow", lambda: run_radix("radix_q8_q8_chk_nocow", True, {"LLAMA_CTX_PARTIAL_COW": "0"})),
        ("solo_beta_chk", lambda: run_solo("solo_beta_chk", 1, True)),
        ("solo_beta_nockpt", lambda: run_solo("solo_beta_nockpt", 1, False)),
        ("normal_beta_chk", lambda: run_completion("normal_beta_chk", True, 1)),
        ("normal_beta_nockpt", lambda: run_completion("normal_beta_nockpt", False, 1)),
        ("reuse_beta_964_nockpt", lambda: run_reuse("reuse_beta_964_nockpt", 964, False, 1)),
        ("reuse_beta_1088_nockpt", lambda: run_reuse("reuse_beta_1088_nockpt", 1088, False, 1)),
    ]
    for name, fn in jobs:
        r = fn(); r["label"] = name
        res[name] = r
        print("CASE", name, json.dumps(r)[:1000], flush=True)
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
