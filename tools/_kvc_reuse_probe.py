"""Narrow the q5_1 prompt-cache/suffix echo with plain /completion reuse cases."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8098
NEW_EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OLD_EXE = ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"
OUT = ROOT / "buildchain" / "kvc_reuse_probe.json"
LOG = ROOT / "buildchain" / "kvc_reuse_probe.log"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def start_server(exe, ctk, ctv, env_extra, ub=256, checkpoints=True, unified=True):
    with open(LOG, "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n===== {exe} ctk={ctk} ctv={ctv} env={json.dumps(env_extra)} =====\n")
    cmd = [str(exe), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", str(ub), "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5"]
    if unified:
        cmd.append("--kv-unified")
    if checkpoints:
        cmd += ["--ctx-checkpoints", "12", "--checkpoint-min-step", "512"]
    env = ta._env(); env["GGML_KVC_ATTN"] = "0"
    env.update({k: str(v) for k, v in env_extra.items()})
    log = open(LOG, "a", encoding="utf-8", errors="replace")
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

def run_case(name, exe, ctk, ctv, second_cache_prompt, env_extra=None, do_first=True, ub=256,
             n_predict=16, checkpoints=True, unified=True):
    env_extra = env_extra or {}
    proc, log, load_s = start_server(exe, ctk, ctv, env_extra, ub, checkpoints, unified)
    rec = {"exe": str(exe), "ctk": ctk, "ctv": ctv, "env": env_extra, "ub": ub,
           "n_predict": n_predict, "checkpoints": checkpoints, "unified": unified, "load_s": load_s}
    try:
        if load_s is None:
            rec["error"] = "server failed"
            return rec
        prefix = rp.PREFIX + rp.TAILS[0]
        full = prefix + rp.SUFFIX
        if do_first:
            st, wall, d = post("/completion", {"prompt": prefix, "n_predict": 0, "temperature": 0.0,
                                               "stream": False, "cache_prompt": True})
            rec["first"] = {"status": st, "wall_s": wall,
                            "timings": {k: (d.get("timings") or {}).get(k) for k in ("cache_n","prompt_n","predicted_n")}}
        else:
            rec["first"] = "skipped"
        if name == "q8_q51_normal":
            try:
                tok = {}
                for key, content, add in (("prefix", prefix, True), ("full", full, True), ("suffix", rp.SUFFIX, False)):
                    st_t, wall_t, dt = post("/tokenize", {"content": content, "add_special": add})
                    tok[key] = {"status": st_t, "n": len(dt.get("tokens") or []),
                                "tokens": dt.get("tokens")}
                rec["tokenize"] = tok
                if tok.get("prefix", {}).get("tokens") and tok.get("full", {}).get("tokens") and tok.get("suffix", {}).get("tokens"):
                    p_ids = tok["prefix"]["tokens"]
                    f_ids = tok["full"]["tokens"]
                    s_ids = tok["suffix"]["tokens"]
                    concat_ids = p_ids + s_ids
                    rec["tokenize"]["concat_equals_full"] = (concat_ids == f_ids)
                    rec["tokenize"]["first_diff"] = next((i for i,(a,b) in enumerate(zip(concat_ids, f_ids)) if a != b), None) if concat_ids != f_ids else None
            except Exception as te:
                rec["tokenize_error"] = repr(te)
        st, wall, d = post("/completion", {"prompt": full, "n_predict": n_predict, "temperature": 0.0,
                                           "top_k": 1, "stream": False, "cache_prompt": second_cache_prompt})
        t = d.get("timings") or {}
        rec["second"] = {"status": st, "wall_s": wall, "content": (d.get("content") or "").strip(),
                         "timings": {k: t.get(k) for k in ("cache_n","prompt_n","predicted_n","predicted_per_second")}}
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def main():
    LOG.write_text("", encoding="utf-8")
    cases = [
        ("q8_q8_normal", NEW_EXE, "q8_0", "q8_0", False, {}, False),
        ("q8_q51_normal", NEW_EXE, "q8_0", "q5_1", False, {}, False),
        ("q8_q51_normal_n1", NEW_EXE, "q8_0", "q5_1", False, {}, False, 256, 1),
        ("q8_q51_reuse_n1", NEW_EXE, "q8_0", "q5_1", True, {}, True, 256, 1),
        ("q8_q51_reuse_nochk", NEW_EXE, "q8_0", "q5_1", True, {}, True, 256, 16, False),
        ("q8_q51_normal_nochk", NEW_EXE, "q8_0", "q5_1", False, {}, False, 256, 16, False),
        ("q8_q51_reuse_nouni", NEW_EXE, "q8_0", "q5_1", True, {}, True, 256, 16, False, False),
        ("q8_q51_reuse_norows", NEW_EXE, "q8_0", "q5_1", True, {"LLAMA_KV_ROWS_DISABLE": "1"}),
        ("q8_q8_reuse", NEW_EXE, "q8_0", "q8_0", True, {}),
        ("q8_q8_normal_ub12", NEW_EXE, "q8_0", "q8_0", False, {}, False, 12),
        ("q8_q51_normal_ub12", NEW_EXE, "q8_0", "q5_1", False, {}, False, 12),
        ("q8_q51_reuse", NEW_EXE, "q8_0", "q5_1", True, {}),
        ("q8_q51_reuse_rep", NEW_EXE, "q8_0", "q5_1", True, {}),
        ("q8_q51_reuse_noreuse", NEW_EXE, "q8_0", "q5_1", True, {"LLAMA_GRAPH_REUSE_DISABLE": "1"}),
        ("q8_q51_nocache", NEW_EXE, "q8_0", "q5_1", False, {}),
        ("q51_q8_reuse", NEW_EXE, "q5_1", "q8_0", True, {}),
        ("q8_f16_reuse", NEW_EXE, "q8_0", "f16", True, {}),
        ("q8_q51_rot_off", NEW_EXE, "q8_0", "q5_1", True, {"LLAMA_ATTN_ROT_DISABLE": "1"}),
        ("q8_q51_old_exe", OLD_EXE, "q8_0", "q5_1", True, {}),
    ]
    res = {}
    for name, *args in cases:
        r = run_case(name, *args)
        res[name] = r
        print(name, json.dumps(r)[:500], flush=True)
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)

if __name__ == "__main__":
    main()
