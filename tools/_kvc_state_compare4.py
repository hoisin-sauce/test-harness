"""Probe4: byte-compare saved slot sequence state for full eval vs prefix reuse."""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta
import _kvc_radix_server_probe as rp

PORT = 8099
EXE = Path(os.environ.get("KVC_PROBE_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
OUT = ROOT / "buildchain" / "kvc_state_compare4.json"
LOG = ROOT / "buildchain" / "kvc_state_compare4.log"
SAVE_DIR = ROOT / "buildchain" / "slot_cache"

def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, round(time.time()-t, 3), json.loads(r.read().decode("utf-8", "replace"))

def start_server(ctk, ctv):
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--kv-unified", "--ctx-checkpoints", "0",
           "--slot-save-path", str(SAVE_DIR) + "\\"]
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

def save_slot(filename):
    st, wall, d = post("/slots/0?action=save", {"filename": filename})
    p = SAVE_DIR / filename
    if not p.exists():
        raise RuntimeError(f"slot save failed: {st} {d}")
    data = p.read_bytes()
    return {"status": st, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "path": str(p)}

def cmp_bytes(pa, pb, limit=20):
    a = Path(pa).read_bytes(); b = Path(pb).read_bytes()
    n = min(len(a), len(b))
    diffs = []
    cnt = 0
    for i in range(n):
        if a[i] != b[i]:
            cnt += 1
            if len(diffs) < limit:
                diffs.append([i, a[i], b[i]])
    return {"len_a": len(a), "len_b": len(b), "diff_bytes": cnt, "first_diffs": diffs,
            "equal": a == b}

def tok_ids(content):
    st, wall, d = post("/tokenize", {"content": content, "add_special": True})
    return d.get("tokens") or []

def run_case(label, ctk, ctv, text, cut=None):
    proc, log, load_s = start_server(ctk, ctv)
    rec = {"label": label, "ctk": ctk, "ctv": ctv, "cut": cut, "load_s": load_s}
    try:
        if load_s is None:
            rec["error"] = "server failed"; return rec
        ids = tok_ids(text)
        rec["prompt_n"] = len(ids)
        if cut is None:
            body = {"prompt": ids, "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": False}
        else:
            st1, w1, d1 = post("/completion", {"prompt": ids[:cut], "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": True})
            t1 = d1.get("timings") or {}
            rec["first"] = {"prompt_n": t1.get("prompt_n"), "cache_n": t1.get("cache_n"), "predicted_n": t1.get("predicted_n")}
            body = {"prompt": ids, "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": True}
        st2, w2, d2 = post("/completion", body)
        t2 = d2.get("timings") or {}
        rec["eval"] = {"status": st2, "prompt_n": t2.get("prompt_n"), "cache_n": t2.get("cache_n"), "predicted_n": t2.get("predicted_n")}
        rec["save"] = save_slot(f"probe4_{label}.bin")
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        stop_server(proc, log)
    return rec

def build_factual():
    records = "\n".join(
        f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}." for i in range(64)
    )
    return records + "\nQuestion: What is the asset tag for module 3? Answer in one short sentence."

def main():
    LOG.write_text("", encoding="utf-8")
    res = {}
    contrived = rp.PREFIX + rp.TAILS[1] + rp.SUFFIX
    factual = build_factual()
    jobs = [
        ("contrived_q8q5_full", "q8_0", "q5_1", contrived, None),
        ("contrived_q8q5_aligned", "q8_0", "q5_1", contrived, 1024),
        ("contrived_q8q5_unaligned", "q8_0", "q5_1", contrived, 1224),
        ("contrived_q8q8_full", "q8_0", "q8_0", contrived, None),
        ("contrived_q8q8_aligned", "q8_0", "q8_0", contrived, 1024),
        ("factual_q8q5_full", "q8_0", "q5_1", factual, None),
        ("factual_q8q5_aligned", "q8_0", "q5_1", factual, -1),
    ]
    for label, ctk, ctv, text, cut in jobs:
        proc, log, load_s = start_server(ctk, ctv)
        rec = {"label": label, "ctk": ctk, "ctv": ctv, "load_s": load_s}
        try:
            if load_s is None:
                rec["error"] = "server failed"; res[label] = rec; continue
            ids = tok_ids(text); L = len(ids); rec["prompt_n"] = L
            if cut == -1:
                cut = (L // 256) * 256
                if cut >= L: cut = L - 256
            rec["cut"] = cut
            if cut is None:
                body = {"prompt": ids, "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": False}
            else:
                st1, w1, d1 = post("/completion", {"prompt": ids[:cut], "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": True})
                t1 = d1.get("timings") or {}
                rec["first"] = {"prompt_n": t1.get("prompt_n"), "cache_n": t1.get("cache_n"), "predicted_n": t1.get("predicted_n")}
                body = {"prompt": ids, "n_predict": 0, "temperature": 0.0, "stream": False, "cache_prompt": True}
            st2, w2, d2 = post("/completion", body)
            t2 = d2.get("timings") or {}
            rec["eval"] = {"status": st2, "prompt_n": t2.get("prompt_n"), "cache_n": t2.get("cache_n"), "predicted_n": t2.get("predicted_n")}
            rec["save"] = save_slot(f"probe4_{label}.bin")
        except Exception as e:
            rec["error"] = repr(e)
        finally:
            stop_server(proc, log)
        res[label] = rec
        print("CASE", label, json.dumps(rec)[:600], flush=True)
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    # comparisons
    comps = {}
    def add_cmp(name, ka, kb):
        pa = (res.get(ka, {}).get("save") or {}).get("path")
        pb = (res.get(kb, {}).get("save") or {}).get("path")
        if pa and pb and Path(pa).exists() and Path(pb).exists():
            comps[name] = cmp_bytes(pa, pb)
    add_cmp("contrived_q8q5_full_vs_aligned", "contrived_q8q5_full", "contrived_q8q5_aligned")
    add_cmp("contrived_q8q5_full_vs_unaligned", "contrived_q8q5_full", "contrived_q8q5_unaligned")
    add_cmp("contrived_q8q8_full_vs_aligned", "contrived_q8q8_full", "contrived_q8q8_aligned")
    add_cmp("factual_q8q5_full_vs_aligned", "factual_q8q5_full", "factual_q8q5_aligned")
    res["comparisons"] = comps
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", OUT, json.dumps(comps), flush=True)

if __name__ == "__main__":
    main()
