import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

PORT = 8097
EXE = ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"
LOG = ROOT / "buildchain" / "parked_context_probe.log"
SLOT_CACHE = ROOT / "buildchain" / "slot_cache"


def build_prefix():
    parts = []
    for i in range(26):
        parts.append(
            f"Module {i:02d}: the shared-prefix cache leases a slot, restores the nearest "
            f"recurrent checkpoint and replays only the missing suffix for branch {i:02d} "
            f"while the unified attention pool keeps the repeated repository preamble once."
        )
    return "\n".join(parts)


def make_tail(name):
    return (
        f"\n\nBranch {name}: this branch keeps its own constraints, notes and merge target. "
        + (f"The {name} reviewer only inspects the {name} changes and never touches other branches. " * 5)
        + f"\n\nQuestion: which branch is this? Answer with one short sentence naming {name}."
    )


PREFIX = build_prefix()
NAMES = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta",
         "eta", "theta", "iota", "kappa", "lambda", "mu"]
TAILS = [make_tail(n) for n in NAMES]
SUFFIX = "\n\nAnswer with one short sentence: which branch is this?"


def start_server(env_extra=None, spec=True):
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write("\n===== server start env=" + json.dumps(env_extra or {}) +
              " spec=" + str(bool(spec)) + " =====\n")
    log.flush()
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--slot-prompt-similarity", "0.5",
           "--slot-save-path", str(SLOT_CACHE) + "\\",
           "--kv-unified", "--ctx-checkpoints", "12", "--checkpoint-min-step", "512"]
    if spec:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "8"]
    env = ta._env()
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    print("HEALTH ok load_s", round(time.time() - t0, 1), flush=True)
                    return proc, log
        except Exception:
            time.sleep(1.0)
    print("HEALTH failed rc", proc.poll(), flush=True)
    return proc, log


def stop_server(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
    try:
        log.close()
    except Exception:
        pass
    time.sleep(1)


def req(method, path, body=None, timeout=900):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, round(time.time() - t, 3), json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            body_err = json.loads(raw)
        except Exception:
            body_err = {"raw": raw[:300]}
        return e.code, round(time.time() - t, 3), body_err


def clean_slot_cache():
    for f in SLOT_CACHE.glob("ctx_*.bin"):
        try:
            f.unlink()
        except Exception:
            pass


def list_contexts():
    c, w, d = req("GET", "/contexts")
    ctxs = d.get("contexts") or []
    summary = [{k: x.get(k) for k in ("context_id", "slot", "parked", "parked_seq", "spilled", "n_tokens")}
               for x in ctxs]
    return {"status": c, "contexts": summary, "radix": d.get("radix"),
            "context_pool": d.get("context_pool")}


def run_session(label, env_extra):
    clean_slot_cache()
    proc, log = start_server(env_extra)
    out = {"label": label, "env": env_extra}
    try:
        creates = []
        for i, cid in enumerate([f"c{i}" for i in range(12)]):
            prompt = PREFIX + TAILS[i]
            body = {"action": "create", "context_id": cid, "prompt": prompt}
            c, w, d = req("POST", "/contexts", body)
            creates.append({"id": cid, "status": c, "wall_s": w, "prompt_n": d.get("prompt_n"),
                            "n_tokens": d.get("n_tokens"), "forked_from": d.get("forked_from"),
                            "shared_tokens": d.get("shared_tokens"),
                            "error": (d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else d.get("error")})
            print(label, "create", creates[-1], flush=True)
        out["creates"] = creates
        out["after_create"] = list_contexts()
        out["spill_files_after_create"] = {f.name: f.stat().st_size for f in sorted(SLOT_CACHE.glob("ctx_*.bin"))}
        print(label, "AFTER_CREATE", json.dumps({k: out["after_create"][k] for k in ("radix", "context_pool")}),
              "files", out["spill_files_after_create"], flush=True)

        # access the four oldest contexts: spilled to disk in the baseline, parked in the new mode
        completions = []
        for cid in ("c0", "c1", "c2", "c3"):
            c, w, d = req("POST", "/completion", {
                "context_id": cid, "suffix": SUFFIX,
                "n_predict": 16, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            rec = {"id": cid, "status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                   "predicted_n": tim.get("predicted_n"), "content": (d.get("content") or "").strip(),
                   "error": d.get("error")}
            completions.append(rec)
            print(label, "complete", rec, flush=True)
        out["completions"] = completions
        out["after_completions"] = list_contexts()
        out["spill_files_after_completions"] = {f.name: f.stat().st_size for f in sorted(SLOT_CACHE.glob("ctx_*.bin"))}
        print(label, "AFTER_COMPLETIONS", json.dumps({k: out["after_completions"][k] for k in ("radix", "context_pool")}),
              "files", out["spill_files_after_completions"], flush=True)

        # delete one parked/spilled context to check cleanup
        c, w, d = req("POST", "/contexts", {"action": "delete", "context_id": "c0"})
        out["delete_c0"] = {"status": c, "result": d, "wall_s": w}
        out["after_delete"] = list_contexts()
        print(label, "AFTER_DELETE", json.dumps({k: out["after_delete"][k] for k in ("radix", "context_pool")}), flush=True)
    finally:
        stop_server(proc, log)
    return out


def main():
    results = {"prefix_chars": len(PREFIX)}
    results["baseline"] = run_session("baseline", {})
    results["parked"] = run_session("parked", {"LLAMA_CTX_SEQ_MAX": 13})

    b = results["baseline"]
    p = results["parked"]
    summary = {
        "baseline_spilled_after_create": sum(1 for x in b["after_create"]["contexts"] if x["spilled"]),
        "baseline_parked_after_create": sum(1 for x in b["after_create"]["contexts"] if x["parked"]),
        "parked_spilled_after_create": sum(1 for x in p["after_create"]["contexts"] if x["spilled"]),
        "parked_parked_after_create": sum(1 for x in p["after_create"]["contexts"] if x["parked"]),
        "baseline_completion_wall_s": [x["wall_s"] for x in b["completions"]],
        "parked_completion_wall_s": [x["wall_s"] for x in p["completions"]],
        "baseline_completion_prompt_n": [x["prompt_n"] for x in b["completions"]],
        "parked_completion_prompt_n": [x["prompt_n"] for x in p["completions"]],
        "outputs_equal": [x["content"] for x in b["completions"]] == [x["content"] for x in p["completions"]],
        "create_wall_baseline_s": round(sum(x["wall_s"] for x in b["creates"]), 3),
        "create_wall_parked_s": round(sum(x["wall_s"] for x in p["creates"]), 3),
        "access_wall_baseline_s": round(sum(x["wall_s"] for x in b["completions"]), 3),
        "access_wall_parked_s": round(sum(x["wall_s"] for x in p["completions"]), 3),
        "baseline_files": b["spill_files_after_completions"],
        "parked_files": p["spill_files_after_completions"],
    }
    results["summary"] = summary
    out_path = ROOT / "buildchain" / "parked_context_probe.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)
    print("WROTE", out_path, flush=True)


if __name__ == "__main__":
    main()
