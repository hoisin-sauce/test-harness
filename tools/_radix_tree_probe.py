import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

PORT = 8096
EXE = ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"
LOG = ROOT / "buildchain" / "radix_tree_probe.log"


def build_prefix():
    parts = []
    for i in range(26):
        parts.append(
            f"Module {i:02d}: the shared-prefix cache leases a slot, restores the nearest "
            f"recurrent checkpoint and replays only the missing suffix for branch {i:02d} "
            f"while the unified attention pool keeps the repeated repository preamble once."
        )
    return "\n".join(parts)


PREFIX = build_prefix()


def make_tail(name):
    return (
        f"\n\nBranch {name}: this branch keeps its own constraints, notes and merge target. "
        + (f"The {name} reviewer only inspects the {name} changes and never touches other branches. " * 5)
        + f"\n\nQuestion: which branch is this? Answer with one short sentence naming {name}."
    )


TAILS = [make_tail("alpha"), make_tail("beta"), make_tail("gamma")]


def start_server(env_extra=None):
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write("\n===== server start =====\n")
    log.flush()
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--ple", str(ta.EXEC_PLE), "--spec-type", "draft-mtp", "--spec-draft-n-max", "8",
           "--slot-prompt-similarity", "0.5",
           "--slot-save-path", str(ROOT / "buildchain" / "slot_cache") + "\\",
           "--kv-unified", "--ctx-checkpoints", "32", "--checkpoint-min-step", "128"]
    env = ta._env()
    if env_extra:
        env.update(env_extra)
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
    print("HEALTH failed", flush=True)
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


def req(method, path, body=None, timeout=600):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, round(time.time() - t, 3), json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return e.code, round(time.time() - t, 3), json.loads(e.read().decode("utf-8", "replace"))


def create(cid, prompt, radix=True):
    body = {"action": "create", "context_id": cid, "prompt": prompt}
    if not radix:
        body["radix"] = False
    c, w, d = req("POST", "/contexts", body)
    return {"status": c, "wall_s": w, "id": cid,
            "n_tokens": d.get("n_tokens"), "prompt_n": d.get("prompt_n"),
            "forked_from": d.get("forked_from"), "radix_prefix_tokens": d.get("radix_prefix_tokens"),
            "shared_tokens": d.get("shared_tokens"), "error": (d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else d.get("error")}


def main():
    results = {"phase": "radix-tree", "prefix_chars": len(PREFIX)}
    proc, log = start_server()
    try:
        base_probe = {"action": "create", "context_id": "base", "prompt": PREFIX + TAILS[0]}
        # baseline: radix disabled -> every context re-prefills the full prompt
        off = [create("off0", PREFIX + TAILS[0], radix=False)]
        off.append(create("off1", PREFIX + TAILS[1], radix=False))
        off.append(create("off2", PREFIX + TAILS[2], radix=False))
        print("OFF", json.dumps(off), flush=True)

        # radix enabled: first create is a miss, later contexts reuse the shared prefix
        on = [create("on0", PREFIX + TAILS[0], radix=True)]
        on.append(create("on1", PREFIX + TAILS[1], radix=True))
        on.append(create("on2", PREFIX + TAILS[2], radix=True))
        print("ON", json.dumps(on), flush=True)

        c, w, listed = req("GET", "/contexts")
        radix_mid = listed.get("radix")
        print("RADIX_AFTER_CREATE", json.dumps(radix_mid), flush=True)

        # deterministic output comparison: same stored prompt + suffix, greedy decode
        outs = {}
        for cid in ("off0", "on0"):
            c2, w2, d2 = req("POST", "/completion", {
                "context_id": cid,
                "suffix": "\n\nAnswer with one short sentence: which branch is this?",
                "n_predict": 16, "temperature": 0, "stream": False})
            tim = d2.get("timings") or {}
            outs[cid] = {"status": c2, "content": (d2.get("content") or "").strip(),
                         "prompt_n": tim.get("prompt_n"), "predicted_n": tim.get("predicted_n")}
        print("OUTPUT_COMPARE", json.dumps(outs), flush=True)

        # delete one branch -> radix nodes for it should prune when unowned
        c, w, dl = req("POST", "/contexts", {"action": "delete", "context_id": "on2"})
        c, w, listed2 = req("GET", "/contexts")
        radix_del = listed2.get("radix")
        print("RADIX_AFTER_DELETE", json.dumps({"delete_status": c, "radix": radix_del}), flush=True)

        results.update({"off": off, "on": on, "radix_after_create": radix_mid,
                        "output_compare": outs, "radix_after_delete": radix_del})
    finally:
        stop_server(proc, log)

    # LRU budget phase: small node cap forces leaf eviction while keeping a valid prefix chain
    proc, log = start_server({"LLAMA_SERVER_RADIX_MAX_NODES": "6"})
    try:
        b = create("lru_base", PREFIX + TAILS[0], radix=True)
        c, w, listed = req("GET", "/contexts")
        radix_lru1 = listed.get("radix")
        lru2 = create("lru_branch", PREFIX + TAILS[1], radix=True)
        c, w, listed = req("GET", "/contexts")
        radix_lru2 = listed.get("radix")
        print("LRU", json.dumps({"base": b, "after_base": radix_lru1, "branch": lru2,
                                 "after_branch": radix_lru2}), flush=True)
        results.update({"lru": {"base": b, "after_base": radix_lru1,
                                "branch": lru2, "after_branch": radix_lru2}})
    finally:
        stop_server(proc, log)

    out_path = ROOT / "buildchain" / "radix_tree_probe.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("WROTE", out_path, flush=True)


if __name__ == "__main__":
    main()
