import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

log = ROOT / "buildchain" / "partial_fork_probe.log"
port = 8095
exe = ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"
cmd = [str(exe), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
       "--fit", "off", "-c", "262144", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
       "-ub", "256", "-b", "8192", "-np", "8", "--cache-ram", "0",
       "--host", "127.0.0.1", "--port", str(port), "--jinja",
       "--ple", str(ta.EXEC_PLE), "--spec-type", "draft-mtp", "--spec-draft-n-max", "8",
       "--slot-prompt-similarity", "0.5",
       "--slot-save-path", str(ROOT / "buildchain" / "slot_cache") + "\\",
       "--kv-unified", "--ctx-checkpoints", "64", "--checkpoint-min-step", "64"]
print("CMD", " ".join(cmd), flush=True)
with open(log, "w", encoding="utf-8", errors="replace") as fh:
    proc = subprocess.Popen(cmd, cwd=str(exe.parent), stdout=fh, stderr=subprocess.STDOUT, env=ta._env())
    try:
        ok = False
        t0 = time.time()
        while time.time() - t0 < 120:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    if r.status == 200:
                        ok = True
                        break
            except Exception:
                time.sleep(1.0)
        print("HEALTH", ok, "load_s", round(time.time() - t0, 1), flush=True)
        if not ok:
            raise SystemExit(1)

        def req(method, path, body=None, timeout=300):
            data = json.dumps(body).encode() if body is not None else None
            r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                       headers={"Content-Type": "application/json"})
            t = time.time()
            try:
                with urllib.request.urlopen(r, timeout=timeout) as resp:
                    return resp.status, round(time.time() - t, 3), json.loads(resp.read().decode("utf-8", "replace"))
            except urllib.error.HTTPError as e:
                return e.code, round(time.time() - t, 3), json.loads(e.read().decode("utf-8", "replace"))

        base = "Partial fork probe sentence about cached prefill and checkpoint replay. " * 12
        c, w, d = req("POST", "/contexts", {"action": "create", "context_id": "base", "prompt": base})
        print("create_base", c, w, d, flush=True)
        for p in (64, 100, 128, 150, 200):
            cid = f"part{p}"
            c, w, d = req("POST", "/contexts", {"action": "fork", "from_context": "base",
                                                 "context_id": cid, "n_tokens": p})
            print("fork", p, c, w, d, flush=True)
            if c == 200:
                c2, w2, d2 = req("POST", "/completion", {
                    "context_id": cid,
                    "suffix": f"\n\nPartial branch {p}: reply with one short sentence.",
                    "n_predict": 6, "temperature": 0, "stream": False})
                print("complete", cid, c2, w2,
                      {"prompt_n": (d2.get("timings") or {}).get("prompt_n"),
                       "predicted_n": (d2.get("timings") or {}).get("predicted_n"),
                       "content": (d2.get("content") or "")[:50],
                       "error": d2.get("error")}, flush=True)
        c, w, d = req("GET", "/contexts")
        print("list", [(x.get("context_id"), x.get("slot"), x.get("n_tokens")) for x in d.get("contexts") or []], flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(1)
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        for l in lines:
            if any(k in l for k in ("partial fork", "checkpoint", "error", "ERROR", "fork")):
                print("LOG", l[:230], flush=True)
        print("LOG lines", len(lines), flush=True)
