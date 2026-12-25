"""Block-table radix server check: long retrieval prompt, KVC off vs on."""
from __future__ import annotations
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

PORT = 8103
EXE = Path(os.environ.get("KVC_ATTN_EXE", str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe")))
CTK = os.environ.get("KVC_BEST_CTK", "q8_0")
CTV = os.environ.get("KVC_BEST_CTV", "q5_1")
BT = os.environ.get("KVC_BEST_BT", "1")
TAG = os.environ.get("KVC_BEST_TAG", f"ctk_{CTK}_ctv_{CTV}")
LOG = ROOT / "buildchain" / "kvc_best_bt_check.log"
OUT = ROOT / "buildchain" / f"kvc_best_bt_check_{TAG}.json"

PROMPT = ("\n".join(f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}." for i in range(450))
          + "\nQuestion: What is the asset tag for module 3? Answer in one short sentence.")


def wait_health(proc):
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def run_arm(val, bt):
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "32768", "-fa", "on", "-ctk", CTK, "-ctv", CTV,
           "-ub", "256", "-b", "8192", "-np", "1", "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--ple", str(ta.EXEC_PLE),
           "--kv-unified"]
    env = ta._env()
    env["GGML_KVC_ATTN"] = str(val)
    env["LLAMA_KV_BLOCK_TABLE"] = str(bt)
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    out = {"kvc": val, "block_table": bt}
    try:
        if not wait_health(proc):
            out["error"] = "server failed health"
            return out
        body = {"prompt": PROMPT, "n_predict": 16, "temperature": 0.0, "top_k": 1,
                "stream": False, "cache_prompt": False}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        out["wall_s"] = round(time.time() - t, 3)
        out["content"] = (d.get("content") or "").strip()
        out["timings"] = d.get("timings")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        log.close()
        time.sleep(1.0)
    return out


def main():
    if LOG.exists():
        LOG.unlink()
    arm_off = run_arm(0, int(BT))
    arm_on = run_arm(1, int(BT))
    res = {"ctk": CTK, "ctv": CTV, "bt": BT, "off_bt": arm_off, "on_bt": arm_on,
           "equal": bool(arm_off.get("content") and arm_off.get("content") == arm_on.get("content"))}
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
