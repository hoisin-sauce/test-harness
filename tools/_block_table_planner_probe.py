"""Validate the block table on the Qwen4 planner-like chat path.

Runs planner-style /v1/chat/completions requests against the local Qwen4
server (with PLE) for LLAMA_KV_BLOCK_TABLE=0 and =1 and compares outputs and
timings. No cloud or secondary planner model is used.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402
EXE = ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"
PORT = 8098
LOG = ROOT / "buildchain" / "block_table_qwen4_probe.log"


def req(method, path, body=None, timeout=300):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, round(time.time() - t, 3), json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:
        return 0, round(time.time() - t, 3), {"error": str(exc)[:300]}


def start(bt: str):
    log = open(LOG, "a", encoding="utf-8", errors="replace")
    log.write(f"\n===== planner block table={bt} =====\n")
    log.flush()
    cmd = [str(EXE), "-m", str(ta.EXEC_MODEL), "--ple", str(ta.EXEC_PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
           "--fit", "off", "-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "-ub", "128", "-b", "2048", "-np", "1", "--cache-ram", "0",
           "--kv-unified", "--jinja",
           "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(__import__("os").environ)
    env["LLAMA_KV_BLOCK_TABLE"] = bt
    env.pop("LLAMA_KV_BLOCK_TABLE_DEBUG", None)
    proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return proc, log, round(time.time() - t0, 2)
        except Exception:
            time.sleep(1.0)
    return proc, log, None


def stop(proc, log):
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


def arm(bt: str):
    proc, log, load_s = start(bt)
    out = {"bt": bt, "load_s": load_s, "completions": []}
    try:
        for i, prompt in enumerate([
            "Question: What is 2 + 2? Answer with one digit.\nAnswer:",
            "Question: What is 2 + 2? Answer with one digit.\nAnswer:",
            "Summarize this rule in five words: always check the hidden gate before merging.",
        ]):
            body = {"model": "local-model",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 24, "temperature": 0, "stream": False, "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False}}
            c, w, d = req("POST", "/v1/chat/completions", body)
            msg = ((d.get("choices") or [{}])[0].get("message") or {})
            ch = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tim = d.get("timings") or {}
            out["completions"].append({"i": i, "status": c, "wall_s": w,
                                       "prompt_n": tim.get("prompt_n"),
                                       "predicted_n": tim.get("predicted_n"),
                                       "content": ch.strip()[:120],
                                       "reasoning": str(reasoning).strip()[:120],
                                       "error": d.get("error")})
        print("ARM", json.dumps(out), flush=True)
    finally:
        stop(proc, log)
    return out


def main():
    if LOG.exists():
        LOG.unlink()
    res = {"arms": [arm("0"), arm("1")]}
    a0, a1 = res["arms"][0]["completions"], res["arms"][1]["completions"]
    res["match"] = [x.get("content") == y.get("content") for x, y in zip(a0, a1)]
    out = ROOT / "buildchain" / "block_table_qwen4_probe.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps({"match": res["match"], "out": str(out)}), flush=True)


if __name__ == "__main__":
    main()
