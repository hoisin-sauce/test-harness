import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta

EXE = Path(os.environ.get("MISTRAL5_EXE") or (ROOT / "buildchain" / "build-hip-mistral5" / "bin" / "llama-server.exe"))
MODEL = ROOT / "models" / "mistral5-nano" / "NemoChonk-Nano-95B-A7B-Preview-IQ1_S" / "NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf"
TEMPLATE = ROOT / "buildchain" / "mistral5" / "mistralai-NemoChonk.jinja"
OUT = ROOT / "buildchain" / "mistral5" / "suite"
PORT = int(os.environ.get("MISTRAL5_PORT", "8095"))
OUT.mkdir(parents=True, exist_ok=True)


def health(port, timeout=2):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def post(path, body, timeout=600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        return {"ok": True, "wall_s": round(time.time() - t0, 2), "data": d}
    except urllib.error.HTTPError as e:
        return {"ok": False, "wall_s": round(time.time() - t0, 2),
                "http_status": e.code, "body": e.read().decode("utf-8", "replace")[:2000]}
    except Exception as e:
        return {"ok": False, "wall_s": round(time.time() - t0, 2), "error": repr(e)[:500]}


def base_args(extra):
    extra = list(extra)

    def take(flag, default):
        if flag in extra:
            i = extra.index(flag)
            val = extra[i + 1]
            del extra[i:i + 2]
            return val
        return default

    fa = take("-fa", "on")
    ctk = take("-ctk", "f16")
    ctv = take("-ctv", "f16")
    ub = take("-ub", "128")
    b = take("-b", "512")
    return [
        str(EXE), "-m", str(MODEL), "-ngl", "99", "-dev", "ROCm0", "-mg", "0",
        "--fit", "off", "-c", "8192", "-b", b, "-ub", ub, "-np", "1",
        "-fa", fa, "-ctk", ctk, "-ctv", ctv,
        "--jinja", "--chat-template-file", str(TEMPLATE),
        "--reasoning-effort", "low", "--host", "127.0.0.1", "--port", str(PORT),
        "-t", "8", "-tb", "8",
    ] + extra


MTP = ROOT / "models" / "mistral5-nano" / "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
CONFIGS = [
    ("nomtp_ncmoe18_ub512", ["--n-cpu-moe", "18", "-ub", "512", "-b", "2048"]),
    ("mtp_ncmoe20_ub512_draftcpu", ["--n-cpu-moe", "20", "-ub", "512", "-b", "2048",
                                    "-md", str(MTP), "--spec-type", "draft-mtp",
                                    "--spec-draft-n-max", "3", "--spec-draft-cpu-moe"]),
    ("mtp_ncmoe18_ub512_draftcpu", ["--n-cpu-moe", "18", "-ub", "512", "-b", "2048",
                                    "-md", str(MTP), "--spec-type", "draft-mtp",
                                    "--spec-draft-n-max", "3", "--spec-draft-cpu-moe"]),
    ("mtp_ncmoe28_ub512_draftgpu", ["--n-cpu-moe", "28", "-ub", "512", "-b", "2048",
                                    "-md", str(MTP), "--spec-type", "draft-mtp",
                                    "--spec-draft-n-max", "3"]),
]

results = {"started": datetime.now().isoformat(timespec="seconds"), "model": str(MODEL),
           "exe": str(EXE), "configs": []}
fail_streak = 0
for name, extra in CONFIGS:
    args = base_args(extra)
    log_path = OUT / f"{name}.log"
    print("START", name, " ".join(extra), flush=True)
    t0 = time.time()
    rec = {"name": name, "extra": extra, "log": str(log_path)}
    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        logf.write(" ".join(args) + "\n")
        logf.flush()
        p = subprocess.Popen(args, cwd=str(EXE.parent), env=ta._env(),
                             stdout=logf, stderr=subprocess.STDOUT)
        healthy = False
        deadline = time.time() + 180
        while time.time() < deadline:
            if p.poll() is not None:
                break
            if health(PORT):
                healthy = True
                break
            time.sleep(2)
        rec["load_s"] = round(time.time() - t0, 2)
        if not healthy:
            rec["ok"] = False
            rec["error"] = f"server not healthy (rc={p.poll()})"
            print("FAIL", name, rec["error"], flush=True)
            try:
                p.terminate(); p.wait(timeout=10)
            except Exception:
                try: p.kill()
                except Exception: pass
            results["configs"].append(rec)
            fail_streak += 1
            if fail_streak >= 4:
                print("FOUR FAILURES; stopping", flush=True)
                break
            time.sleep(3)
            continue
        fail_streak = 0
        rec["ok"] = True
        try:
            # warmup
            post("/completion", {"prompt": "Hello", "n_predict": 4, "temperature": 0.0,
                                 "top_k": 1, "stream": False, "cache_prompt": False}, timeout=300)
            # short decode
            short = post("/completion", {
                "prompt": "def add(a, b):\n    \"\"\"Return a + b.\"\"\"\n",
                "n_predict": 96, "temperature": 0.0, "top_k": 1,
                "stream": False, "cache_prompt": False}, timeout=300)
            rec["short"] = short
            # 4K-context prompt: prefill + 32-token decode
            long_prompt = "The quick brown fox jumps over the lazy dog. " * 420
            longr = post("/completion", {
                "prompt": long_prompt, "n_predict": 32, "temperature": 0.0,
                "top_k": 1, "stream": False, "cache_prompt": False}, timeout=600)
            rec["long4k"] = longr
            # chat/reasoning sanity check
            chat = post("/v1/chat/completions", {
                "model": "mistral5",
                "messages": [{"role": "user", "content": "What is 17*23? Reply with only the number."}],
                "max_tokens": 96, "temperature": 0.0, "top_p": 1.0, "min_p": 0.005,
                "stream": False,
                "chat_template_kwargs": {"reasoning_effort": "low"}}, timeout=300)
            rec["chat"] = chat
            if chat.get("ok"):
                ch = (chat["data"].get("choices") or [{}])[0]
                m = ch.get("message") or {}
                rec["chat_summary"] = {
                    "finish": ch.get("finish_reason"),
                    "content": (m.get("content") or "")[:500],
                    "reasoning_len": len(m.get("reasoning_content") or ""),
                    "reasoning_head": (m.get("reasoning_content") or "")[:400],
                    "timings": chat["data"].get("timings"),
                }
        finally:
            try:
                p.terminate()
                p.wait(timeout=15)
            except Exception:
                try: p.kill()
                except Exception: pass
            # wait for port release
            for _ in range(15):
                if not health(PORT, timeout=0.5):
                    break
                time.sleep(1)
            time.sleep(2)
    # compact record before writing
    for key in ("short", "long4k"):
        v = rec.get(key) or {}
        if v.get("ok"):
            d = v["data"]
            tm = d.get("timings") or {}
            rec[key] = {"ok": True, "wall_s": v["wall_s"],
                        "timings": tm, "stop_type": d.get("stop_type"),
                        "content_head": (d.get("content") or "")[:300]}
        else:
            rec[key] = v
    if "chat" in rec:
        c = rec["chat"]
        if c.get("ok"):
            tm = c["data"].get("timings") or {}
            rec["chat"] = {"ok": True, "wall_s": c["wall_s"], "timings": tm}
        # keep failure details
    results["configs"].append(rec)
    (OUT / "suite_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", name, "load", rec.get("load_s"), "short_ok", rec.get("short", {}).get("ok"),
          "long_ok", rec.get("long4k", {}).get("ok"), flush=True)

results["finished"] = datetime.now().isoformat(timespec="seconds")
(OUT / "suite_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
print("SUITE_DONE", flush=True)
