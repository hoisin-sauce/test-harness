"""Recall test for QSA vs dense, same binary (GGML_QSA_DENSE=1 = dense arm).

Builds a code-filled context of a target token budget, plants N "vault code"
needles at controlled depths, and asks for all of them in one answer. Scores
code recall, plus timings. QSA only changes decode, so the answer is produced
entirely with the arm's attention path.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
EXE = Path(os.environ.get("REC_EXE", ROOT / "buildchain" / "build-hip-qsa-bundle" / "llama-server.exe"))
PORT = int(os.environ.get("REC_PORT", "8088"))
URL = f"http://127.0.0.1:{PORT}"

NAMES = ["ORION", "VEGA", "LYRA", "ATLAS", "NOVA", "RIGEL", "DRACO", "PERSEUS", "CYGNUS", "AURIGA"]
CODES = ["4817", "9026", "3514", "7703", "1289", "6450", "2938", "5164", "8392", "1075"]


def filler(n_chars):
    srcs = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
            ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
    chunk = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in srcs if p.exists())
    return (chunk * ((n_chars // max(1, len(chunk))) + 1))[:n_chars]


def build_prompt(chars, n_needles=6):
    text = filler(chars)
    out = []
    step = len(text) // (n_needles + 1)
    for i in range(n_needles):
        pos = step * (i + 1)
        out.append(text[i * step:pos])
        out.append(f"\n\nIMPORTANT RECORD {i+1}: the vault access code for PROJECT "
                   f"{NAMES[i]} is {CODES[i]}.\n\n")
    out.append(text[n_needles * step:])
    body = "".join(out)
    q = ("\n\nQuestion: list every PROJECT vault access code that appears in the "
         "document above. Answer with one line per project, exactly in the form "
         "PROJECT=CODE, and nothing else.\n\nAnswer:\n")
    return body + q


def wait_health(timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def parse(out):
    got = {}
    rx = "|".join(NAMES)
    for m in re.finditer(r"(" + rx + r")\s*[=:]\s*(\d{3,6})", out, re.I):
        got[m.group(1).upper()] = m.group(2)
    # tolerant: a code within +-120 chars of the project name (models often quote
    # the source line instead of using NAME=CODE)
    for name, code in zip(NAMES, CODES):
        for m in re.finditer(name, out, re.I):
            win = out[max(0, m.start() - 120):m.end() + 120]
            if code in win:
                got.setdefault(name, code)
                break
    return got


def main():
    chars = int(os.environ.get("REC_CHARS", "180000"))
    ctx = int(os.environ.get("REC_CTX", "65536"))
    n_predict = int(os.environ.get("REC_NPREDICT", "200"))
    n_needles = int(os.environ.get("REC_NEEDLES", "6"))
    arms = os.environ.get("REC_ARMS", "dense,qsa").split(",")
    reps = int(os.environ.get("REC_REPS", "1"))
    log = ROOT / "buildchain" / f"qsa-recall-{os.environ.get('REC_TAG','run')}.log"
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", str(ctx), "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja", "--kv-unified",
           "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(PORT)]
    cmd += os.environ.get("REC_EXTRA", "").split() if os.environ.get("REC_EXTRA") else []
    env_base = dict(os.environ)
    env_base["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env_base['PATH']}"
    prompt = build_prompt(chars, n_needles)
    results = []
    for arm in arms:
        for rep in range(reps):
            env = dict(env_base)
            if arm == "dense":
                env["GGML_QSA_DENSE"] = "1"
            else:
                env.pop("GGML_QSA_DENSE", None)
            with open(log, "a", encoding="utf-8", errors="replace") as fh:
                proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh,
                                        stderr=subprocess.STDOUT, env=env)
                try:
                    if not wait_health():
                        results.append({"arm": arm, "rep": rep, "ok": False, "err": "server failed"})
                        continue
                    req = urllib.request.Request(
                        URL + "/completion",
                        data=json.dumps({"prompt": prompt, "n_predict": n_predict,
                                         "temperature": 0.0, "top_k": 1,
                                         "stream": False, "cache_prompt": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"})
                    t = time.time()
                    with urllib.request.urlopen(req, timeout=7200) as resp:
                        d = json.loads(resp.read().decode("utf-8"))
                    tm = d.get("timings", {})
                    text = d.get("content") or ""
                    got = parse(text)
                    hit = sum(1 for a, b in zip(NAMES, CODES) if got.get(a) == b)
                    # crude degeneration check: repeated template markup
                    degen = text.count("Assistant:") >= 3 or text.count("</assistant>") >= 3
                    results.append({
                        "arm": arm, "rep": rep, "ok": True,
                        "wall_s": round(time.time() - t, 1),
                        "prompt_n": tm.get("prompt_n"),
                        "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                        "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                        "recall": f"{hit}/{n_needles}",
                        "degen": degen,
                        "got": got, "answer": text[:400].replace("\n", " | "),
                    })
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    time.sleep(2)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
