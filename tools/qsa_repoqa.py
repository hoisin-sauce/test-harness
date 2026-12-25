"""Real long-context workload: answer questions about a repo that is in context.

Corpus = the whack-26 research package source, concatenated in file order. Six
numeric constants are located in that corpus, and the model is asked for their
values. Scoring is tolerant (value within +-80 chars of the name), and the
answers are verifiable: the ground truth is read out of the same corpus.

Dense vs QSA in one binary (GGML_QSA_DENSE=1 selects the dense arm).
"""
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
REPO = ROOT.parent / "whack-26" / "whack26"
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
EXE = Path(os.environ.get("QA_EXE", ROOT / "buildchain" / "build-hip-qsa-bundle" / "llama-server.exe"))
PORT = int(os.environ.get("QA_PORT", "8090"))
URL = f"http://127.0.0.1:{PORT}"


def corpus(limit):
    files = sorted(p for p in REPO.rglob("*.py") if p.is_file())
    out = []
    for p in files:
        try:
            t = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.append(f"\n\n# ===== FILE: {p.relative_to(REPO)} =====\n\n{t}")
    s = "".join(out)
    return s[:limit], files


def pick_constants(text, n=6):
    seen, out = set(), []
    pats = [r"^([A-Z][A-Z0-9_]{4,}) = (\d{1,6})$",
            r'^([A-Z][A-Z0-9_]{4,}) = "([^"\n]{2,40})"$']
    for pat in pats:
        for m in re.finditer(pat, text, re.M):
            name, val = m.group(1), m.group(2)
            if name in seen:
                continue
            seen.add(name)
            out.append((name, val))
    if len(out) <= n:
        return out
    step = len(out) // n
    return [out[i*step] for i in range(n)]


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


def score(text, consts):
    got = {}
    for name, val in consts:
        for m in re.finditer(re.escape(name), text):
            if val in text[max(0, m.start()-80):m.end()+80]:
                got[name] = val
                break
    return got


def main():
    limit = int(os.environ.get("QA_CHARS", "400000"))
    ctx = int(os.environ.get("QA_CTX", "131072"))
    n_predict = int(os.environ.get("QA_NPREDICT", "200"))
    arms = os.environ.get("QA_ARMS", "dense,qsa").split(",")
    reps = int(os.environ.get("QA_REPS", "2"))
    text, _ = corpus(limit)
    consts = pick_constants(text)
    qs = "\n".join(f"- {name}" for name, _ in consts)
    prompt = (text + "\n\nQuestion: using only the repository source above, give the "
              "numeric value of each of these constants. Answer with one line per "
              "constant in the form NAME=VALUE and nothing else:\n" + qs + "\n\nAnswer:\n")
    log = ROOT / "buildchain" / f"qsa-repoqa-{os.environ.get('QA_TAG','run')}.log"
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", str(ctx), "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja", "--kv-unified",
           "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(PORT)]
    env_base = dict(os.environ)
    env_base["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env_base['PATH']}"
    out = []
    for rep in range(reps):
        for arm in arms:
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
                        out.append({"arm": arm, "rep": rep, "ok": False, "err": "server failed"})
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
                    content = d.get("content") or ""
                    got = score(content, consts)
                    out.append({"arm": arm, "rep": rep, "ok": True,
                                "prompt_n": tm.get("prompt_n"),
                                "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                                "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                                "score": f"{len(got)}/{len(consts)}",
                                "got": got,
                                "gt": {k: v for k, v in consts},
                                "answer": content[:300].replace("\n", " | ")})
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    time.sleep(2)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
