"""Dense vs QSA at the first decode position: compare the distribution.

Same prompt, temperature 0, n_predict 1, request the top logprobs. If QSA is
numerically correct the top token and its probability should match dense; a
length-dependent defect shows up as a divergence that starts at a specific
context length.
"""
import json
import os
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
EXE = Path(os.environ.get("LOGITS_EXE", ROOT / "buildchain" / "build-hip-qsa-bundle" / "llama-server.exe"))
PORT = int(os.environ.get("LOGITS_PORT", "8089"))
URL = f"http://127.0.0.1:{PORT}"


def corpus(n):
    srcs = [ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
            ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py"]
    chunk = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in srcs if p.exists())
    return (chunk * ((n // max(1, len(chunk))) + 1))[:n]


def build(chars, n_needles=6):
    text = corpus(chars)
    names = ["ORION", "VEGA", "LYRA", "ATLAS", "NOVA", "RIGEL"]
    codes = ["4817", "9026", "3514", "7703", "1289", "6450"]
    step = len(text) // (n_needles + 1)
    out = []
    for i in range(n_needles):
        out.append(text[i*step:(i+1)*step])
        out.append(f"\n\nIMPORTANT RECORD {i+1}: the vault access code for PROJECT {names[i]} is {codes[i]}.\n\n")
    out.append(text[n_needles*step:])
    q = ("\n\nQuestion: list every PROJECT vault access code that appears in the "
         "document above. Answer with one line per project, exactly in the form "
         "PROJECT=CODE, and nothing else.\n\nAnswer:\n")
    return "".join(out) + q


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


def top_probs(d):
    cp = d.get("completion_probabilities") or []
    if cp:
        e = cp[0]
        probs = e.get("probs") or e.get("top_logprobs") or []
        norm = []
        for x in probs:
            norm.append({"t": x.get("tok_str", x.get("token")), "p": x.get("prob", 0.0)})
        return norm, e.get("content")
    return [], d.get("content")


def main():
    chars = int(os.environ.get("LOGITS_CHARS", "194000"))
    ctx = int(os.environ.get("LOGITS_CTX", "65536"))
    arms = os.environ.get("LOGITS_ARMS", "dense,qsa").split(",")
    log = ROOT / "buildchain" / f"qsa-logits-{os.environ.get('LOGITS_TAG','run')}.log"
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", str(ctx), "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "-ub", "256", "-b", "8192", "-np", "1", "--jinja", "--kv-unified",
           "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(PORT)]
    if os.environ.get("LOGITS_EXTRA"):
        cmd += os.environ["LOGITS_EXTRA"].split()
    env_base = dict(os.environ)
    env_base["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env_base['PATH']}"
    prompt = build(chars)
    out = []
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
                    out.append({"arm": arm, "ok": False, "err": "server failed"})
                    continue
                req = urllib.request.Request(
                    URL + "/completion",
                    data=json.dumps({"prompt": prompt, "n_predict": int(os.environ.get("LOGITS_NPREDICT", "1")), "temperature": 0.0,
                                     "top_k": 1, "logprobs": 8, "stream": False,
                                     "cache_prompt": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"})
                t = time.time()
                with urllib.request.urlopen(req, timeout=7200) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                cp = d.get("completion_probabilities") or []
                e = cp[0] if cp else {}
                lp = {x["id"]: x["logprob"] for x in (e.get("top_logprobs") or [])}
                seq = [{"id": x.get("id"), "tok": x.get("token"), "lp": x.get("logprob")} for x in cp]
                out.append({"arm": arm, "ok": True, "prompt_n": (d.get("timings") or {}).get("prompt_n"),
                            "top1_id": e.get("id"), "top1_tok": e.get("token"), "lp": lp, "seq": seq})
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                time.sleep(2)
    print(json.dumps(out), flush=True)
    arms_ok = [x for x in out if x.get("ok")]
    if len(arms_ok) == 2:
        a, b = arms_ok
        shared = set(a["lp"]) & set(b["lp"])
        dmax = max((abs(a["lp"][k] - b["lp"][k]) for k in shared), default=None)
        sa, sb = a.get("seq") or [], b.get("seq") or []
        same_upto = 0
        for x, y in zip(sa, sb):
            if x.get("id") == y.get("id"):
                same_upto += 1
            else:
                break
        print(json.dumps({
            "prompt_n": a["prompt_n"],
            "top1_same": a["top1_id"] == b["top1_id"],
            "dense_top1": [a["top1_id"], a["top1_tok"]],
            "qsa_top1": [b["top1_id"], b["top1_tok"]],
            "max_abs_dlogp": None if dmax is None else round(dmax, 6),
            "identical": dmax is not None and dmax == 0.0,
            "steps_generated": [len(sa), len(sb)],
            "same_upto_step": same_upto,
            "dense_seq": [x["id"] for x in sa],
            "qsa_seq": [x["id"] for x in sb],
        }), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
