"""Generic model speed matrix: prefill/decode for arbitrary GGUF models on a
given llama-server build.

Config file (JSON list):
  [{"label": "...", "model": "path.gguf", "ctx": 32768, "chars": 12000,
    "exe": "ours"|"base", "ple": "path" (optional), "spec": "draft-mtp"|"none"}]
"""
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
OURS = ROOT / "buildchain" / "build-hip-9b2-bundle-mmq" / "llama-server.exe"
BASE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
PORT = 8090
URL = f"http://127.0.0.1:{PORT}"

SRC_FILES = [
    ROOT.parent / "whack-26" / "whack26" / "research" / "pipeline.py",
    ROOT.parent / "whack-26" / "whack26" / "research" / "errors.py",
]


def corpus(n_chars):
    chunk = "\n\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in SRC_FILES if p.exists())
    reps = (n_chars // max(1, len(chunk))) + 1
    return (chunk * reps)[:n_chars]


def wait_health(proc, log_path, timeout=360, url=URL):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            try:
                return False, open(log_path, encoding="utf-8",
                                   errors="replace").read()[-600:]
            except OSError:
                return False, "process exited"
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r:
                if r.status == 200:
                    return True, ""
        except Exception:
            time.sleep(1)
    return False, "health timeout"


def start_coresident(c, env):
    """Load a second model (e.g. the 9B planner) so it competes for VRAM.

    This reproduces the two-agent harness residency, where the planner stays
    resident while the executor decodes.
    """
    spec = c["coresident"]
    port = PORT + 2
    cmd = [
        str(Path(spec["exe_path"])), "-m", spec["model"],
        "-ngl", str(spec.get("ngl", 99)), "-dev", "ROCm0", "-mg", "0",
        "--fit", "off", "-c", str(spec.get("ctx", 12288)), "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", str(spec.get("ub", 128)), "-b", str(spec.get("b", 2048)),
        "-np", "1", "--jinja", "--cache-ram", "0",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    log_path = ROOT / "buildchain" / f"coresident-{c['label']}.log"
    fh = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=str(Path(spec["exe_path"]).parent),
                            stdout=fh, stderr=subprocess.STDOUT, env=env)
    ok, err = wait_health(proc, str(log_path), url=f"http://127.0.0.1:{port}")
    if not ok:
        proc.kill()
        fh.close()
        raise RuntimeError(f"coresident model failed to load: {err[-300:]}")
    return proc, fh


def run(c):
    exe = Path(c["exe_path"]) if c.get("exe_path") else (
        OURS if c.get("exe", "ours") == "ours" else BASE)
    model = Path(c["model"])
    cmd = [
        str(exe), "-m", str(model),
        "-ngl", str(c.get("ngl", 99)), "-dev", "ROCm0", "-mg", "0", "--fit", "off",
        "-c", str(c.get("ctx", 32768)), "-fa", "on",
        "-ctk", c.get("ctk", "q8_0"), "-ctv", c.get("ctv", "q8_0"),
        "-ub", str(c.get("ub", 2048)), "-b", str(c.get("b", 8192)),
        "-np", "1", "--jinja",
        "--alias", "probe", "--cache-ram", "0",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    if c.get("load_mode"):
        cmd += ["-lm", str(c["load_mode"])]
    if c.get("ple"):
        cmd += ["--ple", c["ple"]]
    if c.get("kvu"):
        cmd += ["--kv-unified"]
    spec = c.get("spec", "none")
    if spec and spec != "none":
        cmd += ["--spec-type", spec, "--spec-draft-n-max", str(c.get("draft_n", 3))]
        if c.get("draft_p_min") is not None:
            cmd += ["--spec-draft-p-min", str(c["draft_p_min"])]
    if c.get("threads"):
        cmd += ["-t", str(c["threads"])]
    if c.get("topk"):
        cmd += ["--override-kv", "qwen4exp.expert_used_count=int:%d" % int(c["topk"])]
    log_path = ROOT / "buildchain" / f"model-{c['label']}.log"
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    for k, v in (c.get("env") or {}).items():
        env[str(k)] = str(v)
    co = None
    if c.get("coresident"):
        co = start_coresident(c, env)
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
            proc = subprocess.Popen(cmd, cwd=str(exe.parent), stdout=fh,
                                    stderr=subprocess.STDOUT, env=env)
            try:
                t0 = time.time()
                ok, err = wait_health(proc, log_path)
                if not ok:
                    return {"label": c["label"], "ok": False, "error": err[-400:]}
                load_s = round(time.time() - t0, 2)
                if c.get("prime"):
                    # prime the prefix, then measure a long generation on it, so the
                    # op totals are decode-dominated instead of prefill-dominated
                    pre = urllib.request.Request(
                        URL + "/completion",
                        data=json.dumps({
                            "prompt": corpus(c.get("chars", 12000)),
                            "n_predict": 1, "temperature": 0.0, "top_k": 1,
                            "stream": False, "cache_prompt": True,
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(pre, timeout=3600) as r:
                        r.read()
                prompt_text = corpus(c.get("chars", 12000))
                if c.get("prime"):
                    prompt_text += "\n\nContinue the code:\n"
                body = {
                    "prompt": prompt_text,
                    "n_predict": c.get("n_predict", 128),
                    "temperature": 0.0, "top_k": 1, "stream": False,
                    "cache_prompt": bool(c.get("prime")),
                }
                if c.get("req_draft_n") is not None:
                    # flat dotted key: the server schema uses data.contains(name)
                    body["speculative.n_max"] = int(c["req_draft_n"])
                req = urllib.request.Request(
                    URL + "/completion",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                t = time.time()
                try:
                    with urllib.request.urlopen(req, timeout=3600) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    # a rejected request is a result (e.g. an invalid field value)
                    return {"label": c["label"], "ok": False,
                            "error": f"HTTP {exc.code}: {exc.read()[:200].decode(errors='replace')}"}
                tm = data.get("timings", {})
                txt = data.get("content") or ""
                return {
                    "label": c["label"], "ok": True, "load_s": load_s,
                    "wall_s": round(time.time() - t, 1),
                    "prompt_n": tm.get("prompt_n"),
                    "prefill_tok_s": round(tm.get("prompt_per_second") or 0, 1),
                    "decode_tok_s": round(tm.get("predicted_per_second") or 0, 2),
                    "predicted_n": tm.get("predicted_n"),
                    "content_sha": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
                    "content_head": txt[:60],
                }
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
    finally:
        if co is not None:
            co[0].terminate()
            try:
                co[0].wait(timeout=30)
            except subprocess.TimeoutExpired:
                co[0].kill()
            co[1].close()


if __name__ == "__main__":
    cfgs = json.loads(Path(os.environ["MATRIX_CONFIGS"]).read_text(encoding="utf-8"))
    for c in cfgs:
        print(json.dumps(run(c)), flush=True)
