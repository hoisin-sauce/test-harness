"""Test-development task: write pytest tests for existing helpers, one symbol
per call, against a large stable prefix so prompt caching does the work.

Per step:  prompt = [stable prefix][TARGET SYMBOL: name][instruction]
           -> code -> appended to a generated test file -> pytest
Then a validity pass: the target symbol is monkeypatched to raise; at least one
generated test must fail, otherwise the tests are vacuous.

Records llama.cpp's own prompt_n per step, which is the direct cache evidence
(should collapse to the size of the delta after step 1).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
REPO = Path(r"Z:\ivy-harness\research\bench\whack-26")
WHACK_PY = REPO / ".venv" / "Scripts" / "python.exe"
ROCM = ROOT / "buildchain" / "rocm-venv" / "Lib" / "site-packages" / "_rocm_sdk_devel"
EXE = ROOT / "tools" / "llama-b13077-rocm" / "llama-server.exe"
MDIR = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS"
MODEL = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = MDIR / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
PORT = 8083
URL = f"http://127.0.0.1:{PORT}"
MODULE = "whack26.research.pipeline"
SRC = REPO / "whack26" / "research" / "pipeline.py"
CONFTEST = REPO / "tests" / "conftest.py"

SYMBOLS = os.environ.get("TDEV_SYMBOLS", "_short_query,_valid_query").split(",")
RUN_DIR = ROOT / "buildchain" / "tdev_runs" / time.strftime("%Y%m%d-%H%M%S")
CACHE_RAM = os.environ.get("TDEV_CRAM", "4096")
CTK = os.environ.get("TDEV_CTK", "f16")
CTV = os.environ.get("TDEV_CTV", "f16")


def build_prefix():
    system = (
        "You are a Python test author. Write pytest tests for the given symbol of "
        "whack26.research.pipeline. Use plain asserts, import from whack26.research.pipeline, "
        "and cover normal and edge cases. Return only Python code."
    )
    src = SRC.read_text(encoding="utf-8", errors="replace")
    conf = CONFTEST.read_text(encoding="utf-8", errors="replace")[:4000] if CONFTEST.exists() else ""
    return (
        system
        + "\n\n# ===== whack26/research/pipeline.py =====\n" + src
        + "\n\n# ===== tests/conftest.py (excerpt) =====\n" + conf
    )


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


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def complete(prompt, max_tokens=400):
    req = urllib.request.Request(
        URL + "/completion",
        data=json.dumps({"prompt": prompt, "n_predict": max_tokens,
                         "temperature": 0.2, "top_k": 20, "top_p": 0.95,
                         "stream": False, "cache_prompt": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t = time.time()
    d = {}
    err = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            raw = r.read().decode("utf-8", "replace")
        d = json.loads(raw)
        if not isinstance(d, dict):
            err = "completion response is not a JSON object"
            d = {}
        elif d.get("error"):
            err = f"completion error: {str(d.get('error'))[:160]}"
    except Exception as exc:
        err = f"completion failed: {exc}"
        d = {}
    tm = d.get("timings") if isinstance(d.get("timings"), dict) else {}
    content = d.get("content")
    if not isinstance(content, str):
        if err is None:
            err = "completion response missing content"
        content = ""
    elif not content.strip():
        if err is None:
            err = "completion response has empty content"
        content = ""
    meta = {
        "wall_s": round(time.time() - t, 2),
        "prompt_n": tm.get("prompt_n"),
        "prefill_tok_s": round(_num(tm.get("prompt_per_second")), 1),
        "decode_tok_s": round(_num(tm.get("predicted_per_second")), 1),
        "tokens": tm.get("predicted_n"),
    }
    if err:
        meta["error"] = err[:200]
    return content, meta


def clean_code(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"```(?:python)?", "", text).replace("```", "")
    starts = [i for i in (text.find("import "), text.find("from whack26")) if i >= 0]
    i = min(starts) if starts else -1
    return text[i:].strip() if i >= 0 else text.strip()


def run_pytest(dirpath, extra_env=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    p = subprocess.run([str(WHACK_PY), "-m", "pytest", "-q", "-p", "no:cacheprovider", "."],
                       cwd=str(dirpath), env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    tail = [l for l in p.stdout.splitlines() if l.strip()][-1:] or [""]
    return p.returncode, tail[0]


def main():
    if not SRC.exists():
        print(json.dumps({"ok": False, "err": "pipeline.py missing"}))
        return 2
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    test_file = RUN_DIR / "test_generated_pipeline.py"
    test_file.write_text("from whack26.research.pipeline import *  # noqa\n\n", encoding="utf-8")

    conftest_fault = RUN_DIR / "conftest.py"
    conftest_fault.write_text(
        "import os\n"
        "def pytest_sessionstart(session):\n"
        "    name = os.environ.get('TDEV_FAULT')\n"
        "    if not name:\n"
        "        return\n"
        "    import whack26.research.pipeline as p\n"
        "    def boom(*a, **k):\n"
        "        raise AssertionError('injected fault')\n"
        "    setattr(p, name, boom)\n", encoding="utf-8")

    prefix = build_prefix()
    cmd = [str(EXE), "-m", str(MODEL), "--ple", str(PLE),
           "-ngl", "99", "-dev", "ROCm0", "-mg", "0", "--fit", "off",
           "-c", "32768", "-fa", "on", "-ctk", CTK, "-ctv", CTV,
           "-ub", "256", "-b", os.environ.get("TDEV_B", "512"), "-np", "1", "--jinja",
           "--cache-ram", CACHE_RAM,
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
           "--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ)
    env["PATH"] = f"{ROCM / 'bin'};{ROCM / 'lib' / 'llvm' / 'bin'};{env['PATH']}"
    log = RUN_DIR / "server.log"
    rows = []
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_health():
                print(json.dumps({"ok": False, "err": "server failed"}))
                return 3
            for sym in SYMBOLS:
                sym = sym.strip()
                task = (f"\n\n# TARGET SYMBOL: {sym}\n"
                        f"Write 1-3 pytest tests for `{sym}` in {MODULE}.\n"
                        f"Return only Python code.\n")
                code, meta = complete(prefix + task)
                code = clean_code(code)
                if meta.get("error") or not code.strip():
                    rows.append({"symbol": sym, **meta, "pytest_rc": None, "pytest": "",
                                 "fault_rc": None, "fault": "",
                                 "error": meta.get("error") or "empty generated code"})
                    print(json.dumps(rows[-1]), flush=True)
                    continue
                with open(test_file, "a", encoding="utf-8") as f:
                    f.write("\n\n" + code + "\n")
                rc, tail = run_pytest(RUN_DIR)
                rc_f, tail_f = (None, "")
                if rc == 0:
                    rc_f, tail_f = run_pytest(RUN_DIR, {"TDEV_FAULT": sym})
                rows.append({"symbol": sym, **meta, "pytest_rc": rc, "pytest": tail,
                             "fault_rc": rc_f, "fault": tail_f})
                print(json.dumps(rows[-1]), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

    out = {"ok": True, "run_dir": str(RUN_DIR), "prefix_chars": len(prefix),
           "steps": len(rows),
           "prompt_n_total": sum(r.get("prompt_n") or 0 for r in rows),
           "prompt_tokens_if_uncached": (len(prefix) // 4) * len(rows),
           "passed": sum(1 for r in rows if r["pytest_rc"] == 0),
           "nonvacuous": sum(1 for r in rows
                             if r["pytest_rc"] == 0 and r["fault_rc"] == 1),
           "rows": rows}
    (RUN_DIR / "result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
