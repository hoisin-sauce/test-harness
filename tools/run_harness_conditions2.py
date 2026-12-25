"""Per-seq KV follow-up: same-build comparison of built-in MTP vs DFlash2 Q4_K."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402

BASALT_EXE = ROOT / "buildchain" / "build-hip-basalt-bundle" / "llama-server.exe"
KVC_EXE = ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"
Q4K = ROOT / "buildchain" / "stq_bench" / "dflash2_q4k.gguf"
MODEL = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
REAL_MSGS = json.loads((ROOT / "results" / "prompt_dumps_t20" / "prompt_00003.json").read_text(encoding="utf-8"))
REAL_PREFIX = "\n\n".join(m.get("content", "") for m in REAL_MSGS)
REAL_PROMPT = (REAL_PREFIX + "\n\nBRANCH:\nAgent 0: write the single JSON edit object for this file now."
               "\n\nReply with ONE short sentence. {")
OUT = ROOT / "buildchain" / "basalt_bench" / "harnesscond2"
OUT.mkdir(parents=True, exist_ok=True)

prev = ROOT / "buildchain" / "basalt_bench" / "harnesscond" / "result.json"
if prev.exists() and not (OUT.parent / "harnesscond" / "result_unified.json").exists():
    shutil.copyfile(prev, OUT.parent / "harnesscond" / "result_unified.json")

PER_SEQ = {
    "HARNESS_KV_UNIFIED": "0", "HARNESS_CTX": "262144", "HARNESS_NP": "10",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
}
NOSPEC = dict(PER_SEQ, HARNESS_MTP="0", HARNESS_SPEC_TYPE="", HARNESS_SERVER_ARGS="")
MTP = dict(PER_SEQ, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-mtp", HARNESS_SERVER_ARGS="")
DFLASH = dict(PER_SEQ, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-dflash2",
              HARNESS_DRAFT_N="2", HARNESS_SERVER_ARGS=f"-md {Q4K.as_posix()}")
PROD_TUNED = {
    "HARNESS_KV_UNIFIED": "1", "HARNESS_CTX": "131072", "HARNESS_NP": "8",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
    "HARNESS_MTP": "1", "HARNESS_SPEC_TYPE": "draft-mtp", "HARNESS_DRAFT_N": "8",
    "HARNESS_CTK": "q8_0", "HARNESS_CTV": "q5_1", "GGML_KVC_ATTN": "1",
    "HARNESS_SERVER_ARGS": "--spec-draft-type-k q8_0 --spec-draft-type-v q5_1 --spec-draft-n-ubatch 64",
}

CONFIGS = [
    ("b_nospec_ps", BASALT_EXE, dict(NOSPEC)),
    ("b_mtp3_ps", BASALT_EXE, dict(MTP, HARNESS_DRAFT_N="3")),
    ("b_mtp8_ps", BASALT_EXE, dict(MTP, HARNESS_DRAFT_N="8")),
    ("k_nospec_ps", KVC_EXE, dict(NOSPEC)),
    ("k_mtp3_ps", KVC_EXE, dict(MTP, HARNESS_DRAFT_N="3")),
    ("k_mtp8_ps", KVC_EXE, dict(MTP, HARNESS_DRAFT_N="8")),
    ("k_dflash22_q4k_ps", KVC_EXE, dict(DFLASH)),
    ("k_dflash23_q4k_ps", KVC_EXE, dict(DFLASH, HARNESS_DRAFT_N="3")),
    ("k_mtp8_ps_tuned", KVC_EXE, dict(PROD_TUNED)),
]

results = []
for name, exe, over in CONFIGS:
    for k in list(os.environ):
        if k.startswith("HARNESS_") or k == "GGML_KVC_ATTN":
            del os.environ[k]
    env = {
        "HARNESS_EXE": str(exe),
        "HARNESS_MODEL": str(MODEL),
        "HARNESS_PLE": str(PLE),
        "HARNESS_REQUEST_QUEUE": "1",
        "HARNESS_STOP_AT_JSON": "1",
    }
    env.update(over)
    os.environ.update(env)
    ta.EXEC_EXE = exe
    log = OUT / "server" / name
    log.parent.mkdir(parents=True, exist_ok=True)
    rt = ta.SharedRuntime.from_env(log=log)
    rec = {"name": name, "exe": str(exe), "env": over}
    try:
        print(f"=== START {name} exe={'kvc' if exe == KVC_EXE else 'basalt'} ===", flush=True)
        rt.start()
        r = ta._post(rt.port, REAL_PROMPT, 512, timeout=1800.0, slot=0)
        tm = r.get("timings") or {}
        rep = {
            "predicted_n": tm.get("predicted_n"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "prompt_n": tm.get("prompt_n"),
            "prompt_per_second": tm.get("prompt_per_second"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted"),
            "content_head": (r.get("content") or "")[:100],
            "error": r.get("error"),
        }
        rec["result"] = rep
        print("RESULT", json.dumps({"name": name, **rep}), flush=True)
    except Exception as e:
        rec["error"] = repr(e)
        print("ERROR", name, repr(e), flush=True)
    finally:
        try:
            rt.stop()
        except Exception as e:
            print("STOP ERR", name, repr(e), flush=True)
        time.sleep(2)
    results.append(rec)
    (OUT / "result.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("WROTE", OUT / "result.json", flush=True)
