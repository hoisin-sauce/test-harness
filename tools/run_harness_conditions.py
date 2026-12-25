"""Probe production-harness conditions where the model produced >60 tok/s.

Compares, under identical prompts and harness flags:
  - basalt bundle vs production kvc-opt build
  - no-spec vs built-in MTP (no -md draft file) depth 3/8
  - DFlash2 Q4_K depth 2 (per-seq KV, because unified KV is broken for DFlash2)
  - real T20 raw prompt (same prompt as the earlier DFlash2 A/B) and the
    synthetic 7K repeated prompt used by the 108.87 tok/s benchmark family.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import make_prefix  # noqa: E402

BASALT_EXE = ROOT / "buildchain" / "build-hip-basalt-bundle" / "llama-server.exe"
KVC_EXE = ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"
Q4K = ROOT / "buildchain" / "stq_bench" / "dflash2_q4k.gguf"
MODEL = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PLE = ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
REAL_MSGS = json.loads((ROOT / "results" / "prompt_dumps_t20" / "prompt_00003.json").read_text(encoding="utf-8"))
REAL_PREFIX = "\n\n".join(m.get("content", "") for m in REAL_MSGS)
REAL_PROMPT = (REAL_PREFIX + "\n\nBRANCH:\nAgent 0: write the single JSON edit object for this file now."
               "\n\nReply with ONE short sentence. {")
SYNTH_PREFIX = make_prefix(7800, "agents-7k-same-context")
SYNTH_PROMPT = (SYNTH_PREFIX + "\n\nBRANCH:\nAgent 0: explain one benefit of shared cached prefixes."
                "\n\nReply with ONE short sentence. {")
OUT = ROOT / "buildchain" / "basalt_bench" / "harnesscond"
OUT.mkdir(parents=True, exist_ok=True)


def post_raw(port: int, prompt: str, n_predict: int = 512) -> dict:
    r = ta._post(port, prompt, n_predict, timeout=1800.0, slot=0)
    tm = r.get("timings") or {}
    return {
        "predicted_n": tm.get("predicted_n"),
        "predicted_per_second": tm.get("predicted_per_second"),
        "prompt_n": tm.get("prompt_n"),
        "prompt_per_second": tm.get("prompt_per_second"),
        "draft_n": tm.get("draft_n"),
        "draft_n_accepted": tm.get("draft_n_accepted"),
        "content_head": (r.get("content") or "")[:100],
        "error": r.get("error"),
    }


PROD = {
    "HARNESS_KV_UNIFIED": "1", "HARNESS_CTX": "131072", "HARNESS_NP": "8",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
}
PROD_MT = dict(PROD, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-mtp", HARNESS_SERVER_ARGS="")
PROD_NOSPEC = dict(PROD, HARNESS_MTP="0", HARNESS_SPEC_TYPE="", HARNESS_SERVER_ARGS="")
BENCH7K = {
    "HARNESS_KV_UNIFIED": "1", "HARNESS_CTX": "262144", "HARNESS_NP": "10",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
}
DFLASH = {
    "HARNESS_KV_UNIFIED": "0", "HARNESS_CTX": "262144", "HARNESS_NP": "10",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
    "HARNESS_MTP": "1", "HARNESS_SPEC_TYPE": "draft-dflash2", "HARNESS_DRAFT_N": "2",
    "HARNESS_SERVER_ARGS": f"-md {Q4K.as_posix()}",
}

CONFIGS = [
    # name, exe, env overrides, prompt kind
    ("basalt_nospec_real", BASALT_EXE, dict(PROD_NOSPEC, HARNESS_DRAFT_N="8"), "real"),
    ("basalt_mtp3_real", BASALT_EXE, dict(PROD_MT, HARNESS_DRAFT_N="3"), "real"),
    ("basalt_mtp8_real", BASALT_EXE, dict(PROD_MT, HARNESS_DRAFT_N="8"), "real"),
    ("kvc_nospec_real", KVC_EXE, dict(PROD_NOSPEC, HARNESS_DRAFT_N="8"), "real"),
    ("kvc_mtp3_real", KVC_EXE, dict(PROD_MT, HARNESS_DRAFT_N="3"), "real"),
    ("kvc_mtp8_real", KVC_EXE, dict(PROD_MT, HARNESS_DRAFT_N="8"), "real"),
    ("basalt_dflash22_q4k_real", BASALT_EXE, dict(DFLASH), "real"),
    ("basalt_mtp8_synth", BASALT_EXE, dict(BENCH7K, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-mtp",
                                           HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "synth"),
    ("kvc_mtp8_synth", KVC_EXE, dict(BENCH7K, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-mtp",
                                     HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "synth"),
    ("kvc_nospec_synth", KVC_EXE, dict(BENCH7K, HARNESS_MTP="0", HARNESS_SPEC_TYPE="",
                                       HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "synth"),
]

results = []
for name, exe, over, kind in CONFIGS:
    for k in list(os.environ):
        if k.startswith("HARNESS_"):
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
    rec = {"name": name, "exe": str(exe), "env": over, "kind": kind}
    try:
        print(f"=== START {name} kind={kind} exe={exe.name} ===", flush=True)
        rt.start()
        rep = post_raw(rt.port, REAL_PROMPT if kind == "real" else SYNTH_PROMPT, 512)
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
