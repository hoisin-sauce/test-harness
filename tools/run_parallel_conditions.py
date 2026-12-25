"""Parallel (k=6) performance under production vs basalt/per-seq conditions."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
REAL_SUFFIX = "Agent {i}: write the single JSON edit object for this file now."
SYNTH_PREFIX = make_prefix(7800, "agents-7k-same-context")
SYNTH_SUFFIX = "Agent {i}: explain one benefit of shared cached prefixes."
OUT = ROOT / "buildchain" / "basalt_bench" / "harnessparallel"
OUT.mkdir(parents=True, exist_ok=True)
DECODE = 512
K = 6

UNIFIED_PROD = {
    "HARNESS_KV_UNIFIED": "1", "HARNESS_CTX": "131072", "HARNESS_NP": "8",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
}
UNIFIED_7K = {
    "HARNESS_KV_UNIFIED": "1", "HARNESS_CTX": "262144", "HARNESS_NP": "10",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
}
PER_SEQ = {
    "HARNESS_KV_UNIFIED": "0", "HARNESS_CTX": "262144", "HARNESS_NP": "10",
    "HARNESS_CACHE_RAM": "0", "HARNESS_PROFILE": "throughput",
    "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
}

CONFIGS = [
    ("kvc_prod_mtp8_real", KVC_EXE,
     dict(UNIFIED_PROD, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-mtp",
          HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "real"),
    ("kvc_prod_nospec_real", KVC_EXE,
     dict(UNIFIED_PROD, HARNESS_MTP="0", HARNESS_SPEC_TYPE="",
          HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "real"),
    ("kvc_prod_mtp8_synth", KVC_EXE,
     dict(UNIFIED_7K, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-mtp",
          HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "synth"),
    ("basalt_ps_nospec_real", BASALT_EXE,
     dict(PER_SEQ, HARNESS_MTP="0", HARNESS_SPEC_TYPE="",
          HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "real"),
    ("basalt_ps_mtp8_real", BASALT_EXE,
     dict(PER_SEQ, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-mtp",
          HARNESS_DRAFT_N="8", HARNESS_SERVER_ARGS=""), "real"),
    ("basalt_ps_dflash22_q4k_real", BASALT_EXE,
     dict(PER_SEQ, HARNESS_MTP="1", HARNESS_SPEC_TYPE="draft-dflash2",
          HARNESS_DRAFT_N="2", HARNESS_SERVER_ARGS=f"-md {Q4K.as_posix()}"), "real"),
]


def run_branch(port, slot, prefix, suffix, decode):
    prompt = prefix + "\n\nBRANCH:\n" + suffix + "\n\nReply with ONE short sentence. {"
    t0 = time.time()
    res = ta._post(port, prompt, decode, timeout=1800.0, slot=slot)
    wall = time.time() - t0
    tm = res.get("timings") or {}
    return {
        "slot": slot, "wall_s": round(wall, 3),
        "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
        "predicted_n": tm.get("predicted_n"),
        "predicted_per_second": tm.get("predicted_per_second"),
        "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
        "content_head": (res.get("content") or "")[:80],
    }


results = []
for name, exe, over, kind in CONFIGS:
    for k in list(os.environ):
        if k.startswith("HARNESS_") or k == "GGML_KVC_ATTN":
            del os.environ[k]
    env = {
        "HARNESS_EXE": str(exe), "HARNESS_MODEL": str(MODEL), "HARNESS_PLE": str(PLE),
        "HARNESS_REQUEST_QUEUE": "1", "HARNESS_STOP_AT_JSON": "1",
    }
    env.update(over)
    os.environ.update(env)
    ta.EXEC_EXE = exe
    prefix = REAL_PREFIX if kind == "real" else SYNTH_PREFIX
    suffix_tpl = REAL_SUFFIX if kind == "real" else SYNTH_SUFFIX
    np = int(over.get("HARNESS_NP", "10"))
    log = OUT / "server" / name
    log.parent.mkdir(parents=True, exist_ok=True)
    rt = ta.SharedRuntime.from_env(log=log)
    rec = {"name": name, "exe": str(exe), "env": over, "kind": kind, "k": K, "decode": DECODE}
    try:
        print(f"=== START {name} k={K} ===", flush=True)
        rt.start()
        for slot in range(np):
            try:
                ta.slot_action(rt.port, slot, "erase", "", timeout=60.0)
            except Exception:
                pass
        basefile = f"{name}_{hashlib.sha256(prefix.encode()).hexdigest()[:10]}.bin"
        slots = list(range(K))
        t_prime = time.time()
        fan = ta.prime_base_for_slots(rt.port, 0, slots[1:], prefix, basefile, use_fork=True)
        prime_wall = time.time() - t_prime
        t_gen = time.time()
        with ThreadPoolExecutor(max_workers=K) as ex:
            rows = list(ex.map(lambda i: run_branch(rt.port, slots[i], prefix,
                                                    suffix_tpl.format(i=i), DECODE), range(K)))
        gen_wall = time.time() - t_gen
        pred_ns = [r.get("predicted_n") or 0 for r in rows]
        rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
        dec_ms = [float(r.get("predicted_n") or 0.0) / max(float(r.get("predicted_per_second") or 1.0), 1e-9) * 1000.0
                  for r in rows]
        dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
        rec.update({
            "prime_wall_s": round(prime_wall, 3), "fork_mode": fan.get("mode"),
            "fork_ok": [f.get("ok") for f in fan.get("fork") or []],
            "prime_prompt_n": (fan.get("prime") or {}).get("prompt_n"),
            "gen_wall_s": round(gen_wall, 3), "predicted_n_sum": sum(pred_ns),
            "mean_agent_decode_tok_s": round(sum(rates) / len(rates), 2) if rates else None,
            "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None,
            "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2) if gen_wall > 0 else None,
            "draft_n_sum": sum((r.get("draft_n") or 0) for r in rows),
            "draft_accepted_sum": sum((r.get("draft_n_accepted") or 0) for r in rows),
            "rows": rows,
        })
        print("RESULT", json.dumps({kk: rec[kk] for kk in
              ("name", "prime_prompt_n", "fork_mode", "gen_wall_s", "predicted_n_sum",
               "mean_agent_decode_tok_s", "aggregate_decode_tok_s", "aggregate_wall_tok_s",
               "draft_n_sum", "draft_accepted_sum")}), flush=True)
        try:
            (rt.slot_save_dir / basefile).unlink()
        except OSError:
            pass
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
