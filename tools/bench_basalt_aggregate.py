"""Aggregate-decode benchmark: Basalt fork vs baseline build, spec arms.

Phase 1 of the Basalt-port investigation: does block drafting (MTP or DFlash2,
7 draft tokens verified in one pass) improve aggregate decode throughput on the
RX 9060 XT, and does the kernel/basalt-aggregate-decode fork hold parity with
the production kvc-opt build?

Matrix:
  builds: basalt fork bundle (default) + BASELINE_EXE (kvc-opt) if present
  arms:   nospec | mtp7 (draft-mtp, -md MTP drafter) | dflash27 (draft-dflash2, -md DFlash2 drafter)

Methodology (same as _agents_opt_probe.py): one shared 7.8K-token prefix primed
once and forked to K slots, K concurrent 512-token generations, q8_0 KV,
throughput profile. Reports pure aggregate decode tok/s and wall-inclusive
tok/s plus draft acceptance per arm.

Usage:
  python tools/bench_basalt_aggregate.py [prefix_tokens] [decode] [ks] [reps] [out_name]
Env overrides: HARNESS_EXE, BASELINE_EXE, HARNESS_CTX, HARNESS_NP, HARNESS_KV,
  MTP_DRAFT_GGUF, DFLASH2_DRAFT_GGUF
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault(
    "HARNESS_EXE",
    str(ROOT / "buildchain" / "build-hip-basalt-bundle" / "llama-server.exe"))
os.environ.setdefault(
    "BASELINE_EXE",
    str(ROOT / "buildchain" / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ.setdefault("HARNESS_PROFILE", "throughput")
# server load (12 GiB model off the network drive) can exceed the harness's
# default 600 s start wait under contention; the bench opts into 30 min
os.environ.setdefault("HARNESS_START_TIMEOUT", "1800")
# production KV config: per-sequence (kv-unified OFF). Unified KV + MTP shows
# zero draft acceptance on this model (no historical acceptance run used it).
os.environ.setdefault("HARNESS_KV_UNIFIED", os.environ.get("AGENT_KV_UNIFIED", "0"))
os.environ.setdefault("HARNESS_CTX", os.environ.get("AGENT_CTX", "262144"))
os.environ.setdefault("HARNESS_NP", os.environ.get("AGENT_NP", "10"))
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "1")

sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import make_prefix  # noqa: E402

MTP_DRAFT = Path(os.environ.get(
    "MTP_DRAFT_GGUF",
    str(ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "MTP" / "mtp-Qwen4-35B-A3B-Q4_K.gguf")))
DFLASH2_DRAFT = Path(os.environ.get(
    "DFLASH2_DRAFT_GGUF",
    str(ROOT / "models" / "qwen4-35b-a3b-iq2xxs" / "DFlash2" / "Qwen4-35B-A3B-DFlash2-Q8_0.gguf")))

DRAFT_N = int(os.environ.get("HARNESS_DRAFT_N", "7"))  # 7 draft tokens verified in one pass

# arm name -> (spec_type, drafter path); "nospec" runs with drafting off.
# Names encode the depth: mtp3/mtp7 -> draft-mtp at depth N, dflash23/dflash27 -> draft-dflash2.
def arm_config(arm: str) -> tuple[str | None, int]:
    if arm == "nospec":
        return None, 0
    for prefix, spec in (("mtp", "draft-mtp"), ("dflash2", "draft-dflash2")):
        if arm.startswith(prefix) and arm[len(prefix):].isdigit():
            return spec, int(arm[len(prefix):])
    raise ValueError(f"unknown arm {arm!r} (want nospec, mtp<N>, dflash2<N>)")


def gpuq_gpu(*args) -> int:
    """Cooperative scheduler calls (no-op outside a gpuq job). Never fatal at the call site."""
    if not os.environ.get("GPUQ_JOB_ID"):
        return 0
    gpuq = shutil.which("gpuq") or r"Z:\gpu-schedule\bin\gpuq.cmd"
    try:
        r = subprocess.run([gpuq, *args], check=False,
                           timeout=3900 if args and args[0] == "acquire" else 900,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"gpuq {' '.join(args)} -> rc {r.returncode}: "
                  f"{(r.stderr or r.stdout or '').strip()[:200]}", flush=True)
        return r.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"gpuq {' '.join(args)} failed (continuing): {exc}", flush=True)
        return 1


def branch(port, slot, prefix, suffix, decode):
    prompt = prefix + "\n\nBRANCH:\n" + suffix + "\n\nReply with ONE short sentence. {"
    t0 = time.time()
    res = ta._post(port, prompt, decode, timeout=1800.0, slot=slot)
    wall = time.time() - t0
    tm = res.get("timings") or {}
    return {"slot": slot, "wall_s": round(wall, 3),
            "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
            "predicted_n": tm.get("predicted_n"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted")}


def run_arm(build_name, exe, arm, prefix, ks, decode, reps, out_rows,
            suffix_tpl="Agent {i}: explain one benefit of shared cached prefixes. Reply with ONE short sentence. {"):
    """One (build, arm): configure env, start runtime, sweep ks and reps."""
    spec_type, depth = arm_config(arm)
    os.environ["HARNESS_EXE"] = exe
    os.environ["HARNESS_MTP"] = "1" if spec_type else "0"
    os.environ["HARNESS_DRAFT_N"] = str(depth)
    if spec_type == "draft-mtp":
        os.environ["HARNESS_SERVER_ARGS"] = f"-md {MTP_DRAFT.as_posix()}"
    elif spec_type == "draft-dflash2":
        os.environ["HARNESS_SERVER_ARGS"] = f"-md {DFLASH2_DRAFT.as_posix()}"
    else:
        os.environ.pop("HARNESS_SPEC_TYPE", None)
        os.environ.pop("HARNESS_SERVER_ARGS", None)
    if spec_type:
        os.environ["HARNESS_SPEC_TYPE"] = spec_type
    # radix dimension: RADIX=off (default) | cacheram (native --cache-ram) | blocktable (kvc fork only)
    radix = os.environ.get("RADIX", "off").strip().lower()
    if radix == "cacheram":
        os.environ["HARNESS_CACHE_RAM"] = os.environ.get("RADIX_CACHE_RAM", "8192")
        os.environ.pop("HARNESS_BLOCK_TABLE", None)
        os.environ.pop("LLAMA_KV_BLOCK_TABLE", None)
    elif radix == "blocktable":
        if build_name == "basalt":
            raise RuntimeError("RADIX=blocktable: LLAMA_KV_BLOCK_TABLE is not in the basalt tree")
        os.environ["HARNESS_BLOCK_TABLE"] = "1"
        os.environ["LLAMA_KV_BLOCK_TABLE"] = "1"
        os.environ["HARNESS_CACHE_RAM"] = "0"
    else:
        os.environ["HARNESS_CACHE_RAM"] = "0"
        os.environ.pop("HARNESS_BLOCK_TABLE", None)
        os.environ.pop("LLAMA_KV_BLOCK_TABLE", None)

    np = int(os.environ.get("HARNESS_NP", "10"))
    log = ROOT / "buildchain" / "basalt_bench" / "server" / f"{build_name}_{arm}"
    rt = ta.SharedRuntime.from_env(log=log)
    try:
        # The job holds its GPU reservation for the whole run: do not yield
        # before server loads (loads are ~10-40 s, inside the idle grace; the
        # scheduler allows only one yielded job at a time and deferred
        # startup is disabled).
        rt.start()
        for rep in range(reps):
            for k in ks:
                if k >= np:
                    raise SystemExit(f"agents k={k} >= slots np={np}")
                for slot in range(np):
                    try:
                        ta.slot_action(rt.port, slot, "erase", "", timeout=60.0)
                    except Exception:
                        pass
                basefile = (f"{build_name}_{arm}_{rep}_{k}_"
                            f"{hashlib.sha256(prefix.encode()).hexdigest()[:10]}.bin")
                slots = list(range(k))
                t_prime = time.time()
                fan = ta.prime_base_for_slots(rt.port, 0, slots[1:], prefix, basefile,
                                              use_fork=True)
                prime_wall = time.time() - t_prime
                t_gen = time.time()
                with ThreadPoolExecutor(max_workers=k) as ex:
                    rows = list(ex.map(
                        lambda i: branch(rt.port, slots[i], prefix,
                                         suffix_tpl.format(i=i),
                                         decode),
                        range(k)))
                gen_wall = time.time() - t_gen
                pred_ns = [r.get("predicted_n") or 0 for r in rows]
                dec_rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
                dec_ms = [float(r.get("predicted_n") or 0.0)
                          / max(float(r.get("predicted_per_second") or 1.0), 1e-9) * 1000.0
                          for r in rows]
                dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
                rec = {"build": build_name, "arm": arm, "rep": rep, "agents": k,
                       "exe": exe,
                       "prime_wall_s": round(prime_wall, 3),
                       "gen_wall_s": round(gen_wall, 3),
                       "prime_prompt_n": (fan.get("prime") or {}).get("prompt_n"),
                       "fork_ok": [f.get("ok") for f in fan.get("fork") or []],
                       "predicted_n_sum": sum(pred_ns),
                       "mean_agent_decode_tok_s": round(sum(dec_rates) / len(dec_rates), 2)
                       if dec_rates else None,
                       "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2)
                       if dec_wall > 0 else None,
                       "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2)
                       if gen_wall > 0 else None,
                       "draft_n_sum": sum((r.get("draft_n") or 0) for r in rows),
                       "draft_accepted_sum": sum((r.get("draft_n_accepted") or 0) for r in rows),
                       "draft_n": DRAFT_N if arm != "nospec" else 0,
                       "rows": rows}
                out_rows.append(rec)
                print("ARM", json.dumps({kk: rec[kk] for kk in
                                         ("build", "arm", "rep", "agents", "gen_wall_s",
                                          "predicted_n_sum", "mean_agent_decode_tok_s",
                                          "aggregate_decode_tok_s", "aggregate_wall_tok_s",
                                          "draft_n_sum", "draft_accepted_sum")}), flush=True)
                try:
                    (rt.slot_save_dir / basefile).unlink()
                except OSError:
                    pass
    finally:
        rt.stop()


def main():
    prefix_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 7800
    decode = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    ks = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "6").split(",") if x.strip()]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    out_name = sys.argv[5] if len(sys.argv) > 5 else "basalt_aggregate.json"

    prompt_file = os.environ.get("PROMPT_FILE", "").strip()
    if prompt_file:
        # a real harness prompt dump: JSON list of {role, content} messages
        raw = json.loads(Path(prompt_file).read_text(encoding="utf-8"))
        prefix = "\n\n".join(m.get("content", "") for m in raw)
        max_chars = prefix_tokens * 4
        if len(prefix) > max_chars:
            prefix = prefix[:max_chars]
        print(f"PROMPT_FILE {prompt_file}: {len(prefix)} chars (cap {max_chars})", flush=True)
        suffix_tpl = "Agent {i}: write the single JSON edit object for this file now."
    else:
        prefix = make_prefix(prefix_tokens, "basalt-aggregate")
        suffix_tpl = "Agent {i}: explain one benefit of shared cached prefixes. Reply with ONE short sentence. {"
    builds = [("basalt", os.environ["HARNESS_EXE"])]
    if Path(os.environ["BASELINE_EXE"]).exists() and os.environ.get("WITH_BASELINE", "1") != "0":
        builds.append(("baseline", os.environ["BASELINE_EXE"]))
    arms = [a for a in os.environ.get("ARMS", "nospec,mtp7,dflash27").split(",") if a.strip()]

    out = ROOT / "buildchain" / "basalt_bench" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {"prefix_tokens": prefix_tokens, "decode": decode, "ks": ks, "reps": reps,
               "draft_n": DRAFT_N, "mtp_draft": str(MTP_DRAFT), "dflash2_draft": str(DFLASH2_DRAFT),
               "builds": [b for b, _ in builds], "rows": []}
    for build_name, exe in builds:
        for arm in arms:
            spec_type, depth = arm_config(arm)
            if spec_type == "draft-mtp" and not MTP_DRAFT.exists():
                print("SKIP", arm, "(no drafter)", flush=True)
                continue
            if spec_type == "draft-dflash2" and not DFLASH2_DRAFT.exists():
                print("SKIP", arm, "(no drafter)", flush=True)
                continue
            try:
                run_arm(build_name, exe, arm, prefix, ks, decode, reps, results["rows"],
                        suffix_tpl=suffix_tpl)
            except Exception as exc:  # keep the matrix going if one build/arm fails
                results["rows"].append({"build": build_name, "arm": arm, "error": repr(exc)})
                print("ERROR", build_name, arm, repr(exc), flush=True)
            out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
