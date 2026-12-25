"""Sweep agent count and MTP draft depth for aggregate decode throughput.

7K prompt, 512-token generations, q8 KV, throughput profile, npar=10, one
shared primed context forked to K slots per arm.  Reports aggregate decode
tok/s (pure decode) and wall-inclusive tok/s.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"))
os.environ.setdefault("HARNESS_PROFILE", "throughput")
os.environ.setdefault("HARNESS_KV_UNIFIED", "1")
os.environ.setdefault("HARNESS_MTP", "1")
os.environ["HARNESS_CTX"] = os.environ.get("AGENT_CTX", "262144")
os.environ["HARNESS_NP"] = os.environ.get("AGENT_NP", "10")
os.environ.setdefault("HARNESS_REQUEST_QUEUE", "1")

sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import make_prefix  # noqa: E402


def branch(port, slot, prefix, suffix, decode, draft_n):
    prompt = prefix + "\n\nBRANCH:\n" + suffix + "\n\nReply with ONE short sentence. {"
    t0 = time.time()
    res = ta._post(port, prompt, decode, timeout=1800.0, slot=slot, draft_n=draft_n)
    wall = time.time() - t0
    tm = res.get("timings") or {}
    return {"slot": slot, "wall_s": round(wall, 3),
            "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
            "predicted_n": tm.get("predicted_n"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted")}


def main():
    prefix_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 7800
    decode = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    ks = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "4,5,6,7,8,10").split(",") if x.strip()]
    drafts = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "8").split(",") if x.strip()]
    out_name = sys.argv[5] if len(sys.argv) > 5 else "result.json"
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    prefix = make_prefix(prefix_tokens, "agents-opt-same-context")
    np = int(os.environ.get("HARNESS_NP", "10"))
    log = ROOT / "buildchain" / "agents_opt_probe" / "server"
    rt = ta.SharedRuntime.from_env(log=log)
    res = {"prefix_chars": len(prefix), "decode": decode, "npar": rt.npar,
           "ks": ks, "drafts": drafts, "reps": reps, "arms": []}
    try:
        rt.start()
        warm = ta.prime_base_for_slots(rt.port, 0, [], prefix, "opt_warm.bin", use_fork=True)
        try:
            (rt.slot_save_dir / "opt_warm.bin").unlink()
        except OSError:
            pass
        ta.slot_action(rt.port, 0, "erase", "", timeout=60.0)
        res["warmup_prime_prompt_n"] = (warm.get("prime") or {}).get("prompt_n")
        for rep in range(reps):
            for draft in drafts:
                for k in ks:
                    for slot in range(np):
                        try:
                            ta.slot_action(rt.port, slot, "erase", "", timeout=60.0)
                        except Exception:
                            pass
                    basefile = f"opt_{rep}_{draft}_{k}_{hashlib.sha256(prefix.encode()).hexdigest()[:10]}.bin"
                    slots = list(range(k))
                    t_prime = time.time()
                    fan = ta.prime_base_for_slots(rt.port, 0, slots[1:], prefix, basefile, use_fork=True)
                    prime_wall = time.time() - t_prime
                    t_gen = time.time()
                    with ThreadPoolExecutor(max_workers=k) as ex:
                        rows = list(ex.map(
                            lambda i: branch(rt.port, slots[i], prefix,
                                             f"Agent {i}: explain one benefit of shared cached prefixes.",
                                             decode, draft),
                            range(k)))
                    gen_wall = time.time() - t_gen
                    pred_ns = [r.get("predicted_n") or 0 for r in rows]
                    dec_rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
                    dec_ms = [float(r.get("predicted_n") or 0.0) / max(float(r.get("predicted_per_second") or 1.0), 1e-9) * 1000.0
                              for r in rows]
                    dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
                    arm = {"rep": rep, "agents": k, "draft_n": draft,
                           "prime_wall_s": round(prime_wall, 3),
                           "gen_wall_s": round(gen_wall, 3),
                           "prime_prompt_n": (fan.get("prime") or {}).get("prompt_n"),
                           "fork_mode": fan.get("mode"),
                           "fork_ok": [f.get("ok") for f in fan.get("fork") or []],
                           "prompt_n_sum": sum((r.get("prompt_n") or 0) for r in rows),
                           "predicted_n_sum": sum(pred_ns),
                           "mean_agent_decode_tok_s": round(sum(dec_rates) / len(dec_rates), 2) if dec_rates else None,
                           "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None,
                           "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2) if gen_wall > 0 else None,
                           "draft_n_sum": sum((r.get("draft_n") or 0) for r in rows),
                           "draft_accepted_sum": sum((r.get("draft_n_accepted") or 0) for r in rows),
                           "rows": rows}
                    res["arms"].append(arm)
                    print("ARM", json.dumps({kk: arm[kk] for kk in
                                             ("rep", "agents", "draft_n", "gen_wall_s",
                                              "prime_wall_s", "prime_prompt_n", "predicted_n_sum",
                                              "mean_agent_decode_tok_s", "aggregate_decode_tok_s",
                                              "aggregate_wall_tok_s", "draft_accepted_sum")}), flush=True)
                    try:
                        (rt.slot_save_dir / basefile).unlink()
                    except OSError:
                        pass
        out = ROOT / "buildchain" / "agents_opt_probe" / out_name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("WROTE", out, flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
