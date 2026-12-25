"""Run a list of server/config arms for aggregate code-generation throughput.

Config file JSON: [{label, prefix_tokens, decode, agents, draft_n,
backend_sampling, queue, reps?}].  Each arm starts a fresh SharedRuntime
(npar=10, 262144 ctx, throughput profile) so server flags take effect.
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
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("HARNESS_EXE", str(ROOT / "buildchain" / "build-hip-radix-bundle" / "llama-server.exe"))


def run_arm(cfg: dict, idx: int) -> dict:
    os.environ["HARNESS_PROFILE"] = "throughput"
    os.environ["HARNESS_KV_UNIFIED"] = "1"
    os.environ["HARNESS_MTP"] = "1"
    os.environ["HARNESS_CTX"] = str(cfg.get("ctx", 262144))
    os.environ["HARNESS_NP"] = str(cfg.get("npar", 10))
    os.environ["HARNESS_REQUEST_QUEUE"] = "1" if cfg.get("queue", True) else "0"
    os.environ["HARNESS_BACKEND_SAMPLING"] = "1" if cfg.get("backend_sampling", False) else "0"
    os.environ["HARNESS_DRAFT_N"] = str(cfg.get("draft_n", 8))
    import longscope_twoagent as ta
    from radix_prefix_bench import make_prefix
    prefix_tokens = int(cfg.get("prefix_tokens", 7800))
    decode = int(cfg.get("decode", 512))
    k = int(cfg.get("agents", 6))
    draft = int(cfg.get("draft_n", 8))
    prefix = make_prefix(prefix_tokens, "agents-opt-same-context")
    label = cfg.get("label", f"arm{idx}")
    log = ROOT / "buildchain" / "agents_config_probe" / f"server_{label}"
    rt = ta.SharedRuntime.from_env(log=log)
    out = {"label": label, "cfg": cfg, "npar": rt.npar}
    try:
        rt.start()
        warm = ta.prime_base_for_slots(rt.port, 0, [], prefix, f"warm_{idx}.bin", use_fork=True)
        try:
            (rt.slot_save_dir / f"warm_{idx}.bin").unlink()
        except OSError:
            pass
        ta.slot_action(rt.port, 0, "erase", "", timeout=60.0)
        out["prompt_n"] = (warm.get("prime") or {}).get("prompt_n")
        for slot in range(rt.npar):
            try:
                ta.slot_action(rt.port, slot, "erase", "", timeout=60.0)
            except Exception:
                pass
        basefile = f"cfg_{idx}_{hashlib.sha256(prefix.encode()).hexdigest()[:10]}.bin"
        slots = list(range(k))
        t_prime = time.time()
        fan = ta.prime_base_for_slots(rt.port, 0, slots[1:], prefix, basefile, use_fork=True)
        out["prime_wall_s"] = round(time.time() - t_prime, 3)
        out["fork_mode"] = fan.get("mode")
        out["fork_ok"] = [f.get("ok") for f in fan.get("fork") or []]
        t_gen = time.time()
        def branch(i):
            prompt = prefix + "\n\nBRANCH:\n" + f"Agent {i}: explain one benefit of shared cached prefixes." + "\n\nReply with ONE short sentence. {"
            t0 = time.time()
            res = ta._post(rt.port, prompt, decode, timeout=1800.0, slot=slots[i], draft_n=draft)
            tm = res.get("timings") or {}
            return {"slot": slots[i], "wall_s": round(time.time() - t0, 3),
                    "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                    "predicted_per_second": tm.get("predicted_per_second"),
                    "draft_n": tm.get("draft_n"),
                    "draft_n_accepted": tm.get("draft_n_accepted")}
        with ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(branch, range(k)))
        out["gen_wall_s"] = round(time.time() - t_gen, 3)
        out["rows"] = rows
        pred_ns = [r.get("predicted_n") or 0 for r in rows]
        dec_rates = [float(r.get("predicted_per_second") or 0.0) for r in rows]
        dec_ms = [float(r.get("predicted_n") or 0.0) / max(float(r.get("predicted_per_second") or 1.0), 1e-9) * 1000.0 for r in rows]
        dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
        out["predicted_n_sum"] = sum(pred_ns)
        out["mean_agent_decode_tok_s"] = round(sum(dec_rates) / len(dec_rates), 2) if dec_rates else None
        out["aggregate_decode_tok_s"] = round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None
        out["aggregate_wall_tok_s"] = round(sum(pred_ns) / out["gen_wall_s"], 2) if out["gen_wall_s"] else None
        out["draft_accepted_sum"] = sum((r.get("draft_n_accepted") or 0) for r in rows)
        out["draft_n_sum"] = sum((r.get("draft_n") or 0) for r in rows)
        out["request_queue"] = rt.request_broker.summary() if rt.request_broker is not None else None
        print("ARM", json.dumps({kk: out[kk] for kk in
                                 ("label", "prompt_n", "prime_wall_s", "gen_wall_s",
                                  "predicted_n_sum", "mean_agent_decode_tok_s",
                                  "aggregate_decode_tok_s", "aggregate_wall_tok_s",
                                  "draft_accepted_sum", "request_queue")}), flush=True)
        try:
            (rt.slot_save_dir / basefile).unlink()
        except OSError:
            pass
    finally:
        rt.stop()
    return out


def main():
    cfgs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_name = sys.argv[2] if len(sys.argv) > 2 else "result.json"
    res = {"arms": [run_arm(c, i) for i, c in enumerate(cfgs)]}
    out = ROOT / "buildchain" / "agents_config_probe" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
