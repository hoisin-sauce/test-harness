"""Comparative benchmark: shared-prefix KV prefilling vs primed-base restore.

Arms
----
baseline  each of K slots receives the full shared prefix + branch suffix and
          prefills it independently (current behaviour without prefix sharing)
primed    slot 0 prefills the shared prefix once; that slot state is saved and
          restored into the other K-1 slots; branches then process only their
          suffix (harness primed-base save/restore path)
radix     projected ideal full radix prefix cache (zero-copy shared prefix):
          prefix prefilled once, no restore copies, branches process only their
          suffix.  Reported as a derived projection until the radix cache is
          implemented in llama.cpp/server.

Run under gpuq (it starts its own harness llama-server):
    gpuq run --name radix-prefix-bench --timeout 1800 -- python tools/radix_prefix_bench.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402

KV_BYTES_PER_TOKEN = 13600  # q8_0 main attention + QSA indexer per token


def make_prefix(tokens: int, salt: str) -> str:
    # ~4 chars/token is close enough for the harness's Qwen4 tokenization;
    # actual prompt_n is measured from server timings.
    base = (f"SHARED PREFIX {salt}. " + "The quick brown fox jumps over the lazy dog. " * 20)
    target_chars = max(400, int(tokens * 4))
    out = []
    n = 0
    while n < target_chars:
        out.append(base)
        n += len(base)
    return "".join(out)[:target_chars]


def run_branch(port: int, slot: int, prefix: str, suffix: str, decode: int) -> dict:
    prompt = prefix + "\n\nBRANCH:\n" + suffix + "\n\nReply with ONE short sentence. {"
    t0 = time.time()
    res = ta._post(port, prompt, decode, timeout=1800.0, slot=slot)
    wall = time.time() - t0
    tm = res.get("timings") or {}
    return {"slot": slot, "wall_s": round(wall, 3),
            "prompt_n": tm.get("prompt_n"),
            "prompt_ms": tm.get("prompt_ms"),
            "prompt_per_second": tm.get("prompt_per_second"),
            "predicted_n": tm.get("predicted_n"),
            "predicted_per_second": tm.get("predicted_per_second")}


def bench_arm(port: int, rt: ta.SharedRuntime, arm: str, k: int, prefix_tokens: int,
              decode: int) -> dict:
    # Every arm uses a fresh prefix salt so previous slot contents cannot be
    # reused via LCP accidentally.
    salt = f"{arm}-{k}-{int(time.time() * 1000)}"
    prefix = make_prefix(prefix_tokens, salt)
    suffix_base = f"Branch {salt}. Explain one benefit of cached prefixes."
    prime_info = None
    restore_infos = []
    t_all = time.time()
    if arm == "baseline":
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(
                lambda i: run_branch(port, i, prefix, f"{suffix_base} id={i}", decode),
                range(k)))
    elif arm == "primed":
        basefile = f"bench_base_{hashlib.sha256(prefix.encode()).hexdigest()[:16]}.bin"
        prime_info = ta.prime_base_slot(port, 0, prefix, basefile)
        if prime_info.get("ok"):
            for slot in range(1, k):
                restore_infos.append({"slot": slot,
                                      **ta.restore_base_slot(port, slot, basefile)})
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(
                lambda i: run_branch(port, i, prefix, f"{suffix_base} id={i}", decode),
                range(k)))
        try:
            (rt.slot_save_dir / basefile).unlink()
        except OSError:
            pass
    elif arm == "radix":
        # Projection from the primed arm's measured suffix cost (run primed first).
        prime_info = {"ok": False, "kind": "projection", "note": "radix cache not implemented yet"}
        rows = []
    else:
        raise ValueError(arm)
    wall = time.time() - t_all
    prompt_ns = [r.get("prompt_n") for r in rows if r.get("prompt_n") is not None]
    prompt_ms = [float(r.get("prompt_ms") or 0.0) for r in rows]
    measured_prefix = (int(prime_info.get("prompt_n") or 0)
                       if arm == "primed" and isinstance(prime_info, dict) else 0)
    if not measured_prefix and prompt_ns:
        measured_prefix = int(min(prompt_ns))
    return {"arm": arm, "branches": k, "prefix_target_tokens": prefix_tokens,
            "prefix_chars": len(prefix), "prefix_tokens_measured": measured_prefix or None,
            "wall_s": round(wall, 3),
            "prime": prime_info, "restores": restore_infos, "rows": rows,
            "prompt_n_sum": sum(prompt_ns) if prompt_ns else None,
            "prompt_ms_sum": round(sum(prompt_ms), 2),
            "projected_radix_kv_saved_mb": round(
                max(0, k - 1) * (measured_prefix or prefix_tokens)
                * KV_BYTES_PER_TOKEN / (1024 * 1024), 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--branches", default="2,4,7")
    ap.add_argument("--prefix-tokens", type=int, default=8192)
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "buildchain" / "radix_prefix_bench" / "results.json"))
    ap.add_argument("--log", default=str(ROOT / "buildchain" / "radix_prefix_bench" / "server"))
    args = ap.parse_args(argv)
    ks = [int(x) for x in str(args.branches).split(",") if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rt = ta.SharedRuntime.from_env(log=Path(args.log))
    print(f"starting server ctx={rt.ctx} np={rt.npar} slot_save_dir={rt.slot_save_dir}", flush=True)
    rt.start()
    try:
        results = []
        for k in ks:
            for arm in ("baseline", "primed"):
                r = bench_arm(rt.port, rt, arm, k, args.prefix_tokens, args.decode)
                results.append(r)
                print(json.dumps({kk: r[kk] for kk in
                                  ("arm", "branches", "wall_s", "prompt_n_sum",
                                   "prompt_ms_sum", "prime", "restores")}, default=str)[:1200],
                      flush=True)
        # Project radix arm from the primed arm's measured branch suffix cost.
        for k in ks:
            primed = next((r for r in results if r["arm"] == "primed" and r["branches"] == k), None)
            if not primed or not primed.get("prime") or not primed["prime"].get("ok"):
                continue
            prefix_n = int(primed.get("prefix_tokens_measured") or args.prefix_tokens)
            # In the primed arm llama-server reports prompt_n = newly processed
            # suffix tokens after the restored prefix is reused.
            suffix_prompt_ns = [int(r["prompt_n"]) for r in primed["rows"]
                                if r.get("prompt_n") is not None]
            prime_s = float(primed["prime"].get("prime_s") or 0.0)
            save_s = float(primed["prime"].get("save_s") or 0.0)
            restore_s = sum(float(r.get("elapsed_s") or 0.0) for r in primed["restores"])
            branch_max = max((float(r.get("wall_s") or 0.0) for r in primed["rows"]), default=0.0)
            # Primed wall = prefix prime + save + restores + branch suffix work.
            # Radial ideal keeps the one prefix prime and branch suffix work but
            # removes the save/restore copies (no slot file copy overhead).
            projected_wall = round(prime_s + branch_max, 3)
            results.append({"arm": "radix", "branches": k, "projection": True,
                            "wall_s_projected": projected_wall,
                            "primed_wall_s": primed["wall_s"],
                            "baseline_wall_s": next(
                                (r["wall_s"] for r in results
                                 if r["arm"] == "baseline" and r["branches"] == k), None),
                            "prime_s": prime_s, "save_s": save_s,
                            "restore_s": round(restore_s, 3),
                            "primed_save_restore_overhead_s": round(save_s + restore_s, 3),
                            "prefix_tokens_measured": prefix_n,
                            "estimated_prefix_kv_saved_mb": primed["projected_radix_kv_saved_mb"],
                            "suffix_prompt_tokens_est": suffix_prompt_ns})
        payload = {"config": {"branches": ks, "prefix_tokens": args.prefix_tokens,
                              "decode": args.decode, "ctx": rt.ctx, "np": rt.npar,
                              "kv_bytes_per_token": KV_BYTES_PER_TOKEN},
                   "results": results}
        out_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"wrote {out_path}", flush=True)
        return 0
    finally:
        rt.stop()


if __name__ == "__main__":
    raise SystemExit(main())
