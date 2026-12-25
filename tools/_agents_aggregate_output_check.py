"""Check functional outputs of the aggregate throughput benchmark setup.

Runs K concurrent context-fork completions with the winning throughput config
and saves raw content + simple checks, for both the synthetic benchmark prompt
and a factual retrieval prompt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDCHAIN = ROOT / "buildchain"

os.environ.setdefault("HARNESS_EXE", str(BUILDCHAIN / "build-hip-kvc-opt" / "bin" / "llama-server.exe"))
os.environ["HARNESS_PROFILE"] = "throughput"
os.environ["HARNESS_KV_UNIFIED"] = "1"
os.environ["HARNESS_MTP"] = "1"
os.environ["HARNESS_DRAFT_N"] = "8"
os.environ["HARNESS_BACKEND_SAMPLING"] = "0"
os.environ["HARNESS_REQUEST_QUEUE"] = "0"
os.environ["HARNESS_NP"] = os.environ.get("AGG_NP", "10")
os.environ["HARNESS_KV"] = "q8_0"
os.environ["HARNESS_CTK"] = "q8_0"
os.environ["HARNESS_CTV"] = os.environ.get("AGG_CTV", "q5_1")
os.environ["GGML_KVC_ATTN"] = os.environ.get("AGG_KVC", "1")
os.environ["HARNESS_SERVER_ARGS"] = os.environ.get("AGG_SERVER_ARGS", "--ctx-checkpoints 0")
os.environ["LLAMA_RADIX_TAIL_CKPT"] = "0"
os.environ.pop("LLAMA_KV_BLOCK_TABLE", None)

sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta  # noqa: E402
from radix_prefix_bench import make_prefix  # noqa: E402


def call(port, path, body, timeout=3600.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def classify(content: str, expected: str | None = None):
    text = (content or "").strip()
    words = re.findall(r"[A-Za-z0-9_\-]+", text)
    uniq = len(set(w.lower() for w in words))
    # longest repeated word-n-gram (4-gram) count
    grams = {}
    max_rep = 0
    for n in (4,):
        for i in range(max(0, len(words) - n + 1)):
            g = tuple(w.lower() for w in words[i:i + n])
            grams[g] = grams.get(g, 0) + 1
            max_rep = max(max_rep, grams[g])
    echoes = [m for m in ("Reply with ONE short sentence", "BRANCH ", "SHARED PREFIX",
                          "Agent 0:", "Agent 1:", "explain one benefit") if m in text]
    return {
        "chars": len(text),
        "words": len(words),
        "unique_word_ratio": round(uniq / max(1, len(words)), 3),
        "max_repeated_4gram": max_rep,
        "prompt_echo_markers": echoes,
        "expected_present": (expected.lower() in text.lower()) if expected else None,
    }


def run_mode(rt, ctx, mode, out_path):
    k = int(os.environ.get("AGG_K", "8"))
    draft = int(os.environ.get("AGG_DRAFT", "6"))
    decode = int(os.environ.get("AGG_DECODE", "64"))
    if mode == "synthetic":
        prefix = make_prefix(int(ctx * 0.58 / 0.925), f"agg-out-{ctx}")
        prompt_prefix = prefix
        suffix = ("\n\nBRANCH {i}:\nAgent {i}: explain one benefit of shared cached prefixes.\n\n"
                  "Reply with ONE short sentence. {{")
        expected = None
    elif mode == "code":
        import _agents_code_bench as acb
        prompt_prefix, meta = acb.build_code_prefix("auto")
        suffix = ("\n\nBRANCH {i}: implement the phase edits for this branch. "
                  "Return the JSON edit batch.")
        expected = None
    else:
        # Fill about half the context; put the target record early and repeat
        # neutral records around it so this is not a pure suffix-copy prompt.
        target = "Record 0003: asset tag ALPHA-0003 belongs to module 3."
        # each record line is ~14 tokens; fill ~55% of ctx with non-repetitive records
        n_lines = int(os.environ.get("AGG_RET_LINES", "0") or max(120, int(ctx * 0.55 / 32)))
        fillers = [f"Record {i:04d}: asset tag ALPHA-{i:04d} belongs to module {i % 17}. "
                   f"Owner team {i % 7} reviews checksum {i * 37 % 997}." for i in range(1, n_lines + 1)]
        mid = n_lines // 2
        lines = fillers[:mid] + [target] + fillers[mid:]
        prompt_prefix = ("\n".join(lines) + "\nQuestion: What is the asset tag for module 3?")
        suffix = "\n\nAnswer in one short sentence naming the asset tag:"
        expected = "ALPHA-0003"
    base_id = f"out_base_{mode}_{ctx}"
    c = call(rt.port, "/contexts", {"action": "create", "context_id": base_id, "prompt": prompt_prefix, "radix": False})
    prime_tim = c.get("timings") or {}
    branches = []
    t0 = time.time()
    for i in range(k):
        cid = f"out_{mode}_{ctx}_{i}"
        call(rt.port, "/contexts", {"action": "fork", "from_context": base_id, "context_id": cid})
        branches.append(cid)
    broker = ta.RequestBroker(rt.port, max_batch=k, window_ms=8.0)
    ta.register_request_broker(rt.port, broker)
    try:
        def branch(i):
            try:
                d = call(rt.port, "/completion", {
                    "context_id": branches[i],
                    "suffix": suffix.format(i=i),
                    "n_predict": decode, "temperature": 0.0, "top_k": 1,
                    "stream": False, "speculative.n_max": draft})
                tm = d.get("timings") or {}
                content = d.get("content") or ""
                return {"slot": i, "status": 200, "content": content,
                        "finish_reason": d.get("stop_type"),
                        "timings": {kk: tm.get(kk) for kk in
                                    ("prompt_n", "predicted_n", "predicted_per_second",
                                     "draft_n", "draft_n_accepted")},
                        "check": classify(content, expected)}
            except Exception as exc:
                return {"slot": i, "status": 0, "error": str(exc)[:300], "content": "",
                        "check": classify("", expected)}
        with ThreadPoolExecutor(max_workers=k) as ex:
            rows = list(ex.map(branch, range(k)))
    finally:
        ta.unregister_request_broker(rt.port)
        broker.close()
    gen_wall = time.time() - t0
    ok_rows = [r for r in rows if r.get("status") == 200 and (r.get("content") or "").strip()]
    exp_ok = all(r["check"].get("expected_present") for r in ok_rows) if expected else None
    echo_rows = sum(1 for r in ok_rows if r["check"].get("prompt_echo_markers"))
    rep_rows = sum(1 for r in ok_rows if r["check"].get("max_repeated_4gram", 0) >= 4)
    pred_ns = [int((r.get("timings") or {}).get("predicted_n") or 0) for r in rows]
    rates = [float((r.get("timings") or {}).get("predicted_per_second") or 0.0) for r in rows]
    dec_ms = [float((r.get("timings") or {}).get("predicted_n") or 0.0) /
              max(float((r.get("timings") or {}).get("predicted_per_second") or 1.0), 1e-9) * 1000.0
              for r in rows]
    dec_wall = max(dec_ms) / 1000.0 if dec_ms else 0.0
    summary = {
        "mode": mode, "ctx": ctx, "k": k, "draft": draft, "decode": decode,
        "prime_prompt_n": c.get("prompt_n"), "prime_prompt_ms": prime_tim.get("prompt_ms"),
        "gen_wall_s": round(gen_wall, 3),
        "predicted_n_sum": sum(pred_ns),
        "mean_agent_decode_tok_s": round(sum(rates) / max(1, len(rates)), 2),
        "aggregate_decode_tok_s": round(sum(pred_ns) / dec_wall, 2) if dec_wall > 0 else None,
        "aggregate_wall_tok_s": round(sum(pred_ns) / gen_wall, 2) if gen_wall > 0 else None,
        "rows_nonempty": len(ok_rows), "rows_total": len(rows),
        "expected_present_all": exp_ok,
        "rows_with_prompt_echo_marker": echo_rows,
        "rows_with_repeated_4gram>=4": rep_rows,
        "rows": rows,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("CHECK", json.dumps({kk: summary[kk] for kk in
                               ("mode", "ctx", "k", "prime_prompt_n", "rows_nonempty",
                                "expected_present_all", "rows_with_prompt_echo_marker",
                                "rows_with_repeated_4gram>=4", "gen_wall_s")}), flush=True)
    for r in rows[:3]:
        print(" SAMPLE", r["slot"], r["check"], repr((r.get("content") or "")[:220]), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--modes", default="synthetic,retrieval")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    os.environ["HARNESS_CTX"] = str(args.ctx)
    out_path = Path(args.out) if args.out else BUILDCHAIN / "agents_aggregate_probe" / f"output_check_ctx{args.ctx}.json"
    log = BUILDCHAIN / "agents_aggregate_probe" / f"server_output_check_ctx{args.ctx}"
    rt = ta.SharedRuntime.from_env(log=log)
    res = {"ctx": args.ctx, "kvc": os.environ["GGML_KVC_ATTN"], "ctv": os.environ["HARNESS_CTV"],
           "modes": []}
    try:
        rt.start()
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            res["modes"].append(run_mode(rt, args.ctx, mode, out_path.with_suffix(f".{mode}.json")))
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("WROTE", out_path, flush=True)
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
