"""Confident-answer live shared-page eviction probe (Qwen4 2+2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "bt_live_evict_confident.log"
Q = "\n\nQuestion: What is 2 + 2? Answer with one digit.\nAnswer:"


def events(offset: int = 0) -> dict:
    if not P.LOG.exists():
        return {}
    lines = P.LOG.read_text(encoding="utf-8", errors="replace")[offset:].splitlines()
    return {
        "evict": sum(1 for l in lines if "bt_evict_virtual: evict" in l),
        "restore": sum(1 for l in lines if "bt_restore_virtual: restore" in l),
        "cow": sum(1 for l in lines if "bt_cow_break: cow" in l),
        "alloc": sum(1 for l in lines if "bt_alloc_phys: alloc" in l),
        "free": sum(1 for l in lines if "bt_free_lp: free" in l),
        "row_evicted": sum(1 for l in lines if "row_of on evicted" in l),
        "restore_fail": sum(1 for l in lines if "failed to restore" in l),
    }


def run_arm(label: str, cap: int | None) -> dict:
    P.clean_slot_cache()
    if P.LOG.exists():
        P.LOG.unlink()
    env = {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}
    if cap is not None:
        env["LLAMA_KV_LIVE_EVICT_PAGES"] = str(cap)
    proc, log = P.start_server(env)
    out = {"label": label, "env": env}
    try:
        creates = []
        for i, name in enumerate(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]):
            prompt = P.PREFIX + f"\n\nBranch {name}: keep this branch note.\n" + Q
            c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": f"c{i}",
                                                   "prompt": prompt})
            creates.append({"id": f"c{i}", "status": c, "wall_s": w,
                            "n_tokens": d.get("n_tokens"), "prompt_n": d.get("prompt_n"),
                            "error": d.get("error")})
        out["creates"] = creates
        out["events_after_create"] = events()
        comps = []
        for i in range(4):
            c, w, d = P.req("POST", "/completion", {"context_id": f"c{i}", "suffix": "\n",
                                                     "n_predict": 8, "temperature": 0,
                                                     "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": f"c{i}", "status": c, "wall_s": w,
                          "prompt_n": tim.get("prompt_n"), "cache_n": tim.get("cache_n"),
                          "content": (d.get("content") or "").strip(),
                          "error": d.get("error")})
        out["completions"] = comps
        out["events_after_comp"] = events()
        print(label, "creates", len(creates), "errs", [x["error"] for x in creates if x["error"]],
              "comp", [(x["status"], x["prompt_n"], x["cache_n"], repr(x["content"])) for x in comps],
              "events", out["events_after_comp"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    res = {"off": run_arm("evict_off", None), "on20": run_arm("evict_on20", 20)}
    a = res["off"]["completions"]
    b = res["on20"]["completions"]
    res["match"] = {
        "status": [x["status"] == y["status"] for x, y in zip(a, b)],
        "prompt_n": [x["prompt_n"] == y["prompt_n"] for x, y in zip(a, b)],
        "cache_n": [x["cache_n"] == y["cache_n"] for x, y in zip(a, b)],
        "content": [x["content"] == y["content"] for x, y in zip(a, b)],
        "answer4": [x["content"].startswith("4") and y["content"].startswith("4") for x, y in zip(a, b)],
    }
    out = ROOT / "buildchain" / "bt_live_evict_confident.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("MATCH", json.dumps(res["match"]), flush=True)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
