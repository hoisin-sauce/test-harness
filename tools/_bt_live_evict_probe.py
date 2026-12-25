"""Live shared-page eviction probe for the block table.

Runs the row-spill workload (12 radix contexts, 1,224-token prompts, N=14,
R=9) with live eviction off vs on (`LLAMA_KV_LIVE_EVICT_PAGES=64`).  Counts
evict/restore/alloc/free events from the debug log and compares completions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "bt_live_evict_probe.log"


def events(offset: int) -> dict:
    if not P.LOG.exists():
        return {}
    lines = P.LOG.read_text(encoding="utf-8", errors="replace")[offset:].splitlines()
    return {
        "alloc": sum(1 for l in lines if "bt_alloc_phys: alloc" in l),
        "free": sum(1 for l in lines if "bt_free_lp: free" in l),
        "cow": sum(1 for l in lines if "bt_cow_break: cow" in l),
        "share": sum(1 for l in lines if "bt_share_page: share" in l),
        "cow_fork": sum(1 for l in lines if "cow fork lp_src" in l),
        "evict": sum(1 for l in lines if "bt_evict_virtual: evict" in l),
        "restore": sum(1 for l in lines if "bt_restore_virtual: restore" in l),
    }


def run_arm(label: str, env_extra: dict, cap_pages: int | None) -> dict:
    P.clean_slot_cache()
    if P.LOG.exists():
        P.LOG.unlink()
    env = {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}
    if cap_pages is not None:
        env["LLAMA_KV_LIVE_EVICT_PAGES"] = str(cap_pages)
    env.update(env_extra)
    proc, log = P.start_server(env)
    out = {"label": label, "env": env}
    try:
        creates = []
        for i, cid in enumerate([f"c{i}" for i in range(12)]):
            c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": cid,
                                                   "prompt": P.PREFIX + P.TAILS[i]})
            creates.append({"id": cid, "status": c, "wall_s": w,
                            "prompt_n": d.get("prompt_n"),
                            "shared_tokens": d.get("shared_tokens"),
                            "error": d.get("error")})
        out["creates"] = creates
        out["events_after_create"] = events(0)
        comps = []
        for cid in ("c0", "c1", "c2", "c3"):
            c, w, d = P.req("POST", "/completion", {"context_id": cid, "suffix": P.SUFFIX,
                                                     "n_predict": 16, "temperature": 0,
                                                     "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": cid, "status": c, "wall_s": w,
                          "prompt_n": tim.get("prompt_n"),
                          "cache_n": tim.get("cache_n"),
                          "content": (d.get("content") or "").strip(),
                          "error": d.get("error")})
        out["completions"] = comps
        out["events_after_comp"] = events(0)
        c, w, info = P.req("GET", "/contexts")
        out["pool"] = info.get("context_pool")
        out["spill_files"] = [f.name for f in sorted(P.SLOT_CACHE.glob("ctx_*.bin"))]
        print(label, "create_errs", [x["error"] for x in creates if x["error"]],
              "comp", [(x["status"], x["prompt_n"], x["cache_n"], round(x["wall_s"], 3)) for x in comps],
              "total", round(sum(x["wall_s"] for x in comps), 3),
              "events", out["events_after_comp"], "files", out["spill_files"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    rows = {"LLAMA_CTX_SEQ_MAX": "14", "LLAMA_CTX_RS_ROWS": "9"}
    res = {
        "off": run_arm("evict_off", rows, None),
        "on64": run_arm("evict_on64", rows, 64),
    }
    a = res["off"]["completions"]
    b = res["on64"]["completions"]
    res["match"] = {
        "status": [x.get("status") == y.get("status") for x, y in zip(a, b)],
        "prompt_n": [x.get("prompt_n") == y.get("prompt_n") for x, y in zip(a, b)],
        "cache_n": [x.get("cache_n") == y.get("cache_n") for x, y in zip(a, b)],
        "content": [x.get("content") == y.get("content") for x, y in zip(a, b)],
    }
    out = ROOT / "buildchain" / "bt_live_evict_probe.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("MATCH", json.dumps(res["match"]), flush=True)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
