import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "bt_pool_probe.log"


def log_events(offset):
    if not P.LOG.exists():
        return {}
    lines = P.LOG.read_text(encoding="utf-8", errors="replace")[offset:].splitlines()
    return {
        "alloc": sum(1 for l in lines if "bt_alloc_phys: alloc" in l),
        "free": sum(1 for l in lines if "bt_free_lp: free" in l),
        "cow": sum(1 for l in lines if "bt_cow_break: cow" in l),
        "share": sum(1 for l in lines if "bt_share_page: share" in l),
    }


def sanity():
    P.clean_slot_cache()
    off = P.LOG.stat().st_size if P.LOG.exists() else 0
    proc, log = P.start_server({"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}, spec=False)
    out = {}
    try:
        prompt = "Question: What is 2 + 2? Answer with one digit.\nAnswer:"
        c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": prompt, "radix": False})
        c1, w1, st = P.req("POST", "/contexts", {"action": "kv_page_selftest", "lp_src": 0, "lp_dst": 1})
        out["selftest"] = {"status": c1, "result": st}
        out["events_after_selftest"] = log_events(off)
        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n", "n_predict": 6,
                                                 "temperature": 0, "stream": False})
        tim = d.get("timings") or {}
        out["completion"] = {"content": (d.get("content") or "").strip(), "prompt_n": tim.get("prompt_n"),
                             "cache_n": tim.get("cache_n")}
        out["events_after_completion"] = log_events(off)
        c, w, d = P.req("POST", "/contexts", {"action": "delete", "context_id": "c0"})
        out["delete"] = d
        out["events_after_delete"] = log_events(off)
        print("sanity", json.dumps(out), flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def rows():
    P.clean_slot_cache()
    off = P.LOG.stat().st_size if P.LOG.exists() else 0
    env = {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_DEBUG": "1",
           "LLAMA_CTX_SEQ_MAX": "14", "LLAMA_CTX_RS_ROWS": "9"}
    if len(sys.argv) > 1:
        env["LLAMA_KV_BLOCK_TABLE_COW"] = sys.argv[1]
    if len(sys.argv) > 2:
        env["LLAMA_CTX_PARTIAL_COW"] = sys.argv[2]
    proc, log = P.start_server(env)
    out = {}
    try:
        for i, cid in enumerate([f"c{i}" for i in range(12)]):
            P.req("POST", "/contexts", {"action": "create", "context_id": cid, "prompt": P.PREFIX + P.TAILS[i]})
        out["events_after_create"] = log_events(off)
        comps = []
        for cid in ("c0", "c1", "c2", "c3"):
            c, w, d = P.req("POST", "/completion", {"context_id": cid, "suffix": P.SUFFIX,
                                                     "n_predict": 16, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": cid, "wall_s": w, "prompt_n": tim.get("prompt_n"), "cache_n": tim.get("cache_n"),
                          "content": (d.get("content") or "").strip()[:50], "error": d.get("error")})
        out["completions"] = comps
        out["events_after_comp"] = log_events(off)
        out["spill_files"] = [f.name for f in sorted(P.SLOT_CACHE.glob("ctx_*.bin"))]
        print("rows", "total", round(sum(x["wall_s"] for x in comps), 3),
              "prompt_n", [x["prompt_n"] for x in comps], "events", out["events_after_comp"], "files", out["spill_files"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    res = {"sanity": sanity(), "rows": rows()}
    out = ROOT / "buildchain" / "bt_pool_probe.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
