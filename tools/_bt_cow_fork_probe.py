import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "bt_cow_fork_probe.log"
Q = "\n\nQuestion: What is 2 + 2? Answer with one digit.\nAnswer:"


def events(off=None):
    if not P.LOG.exists():
        return {}
    txt = P.LOG.read_text(encoding="utf-8", errors="replace")
    if off is not None:
        txt = txt[off:]
    lines = txt.splitlines()
    return {
        "alloc": sum(1 for l in lines if "bt_alloc_phys: alloc" in l),
        "free": sum(1 for l in lines if "bt_free_lp: free" in l),
        "cow": sum(1 for l in lines if "bt_cow_break: cow" in l),
        "share": sum(1 for l in lines if "bt_share_page: share" in l),
        "cow_fork": sum(1 for l in lines if "cow fork lp_src" in l),
    }


def main():
    P.clean_slot_cache()
    if P.LOG.exists():
        P.LOG.unlink()
    env = {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_COW": "1", "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}
    proc, log = P.start_server(env, spec=False)
    out = {"env": env}
    try:
        prompt = P.PREFIX + Q
        c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": prompt, "radix": False})
        out["create_c0"] = {"status": c, "wall_s": w, "n_tokens": d.get("n_tokens"), "prompt_n": d.get("prompt_n"),
                            "error": d.get("error")}
        out["events_after_create"] = events()

        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n", "n_predict": 6,
                                                "temperature": 0, "stream": False})
        tim = d.get("timings") or {}
        out["c0_completion"] = {"status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                                "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                                "error": d.get("error")}
        out["events_after_c0_comp"] = events()

        c, w, d = P.req("POST", "/contexts", {"action": "fork", "from_context": "c0", "context_id": "c1"})
        out["fork_c1"] = {"status": c, "wall_s": w, "keys": sorted(d.keys()), "json": d}
        out["events_after_fork_c1"] = events()

        c, w, d = P.req("POST", "/completion", {"context_id": "c1", "suffix": "\n", "n_predict": 6,
                                                "temperature": 0, "stream": False})
        tim = d.get("timings") or {}
        out["c1_completion"] = {"status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                                "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                                "error": d.get("error")}
        out["events_after_c1_comp"] = events()

        c, w, d = P.req("POST", "/contexts", {"action": "fork", "from_context": "c0", "context_id": "c2",
                                              "n_tokens": 520})
        out["fork_c2_partial"] = {"status": c, "wall_s": w, "json": d}
        out["events_after_fork_c2"] = events()
        if c == 200:
            c, w, d = P.req("POST", "/contexts", {"action": "delete", "context_id": "c2"})
            out["delete_c2"] = {"status": c, "json": d}
            out["events_after_delete_c2"] = events()

        c, w, d = P.req("POST", "/contexts", {"action": "delete", "context_id": "c1"})
        out["delete_c1"] = {"status": c, "json": d}
        out["events_after_delete_c1"] = events()

        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n", "n_predict": 6,
                                                "temperature": 0, "stream": False})
        tim = d.get("timings") or {}
        out["c0_after_completion"] = {"status": c, "prompt_n": tim.get("prompt_n"),
                                      "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip()}

        c, w, d = P.req("POST", "/contexts", {"action": "delete", "context_id": "c0"})
        out["delete_c0"] = {"status": c, "json": d}
        out["events_after_delete_c0"] = events()

        out["match_c0_c1"] = out["c0_completion"]["content"] == out["c1_completion"]["content"]
        print("SUMMARY", json.dumps({k: v for k, v in out.items() if k != "env"}, default=str), flush=True)
    finally:
        P.stop_server(proc, log)
    path = ROOT / "buildchain" / "bt_cow_fork_probe.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
