import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "block_table_probe.log"


def sanity():
    proc, log = P.start_server({"LLAMA_KV_BLOCK_TABLE": "1"}, spec=False)
    out = {}
    try:
        prompt = "Question: What is 2 + 2? Answer with one digit.\nAnswer:"
        c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": prompt, "radix": False})
        out["create"] = {"status": c, "error": d.get("error"), "n_tokens": d.get("n_tokens"), "prompt_n": d.get("prompt_n")}
        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n", "n_predict": 6,
                                                 "temperature": 0, "stream": False})
        tim = d.get("timings") or {}
        out["completion"] = {"status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                             "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                             "error": d.get("error")}
        print("sanity", json.dumps(out), flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def run_arm(label, env_extra):
    P.clean_slot_cache()
    proc, log = P.start_server(env_extra)
    out = {"label": label, "env": env_extra}
    try:
        creates = []
        for i, cid in enumerate([f"c{i}" for i in range(12)]):
            c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": cid,
                                                   "prompt": P.PREFIX + P.TAILS[i]})
            creates.append({"id": cid, "status": c, "wall_s": w, "prompt_n": d.get("prompt_n"),
                            "shared_tokens": d.get("shared_tokens"), "error": d.get("error")})
        out["creates"] = creates
        c, w, info = P.req("GET", "/contexts")
        out["pool_after_create"] = info.get("context_pool")
        comps = []
        for cid in ("c0", "c1", "c2", "c3"):
            c, w, d = P.req("POST", "/completion", {"context_id": cid, "suffix": P.SUFFIX,
                                                     "n_predict": 16, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": cid, "status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                          "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                          "error": d.get("error")})
        out["completions"] = comps
        c, w, info = P.req("GET", "/contexts")
        out["pool_after_comp"] = info.get("context_pool")
        out["spill_files"] = [f.name for f in sorted(P.SLOT_CACHE.glob("ctx_*.bin"))]
        print(label, "create_errs", [x["error"] for x in creates if x["error"]],
              "comp", [(x["status"], x["prompt_n"], x["cache_n"], round(x["wall_s"], 3)) for x in comps],
              "total", round(sum(x["wall_s"] for x in comps), 3),
              "pool", out["pool_after_comp"], "files", out["spill_files"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    pcow = sys.argv[1] if len(sys.argv) > 1 else None
    rows_env = {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_CTX_SEQ_MAX": "14", "LLAMA_CTX_RS_ROWS": "9"}
    if pcow is not None:
        rows_env["LLAMA_CTX_PARTIAL_COW"] = pcow
    results = {"bt_sanity": sanity(), "partial_cow": pcow}
    results["bt_rows"] = run_arm("bt_rows", rows_env)
    results["bt_archive"] = run_arm("bt_archive", {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_CTX_HOST_ARCHIVE": "1"})
    results["no_bt_rows"] = run_arm("no_bt_rows", {"LLAMA_KV_BLOCK_TABLE": "0", "LLAMA_CTX_SEQ_MAX": "14", "LLAMA_CTX_RS_ROWS": "9"})
    name = f"block_table_probe_pcow{pcow}.json" if pcow is not None else "block_table_probe.json"
    out = ROOT / "buildchain" / name
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
