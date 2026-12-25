import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

SPILL_LOG = ROOT / "buildchain" / "row_spill_probe.log"
P.LOG = SPILL_LOG


def get_summary():
    c, w, d = P.req("GET", "/contexts")
    ctxs = d.get("contexts") or []
    states = {"attached": 0, "parked": 0, "archived": 0, "spilled": 0}
    for x in ctxs:
        st = "attached"
        if x.get("archived"):
            st = "archived"
        elif x.get("parked"):
            st = "parked"
        elif x.get("spilled"):
            st = "spilled"
        states[st] += 1
    return {"states": states, "pool": d.get("context_pool")}


def count_log_events(log_path, start_offset):
    text = log_path.read_text(encoding="utf-8", errors="replace")[start_offset:]
    spilled = [l for l in text.splitlines() if "parked recurrent row spilled" in l]
    restored = [l for l in text.splitlines() if "parked recurrent row restored" in l]
    return {"spill_lines": spilled, "restore_lines": restored,
            "spills": len(spilled), "restores": len(restored)}


def run_arm(label, env_extra):
    P.clean_slot_cache()
    if SPILL_LOG.exists():
        start_offset = SPILL_LOG.stat().st_size
    else:
        start_offset = 0
    proc, log = P.start_server(env_extra)
    out = {"label": label, "env": env_extra}
    try:
        creates = []
        for i, cid in enumerate([f"c{i}" for i in range(12)]):
            c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": cid,
                                                   "prompt": P.PREFIX + P.TAILS[i]})
            creates.append({"id": cid, "status": c, "wall_s": w, "prompt_n": d.get("prompt_n"),
                            "error": d.get("error")})
        out["creates"] = creates
        out["after_create"] = get_summary()
        out["log_after_create"] = count_log_events(SPILL_LOG, start_offset)
        comps = []
        for cid in ("c0", "c1", "c2", "c3"):
            c, w, d = P.req("POST", "/completion", {"context_id": cid, "suffix": P.SUFFIX,
                                                     "n_predict": 16, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": cid, "status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                          "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                          "error": d.get("error")})
        out["completions"] = comps
        out["after_comp"] = get_summary()
        out["log_after_comp"] = count_log_events(SPILL_LOG, start_offset)
        out["spill_files"] = [f.name for f in sorted(P.SLOT_CACHE.glob("ctx_*.bin"))]
        print(label, "states", out["after_create"]["states"], "comp_wall", [x["wall_s"] for x in comps],
              "total", round(sum(x["wall_s"] for x in comps), 3),
              "spills", out["log_after_comp"]["spills"], "restores", out["log_after_comp"]["restores"],
              "files", out["spill_files"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def sanity_row_spill():
    P.clean_slot_cache()
    start_offset = SPILL_LOG.stat().st_size if SPILL_LOG.exists() else 0
    proc, log = P.start_server({"LLAMA_CTX_SEQ_MAX": 9, "LLAMA_CTX_RS_ROWS": 8}, spec=False)
    out = {}
    try:
        prompt = "Question: What is 2 + 2? Answer with one digit.\nAnswer:"
        c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": prompt, "radix": False})
        out["create0"] = {"status": c, "error": d.get("error")}
        for i in range(1, 9):
            P.req("POST", "/contexts", {"action": "create", "context_id": f"fill{i}",
                                         "prompt": f"Filler context number {i} with a short unique marker token x{i}.",
                                         "radix": False})
        out["after_create"] = get_summary()
        out["log_after_create"] = count_log_events(SPILL_LOG, start_offset)
        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n",
                                                 "n_predict": 6, "temperature": 0, "stream": False})
        out["completion"] = {"status": c, "wall_s": w, "content": (d.get("content") or "").strip(),
                             "prompt_n": (d.get("timings") or {}).get("prompt_n"), "error": d.get("error")}
        out["log_after_comp"] = count_log_events(SPILL_LOG, start_offset)
        print("sanity", json.dumps(out["completion"]), "states", out["after_create"]["states"],
              "spills", out["log_after_comp"]["spills"], "restores", out["log_after_comp"]["restores"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    results = {"arms": {}}
    results["arms"]["parked_4b1"] = run_arm("parked_4b1", {"LLAMA_CTX_SEQ_MAX": 14})
    results["arms"]["row_spill_9"] = run_arm("row_spill_9", {"LLAMA_CTX_SEQ_MAX": 14, "LLAMA_CTX_RS_ROWS": 9})
    results["arms"]["row_spill_8"] = run_arm("row_spill_8", {"LLAMA_CTX_SEQ_MAX": 14, "LLAMA_CTX_RS_ROWS": 8})
    results["sanity"] = sanity_row_spill()

    summary = {}
    for k, arm in results["arms"].items():
        summary[k] = {
            "env": arm["env"],
            "states_after_create": arm["after_create"]["states"],
            "states_after_comp": arm["after_comp"]["states"],
            "create_wall_s": round(sum(x["wall_s"] for x in arm["creates"]), 3),
            "completion_wall_s": [x["wall_s"] for x in arm["completions"]],
            "completion_wall_total_s": round(sum(x["wall_s"] for x in arm["completions"]), 3),
            "completion_prompt_n": [x["prompt_n"] for x in arm["completions"]],
            "completion_cache_n": [x["cache_n"] for x in arm["completions"]],
            "row_spills_after_create": arm["log_after_create"]["spills"],
            "row_restores_after_create": arm["log_after_create"]["restores"],
            "row_spills_after_comp": arm["log_after_comp"]["spills"],
            "row_restores_after_comp": arm["log_after_comp"]["restores"],
            "spill_files": arm["spill_files"],
            "pool_after_comp": arm["after_comp"]["pool"],
        }
    results["summary"] = summary
    out = ROOT / "buildchain" / "row_spill_probe.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)
    print("SANITY", json.dumps({"completion": results["sanity"]["completion"],
                                "states": results["sanity"]["after_create"]["states"],
                                "spills": results["sanity"]["log_after_comp"]["spills"],
                                "restores": results["sanity"]["log_after_comp"]["restores"]}), flush=True)


if __name__ == "__main__":
    main()
