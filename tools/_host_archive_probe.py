import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402


def get_state_summary():
    c, w, d = P.req("GET", "/contexts")
    ctxs = d.get("contexts") or []
    states = {}
    for x in ctxs:
        st = "attached"
        if x.get("archived"):
            st = "archived"
        elif x.get("parked"):
            st = "parked"
        elif x.get("spilled"):
            st = "spilled"
        states[x["context_id"]] = {"state": st, "slot": x.get("slot"), "parked_seq": x.get("parked_seq"),
                                   "archived_bytes": x.get("archived_bytes", 0), "n_tokens": x.get("n_tokens")}
    return {"contexts": states, "pool": d.get("context_pool"), "radix": d.get("radix")}


def count_states(summary):
    out = {"attached": 0, "parked": 0, "archived": 0, "spilled": 0}
    for v in summary["contexts"].values():
        out[v["state"]] += 1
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
                            "forked_from": d.get("forked_from"), "error": d.get("error")})
        out["creates"] = creates
        out["after_create"] = get_state_summary()
        out["states_after_create"] = count_states(out["after_create"])
        out["spill_files_after_create"] = {f.name: f.stat().st_size for f in sorted(P.SLOT_CACHE.glob("ctx_*.bin"))}
        comps = []
        for cid in ("c0", "c1", "c2", "c3"):
            c, w, d = P.req("POST", "/completion", {"context_id": cid, "suffix": P.SUFFIX,
                                                     "n_predict": 16, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": cid, "status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                          "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                          "error": d.get("error")})
        out["completions"] = comps
        out["after_comp"] = get_state_summary()
        out["states_after_comp"] = count_states(out["after_comp"])
        out["spill_files_after_comp"] = {f.name: f.stat().st_size for f in sorted(P.SLOT_CACHE.glob("ctx_*.bin"))}
        print(label, "states", out["states_after_create"], "pool", out["after_create"]["pool"],
              "comp_wall", [x["wall_s"] for x in comps], "files", list(out["spill_files_after_comp"]), flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def sanity_archive():
    P.clean_slot_cache()
    proc, log = P.start_server({"LLAMA_CTX_HOST_ARCHIVE": "1"})
    out = {}
    try:
        prompt = "Question: What is 2 + 2? Answer with one digit.\nAnswer:"
        c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": prompt, "radix": False})
        out["create0"] = {"status": c, "error": d.get("error")}
        for i in range(1, 9):
            P.req("POST", "/contexts", {"action": "create", "context_id": f"fill{i}",
                                         "prompt": f"Filler context number {i} with a short unique marker token x{i}.",
                                         "radix": False})
        out["after_create"] = get_state_summary()
        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n",
                                                 "n_predict": 6, "temperature": 0, "stream": False})
        out["completion"] = {"status": c, "wall_s": w, "content": (d.get("content") or "").strip(),
                             "prompt_n": (d.get("timings") or {}).get("prompt_n"), "error": d.get("error")}
        out["pool_after"] = get_state_summary()["pool"]
        print("sanity_archive", json.dumps(out["completion"]), "c0_state", out["after_create"]["contexts"]["c0"]["state"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    results = {"arms": {}}
    results["arms"]["disk"] = run_arm("disk", {"LLAMA_CTX_HOST_ARCHIVE": "0"})
    results["arms"]["parked"] = run_arm("parked", {"LLAMA_CTX_SEQ_MAX": 13})
    results["arms"]["archive_k0"] = run_arm("archive_k0", {"LLAMA_CTX_HOST_ARCHIVE": "1"})
    results["arms"]["archive_k1"] = run_arm("archive_k1", {"LLAMA_CTX_SEQ_MAX": 9, "LLAMA_CTX_HOST_ARCHIVE": "1"})
    results["sanity_archive"] = sanity_archive()

    summary = {}
    for k, arm in results["arms"].items():
        summary[k] = {
            "states_after_create": arm["states_after_create"],
            "states_after_comp": arm["states_after_comp"],
            "create_wall_s": round(sum(x["wall_s"] for x in arm["creates"]), 3),
            "completion_wall_s": [x["wall_s"] for x in arm["completions"]],
            "completion_wall_total_s": round(sum(x["wall_s"] for x in arm["completions"]), 3),
            "completion_prompt_n": [x["prompt_n"] for x in arm["completions"]],
            "completion_cache_n": [x["cache_n"] for x in arm["completions"]],
            "spill_files_after_comp": arm["spill_files_after_comp"],
            "pool_after_comp": arm["after_comp"]["pool"],
        }
    results["summary"] = summary
    out = ROOT / "buildchain" / "host_archive_probe.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
