import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "archive_page_probe.log"


def pool_summary():
    c, w, d = P.req("GET", "/contexts")
    return d.get("context_pool") or {}


def state_counts():
    c, w, d = P.req("GET", "/contexts")
    out = {"attached": 0, "parked": 0, "archived": 0, "spilled": 0}
    for x in d.get("contexts") or []:
        if x.get("archived"):
            out["archived"] += 1
        elif x.get("parked"):
            out["parked"] += 1
        elif x.get("spilled"):
            out["spilled"] += 1
        else:
            out["attached"] += 1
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
                            "error": d.get("error")})
        out["creates"] = creates
        out["states_after_create"] = state_counts()
        out["pool_after_create"] = pool_summary()
        comps = []
        for cid in ("c0", "c1", "c2", "c3"):
            c, w, d = P.req("POST", "/completion", {"context_id": cid, "suffix": P.SUFFIX,
                                                     "n_predict": 16, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": cid, "status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                          "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                          "error": d.get("error")})
        out["completions"] = comps
        out["states_after_comp"] = state_counts()
        out["pool_after_comp"] = pool_summary()
        out["spill_files"] = [f.name for f in sorted(P.SLOT_CACHE.glob("ctx_*.bin"))]
        print(label, "states", out["states_after_create"], "pool_create", out["pool_after_create"],
              "comp_total", round(sum(x["wall_s"] for x in comps), 3), "pool_comp", out["pool_after_comp"], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    results = {"arms": {}}
    results["arms"]["archive_k0"] = run_arm("archive_k0", {"LLAMA_CTX_HOST_ARCHIVE": "1"})
    results["arms"]["archive_k1"] = run_arm("archive_k1", {"LLAMA_CTX_SEQ_MAX": 9, "LLAMA_CTX_HOST_ARCHIVE": "1"})
    prev = json.loads((ROOT / "buildchain" / "host_archive_probe.json").read_text(encoding="utf-8"))
    summary = {}
    for k, arm in results["arms"].items():
        pc = arm["pool_after_comp"]
        old = prev["summary"].get(k, {})
        summary[k] = {
            "env": arm["env"],
            "states_after_create": arm["states_after_create"],
            "states_after_comp": arm["states_after_comp"],
            "create_wall_s": round(sum(x["wall_s"] for x in arm["creates"]), 3),
            "completion_wall_s": [x["wall_s"] for x in arm["completions"]],
            "completion_wall_total_s": round(sum(x["wall_s"] for x in arm["completions"]), 3),
            "completion_prompt_n": [x["prompt_n"] for x in arm["completions"]],
            "completion_cache_n": [x["cache_n"] for x in arm["completions"]],
            "archive_bytes_logical": pc.get("archive_bytes"),
            "archive_unique_bytes": pc.get("archive_unique_bytes"),
            "archive_saved_bytes": pc.get("archive_saved_bytes"),
            "archive_page_size": pc.get("archive_page_size"),
            "archived": pc.get("archived"),
            "prev_4b2a_completion_wall_total_s": old.get("completion_wall_total_s"),
            "prev_4b2a_archive_bytes_logical": old.get("pool_after_comp", {}).get("archive_bytes"),
            "spill_files": arm["spill_files"],
        }
    results["summary"] = summary
    out = ROOT / "buildchain" / "archive_page_probe.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
