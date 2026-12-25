import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

PROMPT = "Question: What is 2 + 2? Answer with one digit.\nAnswer:"
FILLERS = [f"Filler context number {i} with a short unique marker token x{i}." for i in range(12)]


def sess(label, env_extra, n_create):
    P.clean_slot_cache()
    proc, log = P.start_server(env_extra, spec=False)
    out = {"label": label}
    try:
        c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": PROMPT, "radix": False})
        out["create0"] = {"status": c, "n_tokens": d.get("n_tokens"), "prompt_n": d.get("prompt_n"), "error": d.get("error")}
        for i in range(1, n_create):
            P.req("POST", "/contexts", {"action": "create", "context_id": f"fill{i}", "prompt": FILLERS[i], "radix": False})
        out["ctx_after_create"] = [x for x in P.list_contexts()["contexts"] if x["context_id"] == "c0"][0]
        comps = []
        for cid in ("c0", "fill8"):
            c, w, d = P.req("POST", "/completion", {"context_id": cid, "suffix": "\n",
                                                     "n_predict": 6, "temperature": 0, "stream": False})
            tim = d.get("timings") or {}
            comps.append({"id": cid, "status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                          "content": (d.get("content") or "").strip(), "tokens": d.get("tokens"),
                          "error": d.get("error")})
        out["completions"] = comps
        print(label, [(x["id"], x["content"][:40], x["prompt_n"]) for x in comps], flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    res = {
        "full1": sess("full1", {}, 1),
        "spilled9": sess("spilled9", {}, 9),
        "parked9": sess("parked9", {"LLAMA_CTX_SEQ_MAX": 13}, 9),
    }
    ref = res["full1"]["completions"][0]["content"]
    summary = {
        "ref": ref,
        "spilled9": res["spilled9"]["completions"][0]["content"],
        "parked9": res["parked9"]["completions"][0]["content"],
        "spilled_match": res["spilled9"]["completions"][0]["content"] == ref,
        "parked_match": res["parked9"]["completions"][0]["content"] == ref,
    }
    out = ROOT / "buildchain" / "park_sanity_probe.json"
    out.write_text(json.dumps({"sessions": res, "summary": summary}, indent=2), encoding="utf-8")
    print("SANITY", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
