import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "bt_mini_probe.log"


def main():
    P.clean_slot_cache()
    if P.LOG.exists():
        P.LOG.unlink()
    env = {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_KV_BLOCK_TABLE_DEBUG": "1"}
    if len(sys.argv) > 1:
        env["LLAMA_CTX_PARTIAL_COW"] = sys.argv[1]
    proc, log = P.start_server(env, spec=True)
    out = {}
    try:
        for i, cid in enumerate(["c0", "c1"]):
            c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": cid,
                                                  "prompt": P.PREFIX + P.TAILS[i]})
            out[cid] = {"status": c, "wall_s": w, "prompt_n": d.get("prompt_n"),
                        "shared_tokens": d.get("shared_tokens"), "error": d.get("error")}
        c, w, d = P.req("POST", "/completion", {"context_id": "c1", "suffix": P.SUFFIX,
                                                "n_predict": 4, "temperature": 0, "stream": False})
        out["c1_comp"] = {"status": c, "wall_s": w, "content": (d.get("content") or "")[:60]}
        print("MINI", json.dumps(out), flush=True)
    finally:
        P.stop_server(proc, log)
    (ROOT / "buildchain" / "bt_mini_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
