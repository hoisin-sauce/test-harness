import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "bt_sanity.log"
for mode in ("0", "1", "2"):
    proc, log = P.start_server({"LLAMA_KV_BLOCK_TABLE": mode}, spec=False)
    out = {}
    try:
        prompt = "Question: What is 2 + 2? Answer with one digit.\nAnswer:"
        c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": prompt, "radix": False})
        out["create"] = {"status": c, "error": d.get("error")}
        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n", "n_predict": 6,
                                                 "temperature": 0, "stream": False})
        tim = d.get("timings") or {}
        out["completion"] = {"status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                             "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                             "tokens": d.get("tokens"), "error": d.get("error")}
        print("MODE", mode, json.dumps(out), flush=True)
    finally:
        P.stop_server(proc, log)
