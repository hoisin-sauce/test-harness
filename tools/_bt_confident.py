import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _parked_context_probe as P  # noqa: E402

P.LOG = ROOT / "buildchain" / "bt_confident.log"
Q = "\n\nQuestion: What is 2 + 2? Answer with one digit.\nAnswer:"


def run(label, env_extra, long_prompt, archive_tiny=False):
    proc, log = P.start_server(env_extra, spec=False)
    out = {"label": label}
    try:
        if archive_tiny:
            c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": Q.strip(), "radix": False})
            out["create0"] = {"status": c, "error": d.get("error")}
            for i in range(1, 9):
                P.req("POST", "/contexts", {"action": "create", "context_id": f"f{i}",
                                             "prompt": f"Filler context number {i} with a short unique marker token x{i}.",
                                             "radix": False})
            c, w, info = P.req("GET", "/contexts")
            for x in info.get("contexts") or []:
                if x["context_id"] == "c0":
                    out["c0_state"] = x
        else:
            prompt = (P.PREFIX + Q) if long_prompt else Q.strip()
            c, w, d = P.req("POST", "/contexts", {"action": "create", "context_id": "c0", "prompt": prompt, "radix": False})
            out["create0"] = {"status": c, "error": d.get("error"), "n_tokens": d.get("n_tokens"), "prompt_n": d.get("prompt_n")}
        c, w, d = P.req("POST", "/completion", {"context_id": "c0", "suffix": "\n", "n_predict": 6,
                                                 "temperature": 0, "stream": False})
        tim = d.get("timings") or {}
        out["completion"] = {"status": c, "wall_s": w, "prompt_n": tim.get("prompt_n"),
                             "cache_n": tim.get("cache_n"), "content": (d.get("content") or "").strip(),
                             "error": d.get("error")}
        print(label, json.dumps(out), flush=True)
    finally:
        P.stop_server(proc, log)
    return out


def main():
    res = {
        "bt0_long": run("bt0_long", {"LLAMA_KV_BLOCK_TABLE": "0"}, True),
        "bt1_long": run("bt1_long", {"LLAMA_KV_BLOCK_TABLE": "1"}, True),
        "bt1_archive_tiny": run("bt1_archive_tiny", {"LLAMA_KV_BLOCK_TABLE": "1", "LLAMA_CTX_HOST_ARCHIVE": "1"}, False, True),
    }
    out = ROOT / "buildchain" / "bt_confident.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SUMMARY", {k: {"content": v["completion"]["content"][:40], "prompt_n": v["completion"]["prompt_n"],
                          "cache_n": v["completion"]["cache_n"]} for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
