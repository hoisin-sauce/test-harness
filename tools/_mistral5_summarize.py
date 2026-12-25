import json
from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\mistral5\suite\suite_results.json")
d = json.loads(p.read_text(encoding="utf-8"))
print("started", d.get("started"), "finished", d.get("finished"))
for c in d["configs"]:
    print("=" * 70)
    print(c["name"], "ok", c.get("ok"), "load_s", c.get("load_s"), "err", c.get("error"))
    for k in ("short", "long4k"):
        v = c.get(k) or {}
        if v.get("ok"):
            tm = v.get("timings") or {}
            print(f" {k}: wall={v.get('wall_s')} stop={v.get('stop_type')} "
                  f"prompt_n={tm.get('prompt_n')} prompt_tok_s={round(tm.get('prompt_per_second', 0), 2)} "
                  f"pred_n={tm.get('predicted_n')} pred_ms={round(tm.get('predicted_ms', 0), 1)} "
                  f"decode_tok_s={round(tm.get('predicted_per_second', 0), 2)}")
        else:
            print(f" {k}: FAIL {str(v)[:300]}")
    cs = c.get("chat_summary")
    if cs:
        print(" chat:", "finish", cs.get("finish"), "content", repr(cs.get("content")),
              "reason_len", cs.get("reasoning_len"), "reason_head", repr(cs.get("reasoning_head", "")[:160]))
        tm = cs.get("timings") or {}
        print("   chat timings prompt_n", tm.get("prompt_n"), "prompt_tok_s", round(tm.get("prompt_per_second", 0), 2),
              "pred_n", tm.get("predicted_n"), "decode_tok_s", round(tm.get("predicted_per_second", 0), 2))
    else:
        ch = c.get("chat") or {}
        print(" chat:", "ok", ch.get("ok"), str(ch)[:400])
